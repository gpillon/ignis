import { describe, expect, it } from "vitest";
import { parseExposition } from "./exposition.ts";
import { FLASH_NEXT_EXPOSITION, IGNIS_EXPOSITION, IMAGE_EXPOSITION, IMAGE_LOAD_EXPOSITION, KV_DISK_EXPOSITION, LOOP_GUARD_EXPOSITION, SPEECH_EXPOSITION, STRUCTURED_EXPOSITION, TOOL_CALL_EXPOSITION } from "./fixture.ts";
import { emptySnapshot, readSnapshot, counterValues, RETAINED_FAMILY_KEYS } from "./snapshot.ts";

describe("readSnapshot", () => {
  it("reads every ADR 0017 contract series", () => {
    const s = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect(s.version).toBe("0.1.0");
    expect(s.waiting).toBe(2);
    expect(s.running).toBe(5);
    expect(s.accepted).toBe(42);
    expect(s.completed).toBe(30);
    expect(s.cancelled).toBe(3);
    expect(s.generatedTokens).toBe(12345);
    expect(s.decodedTokens).toBe(12400);
    expect(s.kvEvictions).toBe(4);
    expect(s.prefixReusedTokens).toBe(8192);
    expect(s.rejected).toEqual({ full: 6, unknown_model: 1, oversized: 0 });
    expect(s.unknown).toEqual([]);
  });

  it("reads a histogram as finite bounds plus +Inf, cumulative counts, sum and count", () => {
    const { ttft, duration } = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect(ttft?.bounds).toEqual([0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, Infinity]);
    expect(ttft?.cumulative).toEqual([1, 4, 10, 20, 28, 30, 30, 30, 30, 30, 30, 30, 30]);
    expect(ttft?.sum).toBe(15.3);
    expect(ttft?.count).toBe(30);
    expect(duration?.bounds.at(-2)).toBe(600);
  });

  it("leaves absent series null", () => {
    const s = readSnapshot(parseExposition("ignis_requests_accepted_total 3\n"));
    expect(s.accepted).toBe(3);
    expect(s.version).toBeNull();
    expect(s.running).toBeNull();
    expect(s.decodedTokens).toBeNull();
    expect(s.rejected).toEqual({ full: null, unknown_model: null, oversized: null });
    expect(s.ttft).toBeNull();
  });

  it("reads what the load reserved and what is occupied of it", () => {
    const { memory } = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect(memory.reserved.weights).toBe(17_179_869_184);
    expect(memory.reserved.media_embedding).toBe(402_653_184);
    expect(memory.reserved.residual).toBe(268_435_456);
    expect(memory.reserved.residency).toBe(0);
    expect(memory.reserved.expert_cache).toBe(0);
    expect(memory.budgetBytes).toBe(31_138_512_896);
    expect(memory.kvPoolPages).toBe(4032);
    expect(memory.kvPageBytes).toBe(1_835_008);
    expect(memory.kvPoolUsedPages).toBe(1536);
    expect(memory.kvRamArena).toEqual({ capacity: 8_589_934_592, used: 2_147_483_648 });
    expect(memory.retainedSlots).toEqual({ capacity: 10, inUse: 7 });
    // GitHub #281: of the ten, eight on the host, in their pinned block.
    expect(memory.retainedHost).toEqual({ slots: 8, bytes: 1_860_257_792 });
    expect(memory.slotSkips).toEqual({ publish_skipped_no_slot: 12, capture_skipped_no_slot: 5, capture_skipped_no_page: 1 });
  });

  it("reads the image model's condition budget and the prefixes its jobs hold, and leaves them null on a server without them (GitHub #324)", () => {
    const { memory, unknown } = readSnapshot(parseExposition(IMAGE_LOAD_EXPOSITION));
    expect([memory.reserved.weights, memory.reserved.workspace, memory.reserved.condition_budget]).toEqual([15_460_000_000, 1_320_000_000, 12_300_000_000]);
    expect([memory.reserved.cuda_context, memory.reserved.residual, memory.kvPoolPages]).toEqual([0, 0, 0]);
    expect(memory.budgetBytes).toBe(29_100_000_000);
    expect(memory.conditionBudgetUsedBytes).toBe(1_120_000_000);
    expect(unknown).toEqual([]);

    const text = readSnapshot(parseExposition(IGNIS_EXPOSITION)).memory;
    expect([text.reserved.condition_budget, text.conditionBudgetUsedBytes]).toEqual([0, 0]);
    const older = readSnapshot(parseExposition('ignis_vram_reserved_bytes{line="weights"} 1\n')).memory;
    expect([older.reserved.condition_budget, older.conditionBudgetUsedBytes]).toEqual([null, null]);
  });

  it("reads the KV-disk tier when the scrape carries it, and leaves it null when not (spec vram-budget/03)", () => {
    const s = readSnapshot(parseExposition(KV_DISK_EXPOSITION));
    expect(s.kvDisk).toEqual({ capacity: 107_374_182_400, used: 26_843_545_600, spills: { device: 5, kv_ram: 7 }, failures: { write: 1, read: 0 } });
    expect(s.retained.spills.disk).toEqual({ checkpoint: 4, prefix: 2 });
    expect(s.retained.discards.disk).toEqual({ checkpoint: 3, prefix: 1 });
    expect(s.unknown).toEqual([]);

    const without = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect(without.kvDisk).toBeNull();
    // A tier with no series stays null, never zero.
    expect(without.retained.spills.disk).toEqual({ checkpoint: null, prefix: null });
  });

  it("flags a disk series with a label the contract does not name", () => {
    const text = `${KV_DISK_EXPOSITION}ignis_kv_disk_spills_total{from="tape"} 1
ignis_retained_state_hits_total{tier="tape",kind="prefix"} 1
`;
    expect(readSnapshot(parseExposition(text)).unknown.map((x) => x.labels.from ?? x.labels.tier)).toEqual(["tape", "tape"]);
  });

  it("moves the restart fingerprint when a disk counter moves", () => {
    const a = readSnapshot(parseExposition(KV_DISK_EXPOSITION));
    const b = readSnapshot(parseExposition(KV_DISK_EXPOSITION.replace('op="read"} 0', 'op="read"} 2')));
    expect(counterValues(a)).not.toEqual(counterValues(b));
  });

  it("reads all six retained-state families in both tiers and both kinds", () => {
    const { retained } = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect(RETAINED_FAMILY_KEYS).toEqual(["reusedTokens", "hits", "misses", "spills", "discards", "restores"]);
    // All twenty-four series the server writes (the disk rows are null: a load without the tier writes none), read against the fixture's own figures.
    expect(retained).toEqual({
      reusedTokens: { device: { checkpoint: 41_200, prefix: 9800 }, kv_ram: { checkpoint: 6400, prefix: 0 }, disk: { checkpoint: null, prefix: null } },
      hits: { device: { checkpoint: 18, prefix: 7 }, kv_ram: { checkpoint: 3, prefix: 0 }, disk: { checkpoint: null, prefix: null } },
      // Each kind its own lookup's: the checkpoint pool's and the prefix walk's (#222).
      misses: { device: { checkpoint: 11, prefix: 14 }, kv_ram: { checkpoint: 5, prefix: 16 }, disk: { checkpoint: null, prefix: null } },
      spills: { device: { checkpoint: 0, prefix: 0 }, kv_ram: { checkpoint: 6, prefix: 2 }, disk: { checkpoint: null, prefix: null } },
      discards: { device: { checkpoint: 4, prefix: 9 }, kv_ram: { checkpoint: 1, prefix: 0 }, disk: { checkpoint: null, prefix: null } },
      restores: { device: { checkpoint: 0, prefix: 0 }, kv_ram: { checkpoint: 3, prefix: 1 }, disk: { checkpoint: null, prefix: null } },
    });
  });

  it("leaves a memory series a load does not have null, and reads a zero as a zero", () => {
    // A load without vision, without a drafter and with prompt reuse off: the
    // lines it did not reserve are exported as zeros, and a load that never
    // spilled has no kv_ram series at all.
    const text = [
      'ignis_vram_reserved_bytes{line="weights"} 17179869184',
      'ignis_vram_reserved_bytes{line="media_embedding"} 0',
      'ignis_vram_reserved_bytes{line="drafter_round"} 0',
      'ignis_retained_slots{state="capacity"} 0',
      'ignis_retained_state_spills_total{tier="device",kind="checkpoint"} 0',
      'ignis_retained_state_hits_total{tier="device",kind="prefix"} 0',
      'ignis_retained_reused_tokens_total{tier="device",kind="checkpoint"} 0',
      'ignis_retained_slot_skips_total{reason="capture_skipped_no_page"} 0',
    ].join("\n");
    const s = readSnapshot(parseExposition(`${text}\n`));
    expect(s.memory.reserved.weights).toBe(17_179_869_184);
    expect(s.memory.reserved.media_embedding).toBe(0);
    expect(s.memory.reserved.drafter_round).toBe(0);
    expect(s.memory.reserved.workspace).toBeNull();
    expect(s.memory.budgetBytes).toBeNull();
    expect(s.memory.kvPoolUsedPages).toBeNull();
    expect(s.memory.kvRamArena).toEqual({ capacity: null, used: null });
    expect(s.memory.retainedSlots).toEqual({ capacity: 0, inUse: null });
    expect(s.memory.slotSkips.publish_skipped_no_slot).toBeNull();
    expect(s.memory.slotSkips.capture_skipped_no_page).toBe(0);
    expect(s.retained.spills.device.checkpoint).toBe(0);
    expect(s.retained.spills.kv_ram.checkpoint).toBeNull();
    expect(s.retained.hits.device.prefix).toBe(0);
    expect(s.retained.hits.device.checkpoint).toBeNull();
    expect(s.retained.reusedTokens.device.checkpoint).toBe(0);
    expect(s.retained.misses.kv_ram.prefix).toBeNull();
    expect(s.unknown).toEqual([]);
  });

  it("counts the retained counters towards a restart, and the memory gauges not", () => {
    const empty = emptySnapshot();
    const moved = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    // 8 plain counters, 3 reject reasons, 36 retained series (disk's 12 null without the tier), 3 skips, 4 KV-disk, then
    // Flash-Next's 32 expert hit and miss series, 2 prefetch, 2 bytes, 2
    // stall (GitHub #306), 2 n-gram rows, 2 reads, the 3 speculative totals, the 3 round shapes (#689, the mixed one #719) and the split rounds (#690)
    // (GitHub #307), the image jobs' 6 outcomes (timed_out since ADR 0058), images, 4 phases and duration count (GitHub #324), the loop guard's watched, looped, 7 outcomes, tokens and score count with the budget's closes (GitHub #330), the structured output's 3 types (tool since #611) by 3 counters and repair count (#593), the tool calls' 3 outcomes, 6 kinds and strict tools outside the subset (#608) with the values split (#610) and the keys held would close (#641), and 2 histogram counts. The speech model's 8 transcription series, audio seconds and wait count (spec speech/02).
    expect(counterValues(empty)).toHaveLength(166);
    expect(counterValues(moved).filter((v) => v !== null)).toHaveLength(40);
    const flashNext = readSnapshot(parseExposition(FLASH_NEXT_EXPOSITION));
    expect(counterValues(flashNext).filter((v) => v !== null)).toHaveLength(87);
    // The slots are gauges: occupancy falls on no restart.
    expect(counterValues(flashNext)).not.toContain(2999);
    expect(counterValues(moved)).toContain(41_200);
    expect(counterValues(moved)).toContain(12);
    expect(counterValues(moved)).not.toContain(31_138_512_896);
  });

  it("reads a 27B load as having neither an expert cache nor an n-gram table", () => {
    const s = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect(s.experts).toBeNull();
    expect(s.ngram).toBeNull();
  });

  it("reads a Flash-Next load's expert residency and n-gram families, all in the contract", () => {
    const s = readSnapshot(parseExposition(FLASH_NEXT_EXPOSITION));
    expect(s.unknown).toEqual([]);
    expect(s.accepted).toBe(42);
    const experts = s.experts!;
    expect(experts.hits.gate_up_k2).toEqual({ decode: 4000, prefill: 1200 });
    expect(experts.hits.down_k2_5).toEqual({ decode: 0, prefill: 0 });
    expect(experts.misses.down_k3).toEqual({ decode: 300, prefill: 0 });
    expect(experts.prefetchIssued).toBe(900);
    expect(experts.prefetchUsed).toBe(720);
    expect(experts.bytesMoved).toEqual({ decode: 6_000_000_000, prefill: 9_000_000_000 });
    expect(experts.stall).toEqual({ decode: 18.6, prefill: 40.25 });
    expect(experts.slots.down_k2).toEqual({ capacity: 3000, inUse: 2999 });
    expect(experts.slots.down_k4).toEqual({ capacity: 0, inUse: 0 });
    // The levers (spec #781): the lent bytes gauge, the lending counters and the extents rebalancing moved.
    expect(experts.lentBytes).toBe(1_574_649_856);
    expect(experts.lends).toBe(12);
    expect(experts.handBacks).toBe(11);
    expect(experts.handBackEvictions).toBe(20_100);
    expect(experts.handBackRelocatedBytes).toBe(15_000_000_000);
    expect(experts.transfers).toBe(3);
    expect(s.ngram).toEqual({ rows: { hot: 190_000, file: 10_000 }, reads: 6000, readBytes: 24_576_000 });
  });

  // GitHub #307: the speculative family, once a request that ran verify rounds ended.
  it("reads the speculative counters, per draft position, all in the contract", () => {
    const spec = [
      "ignis_speculative_rounds_total 10",
      "ignis_speculative_drafted_tokens_total 20",
      "ignis_speculative_accepted_tokens_total 15",
      ...Array.from({ length: 7 }, (_, j) => `ignis_speculative_position_drafted_total{position="${j + 1}"} ${j < 2 ? 10 : 0}`),
      ...Array.from({ length: 7 }, (_, j) => `ignis_speculative_position_accepted_total{position="${j + 1}"} ${[8, 7][j] ?? 0}`),
    ].join("\n");
    const s = readSnapshot(parseExposition(`${FLASH_NEXT_EXPOSITION}${spec}\n`));
    expect(s.unknown).toEqual([]);
    expect(s.speculation).toEqual({
      rounds: 10,
      drafted: 20,
      accepted: 15,
      positionDrafted: [10, 10, 0, 0, 0, 0, 0],
      positionAccepted: [8, 7, 0, 0, 0, 0, 0],
      shapeRounds: null,
      splitRounds: null,
      drafter: null,
    });
    expect(readSnapshot(parseExposition(FLASH_NEXT_EXPOSITION)).speculation).toBeNull();
    const stray = readSnapshot(parseExposition(`${FLASH_NEXT_EXPOSITION}${spec}\nignis_speculative_position_drafted_total{position="0"} 1\n`));
    expect(stray.unknown).toEqual([{ name: "ignis_speculative_position_drafted_total", labels: { position: "0" }, value: 1 }]);
    // A 15-draft load prints positions 1..15: all read, none unknown.
    const wide = ["drafted", "accepted"].flatMap((kind) => Array.from({ length: 15 }, (_, j) => `ignis_speculative_position_${kind}_total{position="${j + 1}"} ${j}`));
    const fifteen = readSnapshot(parseExposition(`${FLASH_NEXT_EXPOSITION}ignis_speculative_rounds_total 1\n${wide.join("\n")}\n`));
    expect(fifteen.unknown).toEqual([]);
    expect(fifteen.speculation?.positionDrafted).toHaveLength(15);
    expect(fifteen.speculation?.positionDrafted[14]).toBe(14);
    // The shape family (#689) is read, not unknown; a shape it does not name is.
    const shapes = (...lines: string[]) => readSnapshot(parseExposition(`${FLASH_NEXT_EXPOSITION}${spec}\n${lines.join("\n")}\n`));
    const shaped = shapes('ignis_speculative_shape_rounds_total{shape="base"} 7', 'ignis_speculative_shape_rounds_total{shape="extended"} 3');
    expect(shaped.unknown).toEqual([]);
    expect(shaped.speculation?.shapeRounds).toEqual({ base: 7, extended: 3, mixed: null });
    // The mixed shape (#719) is read too, where a server prints it.
    const mixed = shapes('ignis_speculative_shape_rounds_total{shape="base"} 7', 'ignis_speculative_shape_rounds_total{shape="extended"} 3', 'ignis_speculative_shape_rounds_total{shape="mixed"} 5');
    expect(mixed.unknown).toEqual([]);
    expect(mixed.speculation?.shapeRounds).toEqual({ base: 7, extended: 3, mixed: 5 });
    expect(shapes('ignis_speculative_shape_rounds_total{shape="narrow"} 1').unknown).toHaveLength(1);
    // The split rounds (#690) are read too, a counter with no label, and not unknown; one with a label is.
    const split = shapes('ignis_speculative_shape_rounds_total{shape="base"} 7', 'ignis_speculative_shape_rounds_total{shape="extended"} 3', "ignis_speculative_shape_split_rounds_total 4");
    expect(split.unknown).toEqual([]);
    expect(split.speculation?.splitRounds).toBe(4);
    expect(shaped.speculation?.splitRounds).toBeNull();
    expect(shapes('ignis_speculative_shape_split_rounds_total{shape="base"} 1').unknown).toHaveLength(1);
    // The drafter the load runs (#815), the 27B's or Qwen4-35B-A3B's, either one: read, not unknown; one it does not name is.
    for (const drafter of ["dflash2", "mtp"] as const) {
      const named = shapes(`ignis_speculative_drafter_info{drafter="${drafter}"} 1`);
      expect(named.unknown).toEqual([]);
      expect(named.speculation?.drafter).toBe(drafter);
    }
    // GitHub #870: and its file's hash, in `file`, as the same sample.
    const filed = shapes('ignis_speculative_drafter_info{drafter="dflash2",file="0123456789abcdef"} 1');
    expect(filed.unknown).toEqual([]);
    expect(filed.speculation?.drafter).toBe("dflash2");
    expect(shapes('ignis_speculative_drafter_info{drafter="medusa"} 1').unknown).toHaveLength(1);
    expect(shapes('ignis_speculative_drafter_info{drafter="medusa"} 1').speculation?.drafter).toBeNull();
  });

  // GitHub #330: the loop guard's family, all at once after the first watched request, and the budget's own close counter.
  it("reads the loop guard's tallies and the thinking budget's closes, all in the contract, and none from a server without them", () => {
    const s = readSnapshot(parseExposition(LOOP_GUARD_EXPOSITION));
    expect(s.unknown).toEqual([]);
    expect(s.loopGuard).toMatchObject({
      watched: 40,
      looped: 6,
      loops: { rewound: 7, closed: 1, detected: 0, too_little_kept: 2, no_room: 0, no_tokenizer: 0, submit_refused: 0 },
      rewoundTokens: 5120,
    });
    expect(s.loopGuard?.minRatio).toMatchObject({ count: 38, sum: 13.42 });
    expect(s.loopGuard?.minRatio?.bounds).toEqual([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 1, Infinity]);
    expect(s.loopGuard?.minRatio?.cumulative.slice(0, 4)).toEqual([0, 2, 4, 6]);
    expect(s.thinkingForcedCloses).toBe(3);
    const plain = readSnapshot(parseExposition(IGNIS_EXPOSITION));
    expect([plain.loopGuard, plain.thinkingForcedCloses]).toEqual([null, null]);
    const stray = readSnapshot(parseExposition(`${LOOP_GUARD_EXPOSITION}ignis_loop_guard_loops_total{outcome="mystery"} 1\n`));
    expect(stray.unknown).toEqual([{ name: "ignis_loop_guard_loops_total", labels: { outcome: "mystery" }, value: 1 }]);
  });

  // #593: the structured-output families, all at once after the first request held to a grammar.
  it("reads structured output, all in the contract, and none from a server that never served it", () => {
    const s = readSnapshot(parseExposition(STRUCTURED_EXPOSITION));
    expect(s.unknown).toEqual([]);
    expect(s.structured).toMatchObject({
      requests: { json_object: 20, json_schema: 0, tool: 4 },
      misses: { json_object: 6, json_schema: 0, tool: 0 },
      repairs: { json_object: 6, json_schema: 0, tool: 0 },
    });
    expect(s.structured?.repairTime).toMatchObject({ count: 6, sum: 0.0011 });
    expect(readSnapshot(parseExposition(IGNIS_EXPOSITION)).structured).toBeNull();
    const stray = readSnapshot(parseExposition(`${STRUCTURED_EXPOSITION}ignis_structured_misses_total{type="grammar"} 1
`));
    expect(stray.unknown).toEqual([{ name: "ignis_structured_misses_total", labels: { type: "grammar" }, value: 1 }]);
  });

  // #608: the tool-call families, all at once after the first call block read.
  it("reads the tool calls, all in the contract, and none from a server that never read one", () => {
    const s = readSnapshot(parseExposition(TOOL_CALL_EXPOSITION));
    expect(s.unknown).toEqual([]);
    expect(s.toolCalls).toEqual({
      calls: { valid: 40, invalid: 3, dropped: 1 },
      violations: { missing: 1, type: 2, enum: 0, unknown_parameter: 1, constraint: 0, undeclared_tool: 0 },
      strictOutsideSubset: 5,
      valuesSplit: 2,
      undeclaredParameters: 4,
    });
    expect(counterValues(s)).toContain(40);
    expect(readSnapshot(parseExposition(IGNIS_EXPOSITION)).toolCalls).toBeNull();
    const stray = readSnapshot(parseExposition(`${TOOL_CALL_EXPOSITION}ignis_tool_call_violations_total{kind="pattern"} 1
ignis_tool_calls_total{outcome="cut"} 1
`));
    expect(stray.unknown).toEqual([
      { name: "ignis_tool_calls_total", labels: { outcome: "cut" }, value: 1 },
      { name: "ignis_tool_call_violations_total", labels: { kind: "pattern" }, value: 1 },
    ]);
  });

  // GitHub #886: the speed options, from the load on: the switch on a text model's load, one series per option the model takes.
  it("reads the speed options' switch and each option the model takes, and none from a server that does not say them", () => {
    const text = `${IGNIS_EXPOSITION}ignis_speed_options_switch 1
ignis_speed_option_info{option="model.prefill_dense_activations",value="fp8",state="on",source="speed_options"} 1
ignis_speed_option_info{option="model.dense_decode_bits",value="8",state="off",source="flag"} 1
`;
    const s = readSnapshot(parseExposition(text));
    expect(s.unknown).toEqual([]);
    expect(s.speedOptions).toEqual({
      switch: true,
      options: [
        { option: "model.prefill_dense_activations", value: "fp8", on: true, source: "speed_options" },
        { option: "model.dense_decode_bits", value: "8", on: false, source: "flag" },
      ],
    });
    const none = readSnapshot(parseExposition(`${IGNIS_EXPOSITION}ignis_speed_options_switch 0\n`));
    expect(none.speedOptions).toEqual({ switch: false, options: [] });
    expect(readSnapshot(parseExposition(IGNIS_EXPOSITION)).speedOptions).toBeNull();
    const stray = readSnapshot(parseExposition(`${text}ignis_speed_option_info{option="model.x",value="1",state="half",source="flag"} 1\n`));
    expect(stray.unknown).toEqual([{ name: "ignis_speed_option_info", labels: { option: "model.x", value: "1", state: "half", source: "flag" }, value: 1 }]);
    expect(stray.speedOptions?.options).toHaveLength(2);
  });

  // Spec speech/02: the speech families, once the speech model was asked for a transcription.
  it("reads the speech model's transcriptions, all in the contract, and none from a server that never transcribed", () => {
    const s = readSnapshot(parseExposition(SPEECH_EXPOSITION));
    expect(s.unknown).toEqual([]);
    expect(s.speech).toMatchObject({ audioSeconds: 80, sessionsOpen: 0, queueLength: 1 });
    expect(s.speech?.transcriptions.cpu).toEqual({ completed: 4, cancelled: 0, failed: 1, timed_out: 0 });
    expect(s.speech?.transcriptions.gpu_loan.completed).toBe(0);
    expect(s.speech?.wait).toMatchObject({ count: 4, sum: 11 });
    expect(readSnapshot(parseExposition(IGNIS_EXPOSITION)).speech).toBeNull();
    const stray = readSnapshot(parseExposition(`${SPEECH_EXPOSITION}ignis_speech_transcriptions_total{executor="tpu",outcome="completed"} 1
`));
    expect(stray.unknown).toEqual([{ name: "ignis_speech_transcriptions_total", labels: { executor: "tpu", outcome: "completed" }, value: 1 }]);
  });

  // GitHub #324: the image families, once the image model admitted a job.
  it("reads the image jobs, all in the contract, and none from a text-only server", () => {
    const s = readSnapshot(parseExposition(IMAGE_EXPOSITION));
    expect(s.unknown).toEqual([]);
    expect(s.images).toMatchObject({
      jobs: { completed: 10, cancelled: 1, stopped: 0, refused: 0, failed: 1, timed_out: 0 },
      images: 21,
      phaseSeconds: { queued: 5, encoding: 3, denoising: 14, decoding: 3 },
      waiting: 2,
      running: 1,
    });
    expect(s.images?.duration).toMatchObject({ count: 10, sum: 20 });
    expect(readSnapshot(parseExposition(IGNIS_EXPOSITION)).images).toBeNull();
    const stray = readSnapshot(parseExposition(`${IMAGE_EXPOSITION}ignis_image_jobs_total{outcome="lost"} 1
`));
    expect(stray.unknown).toEqual([{ name: "ignis_image_jobs_total", labels: { outcome: "lost" }, value: 1 }]);
  });

  it("reads no stall from a server that does not time it yet", () => {
    const text = FLASH_NEXT_EXPOSITION.split("\n")
      .filter((line) => !line.includes("ignis_expert_residency_stall_seconds_total"))
      .join("\n");
    const s = readSnapshot(parseExposition(text));
    expect(s.unknown).toEqual([]);
    expect(s.experts?.stall).toEqual({ decode: null, prefill: null });
  });

  it("reads the slots' capacity alone from a server without occupancy", () => {
    const text = FLASH_NEXT_EXPOSITION.split("\n")
      .filter((line) => !line.includes('state="in_use"}'))
      .join("\n");
    const s = readSnapshot(parseExposition(text));
    expect(s.experts?.slots.gate_up_k4).toEqual({ capacity: 400, inUse: null });
  });

  it("reads the levers as absent from a server that does not export them, the rest of the cache still read (spec #781)", () => {
    const text = FLASH_NEXT_EXPOSITION.split("\n")
      .filter((line) => !/ignis_expert_cache_(lent_bytes|lends|hand_back|transfers)/.test(line))
      .join("\n");
    const s = readSnapshot(parseExposition(text));
    expect(s.experts).not.toBeNull();
    expect(s.experts).toMatchObject({ transfers: null, lentBytes: null, lends: null, handBacks: null, handBackEvictions: null, handBackRelocatedBytes: null });
    expect(s.experts?.slots.down_k2).toEqual({ capacity: 3000, inUse: 2999 });
  });

  it("lists an expert class or n-gram source the contract does not name", () => {
    const text = `${FLASH_NEXT_EXPOSITION}ignis_expert_cache_hits_total{class="up_k8",phase="decode"} 1\nignis_ngram_rows_total{source="disk"} 2\n`;
    const s = readSnapshot(parseExposition(text));
    expect(s.unknown).toEqual([
      { name: "ignis_expert_cache_hits_total", labels: { class: "up_k8", phase: "decode" }, value: 1 },
      { name: "ignis_ngram_rows_total", labels: { source: "disk" }, value: 2 },
    ]);
  });

  it("lists series outside the contract instead of dropping them", () => {
    const text = `${IGNIS_EXPOSITION}# TYPE process_cpu_seconds_total counter\nprocess_cpu_seconds_total 3\nignis_future{a="b"} 1\n`;
    const s = readSnapshot(parseExposition(text));
    expect(s.unknown).toEqual([
      { name: "process_cpu_seconds_total", labels: {}, value: 3 },
      { name: "ignis_future", labels: { a: "b" }, value: 1 },
    ]);
  });

  it("lists a label value the contract does not name, on a metric it does", () => {
    const text = IGNIS_EXPOSITION.replace(
      'ignis_scheduler_requests{state="running"} 5',
      'ignis_scheduler_requests{state="running"} 5\nignis_scheduler_requests{state="prefilling"} 1',
    ).replace('reason="oversized"} 0', 'reason="oversized"} 0\nignis_requests_rejected_total{reason="shutdown"} 2');
    const s = readSnapshot(parseExposition(text));
    expect(s.running).toBe(5);
    expect(s.unknown).toEqual([
      { name: "ignis_scheduler_requests", labels: { state: "prefilling" }, value: 1 },
      { name: "ignis_requests_rejected_total", labels: { reason: "shutdown" }, value: 2 },
    ]);
  });
});

describe("a Flash-Next load's two plan lines (GitHub #306)", () => {
  it("reads the residency and the expert cache beside the plan's twelve", () => {
    const text = IGNIS_EXPOSITION.replace('line="residency"} 0', 'line="residency"} 2147483648').replace('line="expert_cache"} 0', 'line="expert_cache"} 16106127360');
    const { memory } = readSnapshot(parseExposition(text));
    expect(memory.reserved.residency).toBe(2_147_483_648);
    expect(memory.reserved.expert_cache).toBe(16_106_127_360);
  });

  it("leaves them unread on a server that predates them", () => {
    const text = IGNIS_EXPOSITION.replace(/ignis_vram_reserved_bytes\{line="(residency|expert_cache)"\} 0\n/g, "");
    const { memory } = readSnapshot(parseExposition(text));
    expect(memory.reserved.residency).toBeNull();
    expect(memory.reserved.expert_cache).toBeNull();
    expect(memory.reserved.weights).toBe(17_179_869_184);
  });
});
