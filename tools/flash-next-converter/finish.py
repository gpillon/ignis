"""After the last layer: the head over the three streams, the stored references, the G1
fixture, the routing traces, the kernel references, the verdicts, converter.json and the
plain report.
"""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import torch

import corpus as corpus_mod
import layout
import nonexpert
import pipeline as P
import scoring
import trellis

SLICE = 512


def _git(repo, *args):
    try:
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=60).stdout.strip()
    except OSError:
        return ""


class Head:
    """mixer -> lm_head, in BF16 (the checkpoint) or as the artifact holds it (FP8)."""

    def __init__(self, conv, quantized):
        mq, src, dev = conv.mq, conv.src, conv.dev
        g = os.path.join(conv.work, "global")
        sd = src.load(P.PFX + "hyper_connection_mixer.")
        lm = src.get("lm_head.weight")
        if quantized:
            w = nonexpert.fp8_weights(g, "cpu")
            sd = {k: (w["hyper_connection_mixer." + k] if "hyper_connection_mixer." + k in w else v) for k, v in sd.items()}
            lm = w["lm_head.weight"]
        with torch.device("meta"):
            self.mixer = mq.Qwen4ExpTextGatedResidual(conv.cfg, use_combine=False)
        self.mixer.load_state_dict(sd, assign=True)
        self.mixer = self.mixer.to(dev, torch.bfloat16).eval()
        self.lm = lm.to(dev, torch.bfloat16)

    def logits(self, h):
        """(T, streams * hidden) bf16 states -> (T, vocab) fp32 logits (bf16 matmul, upcast)."""
        return (self.mixer(h[None])[0] @ self.lm.T).float()


class RefWriter:
    """flash-next-layout.md §10: one reference set's files."""

    def __init__(self, root, name):
        self.dir = os.path.join(root, name)
        os.makedirs(self.dir, exist_ok=True)
        self.parts = defaultdict(list)
        self.windows = []
        self.first = 0

    def window(self, meta, tokens, valid):
        self.windows.append(dict(meta, index=len(self.windows), length=len(tokens), valid=valid,
                                 first_position=self.first))
        self.parts["tokens"].append(np.asarray(tokens, dtype="<u4"))
        self.first += valid

    def add(self, **arrays):
        for k, v in arrays.items():
            self.parts[k].append(v.cpu().numpy())

    def close(self):
        names = {"tokens": "tokens.u32", "r_ids": "bf16_top64_ids.i32", "r_lp": "bf16_top64_lp.f32",
                 "r_lse": "bf16_lse.f32", "q_arg": "q_argmax.i32", "q_ids": "q_top64_ids.i32", "q_lp": "q_top64_lp.f32",
                 "q_lse": "q_lse.f32"}
        dt = {"tokens": "<u4", "r_ids": "<i4", "r_lp": "<f4", "r_lse": "<f4", "q_arg": "<i4", "q_ids": "<i4",
              "q_lp": "<f4", "q_lse": "<f4"}
        for k, fname in names.items():
            np.concatenate(self.parts[k]).astype(dt[k]).tofile(os.path.join(self.dir, fname))
        layout.write_json_atomic(os.path.join(self.dir, "manifest.json"),
                                 {"windows": self.windows, "positions": self.first, "top": scoring.TOP,
                                  "position_rule": "row p of a window is the distribution after tokens [0..p]"})


def _score_window(heads, states, tokens, valid, writer, acc, kind, mm=(), letters=None, attrib=True):
    """One window through the heads: stores its references, accumulates its metrics.
    `mm`: MMLU marks (position before the answer letter, gold, options, category)."""
    hb, hq = heads["bf16"], heads["q"]
    ref_h, q_h = states["bf16"], states["q"]
    f8_h = states.get("f8")
    tgt_all = torch.tensor(tokens[1:valid], device=ref_h.device)
    letters_t = torch.tensor(letters, device=ref_h.device) if mm else None
    argmax_q, argmax_r = [], []
    for s in range(0, valid, SLICE):
        e = min(s + SLICE, valid)
        lr_raw = hb.logits(ref_h[s:e])
        lse_r = torch.logsumexp(lr_raw, -1)
        lr = lr_raw - lse_r[:, None]
        del lr_raw
        lq_raw = hq.logits(q_h[s:e])
        lse_q = torch.logsumexp(lq_raw, -1)
        lq = lq_raw - lse_q[:, None]
        del lq_raw
        r_ids, r_lp, q_ids, q_lp = [], [], [], []
        for t in range(0, e - s, 128):
            a, b = scoring.top_k(lr[t:t + 128], scoring.TOP)
            r_ids.append(a), r_lp.append(b)
            a, b = scoring.top_k(lq[t:t + 128], scoring.TOP)
            q_ids.append(a), q_lp.append(b)
        r_ids, r_lp, q_ids, q_lp = map(torch.cat, (r_ids, r_lp, q_ids, q_lp))
        aq, ar = scoring.argmax(lq), scoring.argmax(lr)
        writer.add(r_ids=r_ids.int(), r_lp=r_lp, r_lse=lse_r, q_arg=aq.int(), q_ids=q_ids.int(), q_lp=q_lp,
                   q_lse=lse_q)
        argmax_q.append(aq.cpu()), argmax_r.append(ar.cpu())
        n = min(e, valid - 1) - s            # positions with a next token
        lf = None
        if n > 0:
            tgt = tgt_all[s:s + n]
            acc["q"]["kl"][kind].append(scoring.kl_exact(lr[:n], lq[:n]).cpu())
            acc["q"]["kl64"][kind].append(scoring.kl_top64(r_ids[:n], r_lp[:n], lq[:n]).cpu())
            acc["q"]["top1"][kind].append((ar[:n] == aq[:n]).float().cpu())
            acc["q"]["nll"][kind].append(-lq[:n].gather(1, tgt[:, None])[:, 0].cpu())
            acc["ref"]["nll"][kind].append(-lr[:n].gather(1, tgt[:, None])[:, 0].cpu())
            if f8_h is not None:
                lf = torch.log_softmax(hq.logits(f8_h[s:s + n]), -1)
                acc["f8"]["kl"][kind].append(scoring.kl_exact(lr[:n], lf).cpu())
                acc["f8"]["kl64"][kind].append(scoring.kl_top64(r_ids[:n], r_lp[:n], lf).cpu())
                acc["f8"]["top1"][kind].append((ar[:n] == scoring.argmax(lf)).float().cpu())
            if attrib:
                lh = torch.log_softmax(hq.logits(ref_h[s:s + n]), -1)
                acc["head"]["kl"][kind].append(scoring.kl_exact(lr[:n], lh).cpu())
                del lh
        for pos, gold, nopt, _cat in mm:
            if s <= pos < s + max(n, 0):
                for name, lp in (("ref", lr), ("q", lq), ("f8", lf)):
                    if lp is not None:
                        sc = lp[pos - s][letters_t]
                        acc["mmlu"][name].append((int(sc[:nopt].argmax()), gold))
        del lr, lq, lf
    return torch.cat(argmax_q), torch.cat(argmax_r)


def _accumulator():
    """stream -> measure -> domain -> [per-position tensors], plus MMLU (answer, gold) rows."""
    acc = {k: defaultdict(lambda: defaultdict(list)) for k in ("q", "f8", "ref", "head")}
    acc["mmlu"] = defaultdict(list)
    return acc


def head_pass(conv, state, refs_root):
    dev = conv.dev
    heads = {"bf16": Head(conv, quantized=False), "q": Head(conv, quantized=True)}
    acc = _accumulator()
    letters = conv.corpus.letter_ids
    with torch.no_grad():
        w = RefWriter(refs_root, "test2048")
        for j, ci in enumerate(conv.test_sel):
            c = conv.chunks[ci]
            states = {"bf16": state["bf16.chunks"][ci].to(dev), "q": state["q.test"][j].to(dev),
                      "f8": state["f8.test"][j].to(dev)}
            w.window({"kind": c["kind"], "source": c["source"]}, c["ids"], c["valid"])
            marks = [(m[0], m[1], m[2], m[3] if len(m) > 3 else "") for m in c["mmlu"]]
            _score_window(heads, states, c["ids"], c["valid"], w, acc, c["kind"], mm=marks, letters=letters)
            del states
        w.close()
        long_acc = _accumulator()
        w = RefWriter(refs_root, "long8192")
        for j, x in enumerate(conv.corpus.long):
            states = {"bf16": state["bf16.long"][j].to(dev), "q": state["q.long"][j].to(dev)}
            w.window({"kind": x["kind"], "source": x["source"]}, x["ids"], 8192)
            _score_window(heads, states, x["ids"], 8192, w, long_acc, x["kind"], attrib=False)
        w.close()
        g1 = []
        w = RefWriter(refs_root, "canary")
        canary_acc = _accumulator()
        for j, x in enumerate(conv.canary):
            seq = x["prompt_ids"] + x["token_ids"]
            states = {"bf16": state["bf16.canary"][j].to(dev), "q": state["q.canary"][j].to(dev)}
            w.window({"kind": "canary", "source": x["id"]}, seq, len(seq))
            aq, ar = _score_window(heads, states, seq, len(seq), w, canary_acc, "canary", attrib=False)
            lp = len(x["prompt_ids"])
            n = len(x["token_ids"])
            g1.append({"id": x["id"], "prompt": x["prompt"], "text": x["text"], "token_ids": x["token_ids"],
                       "prompt_token_ids": x["prompt_ids"],
                       "expected_argmax": aq[lp - 1:lp - 1 + n].tolist(),
                       "bf16_argmax": ar[lp - 1:lp - 1 + n].tolist()})
        w.close()
    fixture = {"model": f"{conv.ckpt.name}-ignis", "max_tokens": 32, "prompts": g1, "render": conv.canary_render,
               "reference": "quantized", "canary_source_model": conv.canary_fixture_model}
    layout.write_json_atomic(os.path.join(refs_root, f"g1_{conv.ckpt.slug}.json"), fixture)
    del heads
    torch.cuda.empty_cache()
    return acc, long_acc, canary_acc, fixture


def _mean(parts):
    return float(torch.cat(parts).mean()) if parts else float("nan")


def summarize(acc):
    """Per-domain means of the per-position measures: KLD exact and top-64, top-1, perplexity."""
    out = {}
    for v in ("q", "f8"):
        out[v] = {}
        for kind in sorted(acc[v]["kl"]):
            out[v][kind] = {"kld": _mean(acc[v]["kl"][kind]), "kld_top64": _mean(acc[v]["kl64"][kind]),
                            "top1": _mean(acc[v]["top1"][kind])}
            if v == "q":
                out[v][kind]["ppl"] = float(np.exp(_mean(acc["q"]["nll"][kind])))
                out[v][kind]["ppl_bf16"] = float(np.exp(_mean(acc["ref"]["nll"][kind])))
    out["head_fp8_only"] = {k: _mean(v) for k, v in acc["head"]["kl"].items()}
    return out


def traces(conv, root):
    os.makedirs(root, exist_ok=True)
    out = []
    groups = defaultdict(list)
    for j, ci in enumerate(conv.test_sel):
        groups[conv.chunks[ci]["kind"]].append(j)
    sets = [(k, "test", js, P.CH, [conv.chunks[conv.test_sel[j]]["valid"] for j in js]) for k, js in groups.items()]
    sets.append(("long8192", "long", list(range(len(conv.corpus.long))), 8192, [8192] * len(conv.corpus.long)))
    for name, s, js, T, valids in sets:
        rows = np.concatenate([j * T + np.arange(v) for j, v in zip(js, valids)])
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        k = conv.g.experts_per_token
        for what, dt, width, fname in (("experts", "<i2", k, "experts.i16"), ("weights", "<f2", k, "weights.f16"),
                                       ("lookahead", "<i2", 2 * k, "lookahead.i16")):
            arr = np.empty((rows.size, conv.n_layers, width), dtype=dt)
            for L in range(conv.n_layers):
                arr[:, L] = np.load(os.path.join(conv.layer_dir(L), f"route_{s}_{what}.npy"), mmap_mode="r")[rows]
            arr.tofile(os.path.join(d, fname))
        layout.write_json_atomic(os.path.join(d, "manifest.json"), {
            "tokens": int(rows.size), "layers": conv.n_layers, "set": s, "chunks": js, "valid": valids,
            "stream": "quantized", "order": "token-major (N, layers, k)"})
        out.append({"domain": name, "tokens": int(rows.size)})
    return out


def redecode_work_files(conv, samples):
    """Re-decodes the sampled projections from the work files: catches a work file that changed
    after the pass. The check of the container itself is `convert.py verify` after packing."""
    bad, shapes = [], conv.g.shapes
    for s in samples:
        d = conv.layer_dir(s["layer"])
        index = {(e.expert, e.proj): e for e in layout.read_index(os.path.join(d, "experts.idx"), shapes)}
        en = index[(s["expert"], s["proj"])]
        w = trellis.decode(layout.read_record(os.path.join(d, "experts.bin"), en, shapes), en.k2, en.proj, conv.dev)
        if hashlib.sha256(w.to(torch.bfloat16).cpu().view(torch.int16).numpy().tobytes()).hexdigest() != s["sha256"]:
            bad.append(f"L{s['layer']} {s['class']} expert {s['expert']}")
    return {"projections_checked": len(samples), "bit_identical": not bad, "mismatches": bad}


def kernel_references(conv, layers, refs_root):
    """Spec 02's machine-local inputs: trellis checksums and the whole-MoE-block recordings."""
    checks = [c for l in layers for c in l.get("trellis_checksums", [])]
    layout.write_json_atomic(os.path.join(refs_root, "trellis_checksums.json"), {
        "checksum": "sum_i u16(reconstruct fp16 bits[i]) * (lowbias32(i) | 1) mod 2^64, row-major (in, out)",
        "revision": conv.ckpt.revision, "entries": checks})
    for l in layers:
        src = os.path.join(conv.layer_dir(l["layer"]), "moe_block")
        if os.path.isdir(src):
            dst = os.path.join(refs_root, "moe_block", f"L{l['layer']:02d}")
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
    return len(checks)


FP8_FLAG_KLD = 0.01


def verdict(layers, summary, mmlu_rows, redecode_ok, budget, full, study=True):
    """The acceptance verdicts of spec 01 from the pass's measurements (pure, unit-tested).
    `mmlu_rows`: {"ref"|"q"|"f8": [(answer, gold)]}. Returns the record and the exit code.
    `study`: the layers are Flash-Next's, whose MoE error, KLD and MMLU proxy have baselines to judge by;
    another model's are recorded for the owner, and it is judged on its rates and the re-decode alone."""
    rates = {p: float(np.mean([l["rates"][p] for l in layers])) for p in ("gu", "dn")}
    a2 = all(rates[p] <= budget + 1e-12 for p in rates) and all(
        set(l["k2"][p]) <= set(layout.K2_SET) for l in layers for p in ("gu", "dn"))
    dbs = [l["moe_db"] for l in layers]
    mean15 = float(np.mean(dbs[1:6])) if len(dbs) >= 6 else None
    worse = [l["layer"] for l in layers if study and l["moe_db"] > P.RUN6_DB[l["layer"]] + 1.0]
    a3 = (mean15 is not None and mean15 <= P.RUN8_MEAN_1_5 + 0.5) if study else None
    kld = {"quantized": {}, "fp8_only": {}}
    a4_kld = True
    for kind, s in summary["q"].items():
        lim = 1.1 * P.RUN6_KLD[kind] if study and kind in P.RUN6_KLD else None
        ok = lim is None or s["kld"] <= lim
        a4_kld &= ok
        kld["quantized"][kind] = dict(
            s, run6=P.RUN6_KLD.get(kind, P.RUN6_KLD_INFO.get(kind)) if study else None, limit=lim, within=ok)
    flags = []
    for kind, s in summary["f8"].items():
        kld["fp8_only"][kind] = dict(s, run6_fp8=P.RUN6_FP8_KLD.get(kind) if study else None)
        if s["kld"] > FP8_FLAG_KLD:
            flags.append(f"FP8-only KLD {s['kld']:.4f} > {FP8_FLAG_KLD} on {kind}: the FP8 non-experts cost measurably")
    ok_ref = [a == g for a, g in mmlu_rows.get("ref", [])]
    mmlu = {"n": len(ok_ref), "bf16": float(np.mean(ok_ref)) if ok_ref else None, "mcnemar": {}}
    a4_mmlu = True
    for v, name in (("q", "quantized"), ("f8", "fp8_only")):
        okv = [a == g for a, g in mmlu_rows.get(v, [])]
        mmlu[name] = float(np.mean(okv)) if okv else None
        lost, gained, p = scoring.paired(ok_ref, okv)
        mmlu["mcnemar"][name] = {"lost": lost, "gained": gained, "p": p}
        if v == "q":
            significantly_below = lost > gained and p <= 0.05
            a4_mmlu = mmlu[name] is not None and mmlu[name] >= P.MMLU_FLOOR and not significantly_below
    if not study:
        a4_kld = a4_mmlu = None
    a4 = a4_kld and a4_mmlu
    if not full:
        word, code = "DRY-RUN", 0
    elif a2 and a3 is not False and a4 is not False and redecode_ok:
        word, code = "PASS", 0
    else:
        word, code = "FAIL", 3
    return {"verdict": word, "rates": rates, "flags": flags,
            "acceptance2": {"pass": a2, "budget": budget},
            "acceptance3": {"mean_db_layers_1_5": mean15, "run8_mean_db_layers_1_5": P.RUN8_MEAN_1_5 if study else None,
                            "named_layers_worse_than_run6_by_1db": worse, "pass": a3},
            "kld": kld, "mmlu": mmlu,
            "acceptance4": {"pass": a4, "kld_pass": a4_kld, "mmlu_pass": a4_mmlu,
                            "fallback": "re-convert at a 3.0-bit mean into a new -Out: -Extra \"--budget 3.0\" "
                                        "(45.3 GB pinned)" if study else "the owner decides (ADR 0044)"}}, code


def _tokens(chunks, cal):
    out = defaultdict(int)
    for c in chunks:
        if bool(c["cal"]) == cal and (cal or c["test"]):
            out[c["kind"]] += c["valid"]
    return dict(out)


def k_classes(layers, shapes=layout.SHAPES):
    """Per K class: projection count, record bytes, calibration selections landing on it, share."""
    counts, selections = defaultdict(int), defaultdict(int)
    for l in layers:
        tr = l["expert_traffic"]
        for p in ("gu", "dn"):
            for e, k2 in enumerate(l["k2"][p]):
                counts[(p, k2)] += 1
                selections[(p, k2)] += tr[e]
    total = sum(sum(l["expert_traffic"]) for l in layers)
    out = []
    for p in ("gu", "dn"):
        for k2 in layout.K2_SET:
            out.append({"class": f"{p}-{k2 / 2:g}", "k2": k2, "projections": counts[(p, k2)],
                        "record_bytes": layout.record_bytes(p, k2, shapes), "selections": selections[(p, k2)],
                        "traffic_share": selections[(p, k2)] / total if total else 0.0})
    return out


def finish(conv, state, t_start):
    log = conv.log
    refs_root = os.path.join(conv.out, "references")
    t0 = time.time()
    acc, long_acc, canary_acc, fixture = head_pass(conv, state, refs_root)
    log(f"head and references: {time.time() - t0:.0f}s")
    state.clear()
    summary = summarize(acc)
    long_summary = summarize(long_acc)
    tr = traces(conv, os.path.join(conv.out, "traces"))
    layers = [json.load(open(os.path.join(conv.layer_dir(L), "layer.json"))) for L in range(conv.n_layers)]
    samples = [s for l in layers for s in l["decode_sha256"]]
    rd = redecode_work_files(conv, samples)
    n_checks = kernel_references(conv, layers, refs_root)
    full = conv.n_layers == conv.g.layers and conv.table_shards == conv.g.table_shards
    v, code = verdict(layers, summary, acc["mmlu"], rd["bit_identical"], conv.args.budget, full, conv.study)
    hot = json.load(open(os.path.join(conv.work, "ngram", "hot_rows.json")))
    man = json.load(open(corpus_mod.MANIFEST))
    sources = [s for e in conv.corpus.manifest for s in e["sources"]] + man["canary"]["sources"] + \
        [s for c in man["hot_sample"]["corpora"] for s in c["sources"]]
    repo = conv.args.repo
    stored = {p: float(np.mean([l["stored_rates"][p] for l in layers])) for p in ("gu", "dn")}
    record = {
        "schema": P.CONVERTER_SCHEMA,
        **({} if conv.study else {"model": conv.ckpt.name}),
        "status": "complete" if full else "dry-run",
        "verdict": v["verdict"],
        "flags": v["flags"],
        "source": {"repo": conv.ckpt.repo, "revision": conv.ckpt.revision},
        "converter": {"commit": _git(repo, "rev-parse", "HEAD"),
                      "dirty": bool(_git(repo, "status", "--porcelain", "--", "tools/flash-next-converter")),
                      "seed_rule": "exllamav3 seed L*10000 + proj*1000 + expert (proj 0 gate/up, 1 down)",
                      "command": " ".join(sys.argv), "run": conv.run_record()},
        "versions": {"exllamav3": md.version("exllamav3"), "transformers": md.version("transformers"),
                     "torch": torch.__version__, "python": platform.python_version()},
        "quantizer": {"codebook": "mul1", "apply_out_scales": True, "K_set": [k / 2 for k in layout.K2_SET],
                      "hessian": "g^2-weighted per-expert input metric on calibration tokens; gate/up shrunk 5% "
                                 "toward the layer H, down 5% toward I; an expert with no calibration token takes "
                                 "the layer H (gate/up) and its all-token activation moment (down)",
                      "budget_bits": conv.args.budget, "batch": P.BQ,
                      "hessian_fallback": {l["layer"]: l.get("hessian_fallback", []) for l in layers}},
        "corpus": {"manifest": conv.corpus.manifest, "licences": corpus_mod.licences(man, sources),
                   "calibration_chunks": sum(1 for c in conv.chunks if c["cal"]),
                   "test_chunks": len(conv.test_sel),
                   "tokens_per_domain": {"calibration": _tokens(conv.chunks, True),
                                         "test": _tokens(conv.chunks, False)},
                   "long8192": [{"window": x["window"], "start": x["start"], "kind": x["kind"]}
                                for x in conv.corpus.long],
                   "canary": [x["id"] for x in conv.canary],
                   "hot_sample_tokens": hot.get("sample_tokens")},
        "k_map": {"layers": [{"layer": l["layer"], "gu": l["k2"]["gu"], "dn": l["k2"]["dn"]} for l in layers]},
        "k_hist": [{"layer": l["layer"], **{p: dict(zip(["2", "2.5", "3", "4"], l["k_hist"][p]))
                                            for p in ("gu", "dn")}} for l in layers],
        "rates": {"per_layer": [{"layer": l["layer"], "gu": l["rates"]["gu"], "dn": l["rates"]["dn"],
                                 "gu_stored": l["stored_rates"]["gu"], "dn_stored": l["stored_rates"]["dn"]}
                                for l in layers],
                  "mean": {"gu": v["rates"]["gu"], "dn": v["rates"]["dn"], "gu_stored": stored["gu"],
                           "dn_stored": stored["dn"]}},
        "k_classes": k_classes(layers, conv.g.shapes),
        "expert_traffic": {"layers": [{"layer": l["layer"], "counts": l["expert_traffic"]} for l in layers]},
        "moe_error_db": [{"layer": l["layer"], "db": l["moe_db"], "run6_db": l["run6_db"], "run8_db": l["run8_db"],
                          "per_kind_db": l["moe_db_kind"]} for l in layers],
        "acceptance2": v["acceptance2"],
        "acceptance3": v["acceptance3"],
        "kld": v["kld"],
        "kld_long8192": long_summary,
        "kld_head_fp8_only": summary["head_fp8_only"],
        "mmlu": v["mmlu"],
        "acceptance4": v["acceptance4"],
        "experts_bin": [{"layer": l["layer"], **l["experts_bin"]} for l in layers],
        "decode_sha256": [{"layer": s["layer"], "class": s["class"], "expert": s["expert"], "sha256": s["sha256"]}
                          for s in samples],
        "self_check": {"work_files": rd, "container": "convert.py verify, after packing"},
        "ngram": {"rows": hot["table_rows"], "row_bytes": hot["row_bytes"], "hot_rows": hot["rows"],
                  "hot_rows_bytes": hot["bytes"], "shards_converted": conv.table_shards},
        "references": {"dir": "references", "sets": ["test2048", "long8192", "canary"], "g1": f"g1_{conv.ckpt.slug}.json",
                       "trellis_checksums": n_checks,
                       "moe_block": [f"L{L:02d}" for L in P.moe_block_layers(conv.g) if L < conv.n_layers]},
        "traces": {"dir": "traces", "domains": tr},
        "time_s": {"total": time.time() - t_start, "per_layer": [l["time_s"] for l in layers]},
    }
    layout.write_json_atomic(os.path.join(conv.work, "converter.json"), record)
    report = render_report(record, layers)
    with open(os.path.join(conv.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    log(report)
    return code


def render_report(r, layers):
    L = []
    L.append(f"{r.get('model', 'Flash-Next')} conversion: {r['verdict']} ({r['status']})")
    L.append(f"source {r['source']['repo']}@{r['source']['revision']}  converter {r['converter']['commit']}"
             f"{' (dirty)' if r['converter']['dirty'] else ''}  exllamav3 {r['versions']['exllamav3']}  "
             f"transformers {r['versions']['transformers']}")
    m = r["rates"]["mean"]
    a2 = r["acceptance2"]
    L.append(f"rate (K + scales, b/w): gate/up {m['gu']:.4f}  down {m['dn']:.4f} (budget {a2['budget']})   stored "
             f"incl. 4 KiB padding: {m['gu_stored']:.4f} / {m['dn_stored']:.4f}   acceptance 2 "
             f"{'PASS' if a2['pass'] else 'FAIL'}")
    L.append("")
    L.append("layer | MoE dB | run 6 | run 8 | K hist gu [2,2.5,3,4] | K hist dn | time s")
    for l in layers:
        r8 = f"{l['run8_db']:.2f}" if l["run8_db"] is not None else "  -  "
        r6 = f"{l['run6_db']:.2f}" if l["run6_db"] is not None else "  -  "
        L.append(f"{l['layer']:5d} | {l['moe_db']:6.2f} | {r6:>6} | {r8:>6} | {l['k_hist']['gu']} | "
                 f"{l['k_hist']['dn']} | {l['time_s']:.0f}")
    a3 = r["acceptance3"]
    L.append(f"mean dB layers 1-5 {a3['mean_db_layers_1_5']} (run 8 {a3['run8_mean_db_layers_1_5']}, limit +0.5): "
             f"{'not judged (no baseline)' if a3['pass'] is None else 'PASS' if a3['pass'] else 'FAIL'}; layers worse than run 6 by > 1 dB: "
             f"{a3['named_layers_worse_than_run6_by_1db'] or 'none'}")
    L.append("")
    L.append("KLD vs BF16 (test chunks) | quantized exact / top-64 / top-1 | limit (run 6 x 1.1) | "
             "FP8-only exact | run 6 FP8-only")
    for kind, s in r["kld"]["quantized"].items():
        f = r["kld"]["fp8_only"].get(kind, {})
        lim = f"{s['limit']:.3f}" if s["limit"] is not None else "  -  "
        L.append(f"  {kind:6s} {s['kld']:.4f} / {s['kld_top64']:.4f} / {s['top1'] * 100:.1f}% | {lim} "
                 f"{'ok' if s['within'] else 'OVER'} | {f.get('kld', float('nan')):.4f} | {f.get('run6_fp8')}")
    L.append("head alone in FP8 (BF16 stream, KLD): " + ", ".join(
        f"{k} {v:.4f}" for k, v in r["kld_head_fp8_only"].items()))
    mm, a4 = r["mmlu"], r["acceptance4"]
    L.append(f"MMLU-Pro proxy (n={mm['n']}): BF16 {mm['bf16']}, quantized {mm['quantized']} "
             f"(lost/gained/p {mm['mcnemar']['quantized']}), FP8-only {mm['fp8_only']} "
             f"({mm['mcnemar']['fp8_only']})" + (f"; floor {P.MMLU_FLOOR}" if a4["pass"] is not None else ""))
    L.append("acceptance 4: " + (f"not judged; {a4['fallback']}" if a4["pass"] is None else
                                 "PASS" if a4["pass"] else f"FAIL; fallback: {a4['fallback']}"))
    for fl in r["flags"]:
        L.append(f"FLAG {fl}")
    sc = r["self_check"]["work_files"]
    L.append(f"self-check (work files): {sc['projections_checked']} projections re-decoded, bit-identical "
             f"{sc['bit_identical']}; the container check is `convert.py verify` after packing")
    L.append(f"time: {r['time_s']['total'] / 3600:.2f} h")
    return "\n".join(L) + "\n"
