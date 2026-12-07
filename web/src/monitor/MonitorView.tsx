import { type ReactNode, useMemo, useState } from "react";
import { forgetKey } from "../api/auth.ts";
import { IconChevron, IconHealth, IconPause, IconPlay } from "../ui/icons.tsx";
import { Distribution, Legend, type Series, Sparkline, TimeChart } from "./charts.tsx";
import {
  type Counter,
  type Dashboard,
  deriveDashboard,
  EVICTION_TIERS,
  type EvictionTierName,
  type Evictions,
  type Experts,
  type HealthLevel,
  type Latency,
  type Memory,
  type Meter,
  type Ngram,
  type Images,
  type Speech,
  type Reasoning,
  type StructuredOutputCard,
  type ToolCallsCard,
  type Speculation,
  RATE_SPAN_MS,
  TOKENS_PER_KV_PAGE,
  TREND_SPAN_MS,
} from "./derive.ts";
import { formatAgo, formatBound, formatBytes, formatCount, formatMs, formatNumber, formatSeconds, formatShortSeconds, formatShare, formatWindow } from "./format.ts";
import { bucketCounts } from "./quantile.ts";
import type { MonitorState } from "./scrape.ts";
import {
  type Drafter,
  IMAGE_OUTCOMES,
  SPEECH_OUTCOMES,
  LOOP_OUTCOMES,
  type LoopOutcome,
  REJECT_REASONS,
  type RejectReason,
  RETAINED_FAMILY_KEYS,
  RETAINED_KINDS,
  RETAINED_TIERS,
  type RetainedFamily,
  type RetainedKind,
  type RetainedTier,
  SLOT_SKIP_REASONS,
  type SlotSkipReason,
  type SpeedOptions,
  TOOL_CALL_VIOLATIONS,
  type ToolCallViolation,
  type VramLine,
} from "./snapshot.ts";
import { setMonitorInterval, setMonitorPaused, useNow } from "./useMonitor.ts";

// The Monitor (GitHub #165, #217): a live dashboard over ignis's Prometheus
// exposition, scraped by this browser from /ui/metrics. It leads with a
// verdict in words, then throughput and load, admission, latency, the memory
// this load reserved and what is occupied of it, cache pressure and the
// scraper itself; every series is also in the table at the foot. Only ADR
// 0017's contract, with ADR 0030's memory series, is drawn — no
// invented metrics, and every ratio is computed here from two series that are
// both on the page.

const WINDOWS = [
  { ms: 60_000, label: "1m" },
  { ms: 300_000, label: "5m" },
  { ms: 900_000, label: "15m" },
];
const INTERVALS = [
  { ms: 2_000, label: "2s" },
  { ms: 3_000, label: "3s" },
  { ms: 5_000, label: "5s" },
];

const REASON_LABEL: Record<RejectReason, string> = { full: "Engine full", unknown_model: "Unknown model", oversized: "Oversized" };

const VERDICT: Record<HealthLevel, { label: string; color: string }> = {
  idle: { label: "Idle", color: "var(--ash)" },
  healthy: { label: "Healthy", color: "var(--good)" },
  busy: { label: "Busy", color: "var(--warn)" },
  saturated: { label: "Saturated", color: "var(--fault)" },
};

/** A series' latest known value as text. */
const latestOf = (s: Series, format: (v: number) => string) => {
  const v = s.values.at(-1);
  return v === null || v === undefined ? "—" : format(v);
};

export function MonitorView({ state }: { state: MonitorState }) {
  const [windowMs, setWindowMs] = useState(300_000);
  const now = useNow(1000);
  const dash = useMemo(() => deriveDashboard(state.points, windowMs), [state.points, windowMs]);
  const late = state.availability === "on" && !state.paused && state.last !== null && now - state.last.at > 3 * state.intervalMs + 1000;

  return (
    <main aria-label="Monitor" className="min-h-0 flex-1 overflow-y-auto">
      <ControlBar state={state} late={late} now={now} windowMs={windowMs} onWindow={setWindowMs} />
      <div className="mx-auto flex w-full max-w-[1480px] flex-col gap-4 px-4 py-5 md:px-6">
        {state.availability === "unauthorized" && (
          <Notice tone="var(--warn)" title="ignis wants the API key for its metrics">
            <p>/ui/metrics answered 401: the key is missing or was refused.</p>
            <button type="button" className="mt-2 bg-ink px-3 py-1.5 font-display text-[13px] font-semibold text-ground hover:bg-ember" onClick={forgetKey}>
              Enter the API key
            </button>
          </Notice>
        )}
        {state.availability === "unreachable" && (
          <Notice tone="var(--fault)" title="ignis is not answering">
            <p>The last scrape failed ({state.message}). The charts hold what was collected; the scraper keeps trying.</p>
          </Notice>
        )}
        {late && state.last && (
          <Notice tone="var(--warn)" title="Scrapes are late">
            <p>No answer for {formatSeconds((now - state.last.at) / 1000)}; the figures below may be out of date.</p>
          </Notice>
        )}
        {dash ? <Board dash={dash} state={state} /> : state.availability !== "unauthorized" && <p className="py-16 text-center text-sm text-ash">Waiting for the first scrape…</p>}
      </div>
    </main>
  );
}

function ControlBar({ state, late, now, windowMs, onWindow }: { state: MonitorState; late: boolean; now: number; windowMs: number; onWindow: (ms: number) => void }) {
  const last = state.last;
  const version = state.points.at(-1)?.snap.version;
  return (
    <div className="sticky top-0 z-20 border-b border-line bg-ground/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1480px] flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5 md:px-6">
        <LiveBadge state={state} late={late} />
        <p className="flex min-w-0 flex-wrap items-baseline gap-x-2 text-xs text-ash">
          {version && <span className="font-display text-[13px] font-semibold text-ink">ignis {version}</span>}
          {last && (
            <span key={last.at} className="scrape-flash tabular-nums">
              scraped {formatAgo(now - last.at)} · {Math.round(last.scrapeMs)} ms
            </span>
          )}
        </p>
        <div className="ml-auto flex flex-wrap items-center gap-x-4 gap-y-2">
          <Pills legend="Window" options={WINDOWS} value={windowMs} onChange={onWindow} />
          <Pills legend="Every" options={INTERVALS} value={state.intervalMs} onChange={setMonitorInterval} />
          <button
            type="button"
            onClick={() => setMonitorPaused(!state.paused)}
            className={`flex items-center gap-2 px-3 py-1.5 font-display text-[13px] font-semibold ${state.paused ? "bg-ember text-white hover:brightness-110" : "bg-surface text-ink hover:bg-line"}`}
          >
            {state.paused ? <IconPlay /> : <IconPause />}
            {state.paused ? "Resume" : "Pause"}
          </button>
        </div>
      </div>
    </div>
  );
}

function LiveBadge({ state, late }: { state: MonitorState; late: boolean }) {
  const [label, color, pulse] = state.paused
    ? ["Paused", "var(--ash)", false]
    : state.availability === "unreachable"
      ? ["Offline", "var(--fault)", false]
      : state.availability === "unauthorized"
        ? ["Locked", "var(--warn)", false]
        : late
          ? ["Late", "var(--warn)", false]
          : ["Live", "var(--good)", true];
  return (
    <span className="flex items-center gap-2 font-display text-[13px] font-bold tracking-[0.18em] uppercase" role="status">
      <span className={`size-2 rounded-full ${pulse ? "pulse-dot" : ""}`} style={{ background: color }} aria-hidden />
      <span style={{ color }}>{label}</span>
    </span>
  );
}

function Pills({ legend, options, value, onChange }: { legend: string; options: { ms: number; label: string }[]; value: number; onChange: (ms: number) => void }) {
  return (
    <div role="radiogroup" aria-label={legend} className="flex items-center gap-2">
      <span className="font-display text-xs text-ash">{legend}</span>
      <div className="flex bg-surface p-0.5">
        {options.map((o) => (
          <button
            key={o.ms}
            type="button"
            role="radio"
            aria-checked={o.ms === value}
            onClick={() => onChange(o.ms)}
            className={`px-2.5 py-1 font-display text-xs font-semibold ${o.ms === value ? "bg-ink text-ground" : "text-ash hover:text-ink"}`}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function Notice({ tone, title, children }: { tone: string; title: string; children: ReactNode }) {
  return (
    <section className="flex gap-3 border-l-2 bg-surface px-4 py-3 text-sm" style={{ borderColor: tone }}>
      <div>
        <h2 className="font-display font-semibold">{title}</h2>
        <div className="text-ash">{children}</div>
      </div>
    </section>
  );
}

type ChartFrame = { times: number[]; from: number; to: number; markers: number[]; live: boolean };

function Board({ dash, state }: { dash: Dashboard; state: MonitorState }) {
  const win = formatWindow(dash.windowMs);
  const chart: ChartFrame = { times: dash.times, from: dash.from, to: dash.now, markers: state.restarts, live: state.availability === "on" && !state.paused };
  const visible = <T,>(values: T[]) => values.slice(dash.visibleStart);
  const finished = (dash.completed.window ?? 0) + (dash.cancelled.window ?? 0);

  const load: Series[] = [
    { key: "running", label: "Running", color: "var(--series-1)", values: dash.runningSeries },
    { key: "waiting", label: "Waiting", color: "var(--series-2)", values: dash.waitingSeries },
  ];
  const flow: Series[] = [
    { key: "accepted", label: "Accepted", color: "var(--series-2)", values: dash.accepted.perMinSeries },
    { key: "completed", label: "Completed", color: "var(--series-3)", values: dash.completed.perMinSeries },
    { key: "cancelled", label: "Cancelled", color: "var(--series-4)", values: dash.cancelled.perMinSeries },
    { key: "rejected", label: "Rejected", color: "var(--series-1)", values: dash.rejected.perMinSeries },
  ];
  const [accepted, completed, cancelled, rejected] = flow;

  return (
    <>
      <Verdict dash={dash} />

      <Hero dash={dash} chart={chart} />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <CounterTile series={accepted} counter={dash.accepted} win={win} spark={visible(accepted.values)}>
          admitted by the scheduler
        </CounterTile>
        <CounterTile series={completed} counter={dash.completed} win={win} spark={visible(completed.values)}>
          {finished ? `${formatShare(dash.completed.window, finished)} of finished requests` : "none finished yet"}
        </CounterTile>
        <CounterTile series={cancelled} counter={dash.cancelled} win={win} spark={visible(cancelled.values)}>
          {finished ? `${formatShare(dash.cancelled.window, finished)} of finished requests` : "client went away before the end"}
        </CounterTile>
        <CounterTile series={rejected} counter={dash.rejected} win={win}>
          <ReasonBars byReason={dash.rejected.byReason} />
        </CounterTile>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Scheduler load" subtitle="Requests by scheduler state, at each scrape">
          <Legend series={load} swatch="area" value={(s) => latestOf(s, formatCount)} />
          <TimeChart label="Scheduler load" {...chart} stacked integer height={210} format={formatCount} series={load} />
        </Card>
        <Card title="Request flow" subtitle={`Requests per minute, ${formatWindow(RATE_SPAN_MS)} rolling`}>
          <Legend series={flow} value={(s) => latestOf(s, formatNumber)} />
          <TimeChart label="Request flow per minute" {...chart} height={210} format={formatNumber} series={flow} />
          {/* GitHub #330: a rewind cancels the engine request before it submits a continuation, so the cancels above count it; say how many were that. */}
          {dash.reasoning?.guardCancels ? (
            <p className="text-[11px] text-ash">
              {formatCount(dash.reasoning.guardCancels)} of these cancels {dash.reasoning.guardCancels === 1 ? "was a loop-guard rewind" : "were loop-guard rewinds"}
            </p>
          ) : null}
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <LatencyCard title="Time to first token" subtitle="Submission to the first token" latency={dash.ttft} chart={chart} win={win} none="No first tokens" />
        <LatencyCard title="Request duration" subtitle="Submission to completion" latency={dash.duration} chart={chart} win={win} none="No requests completed" />
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <PlanCard memory={dash.memory} />
        <OccupancyCard memory={dash.memory} win={win} />
      </div>

      <RetainedCard memory={dash.memory} win={win} />

      {/* GitHub #307: only once a verify round ran -- a load without speculation shows nothing of it. */}
      {dash.speculation && <SpeculationCard speculation={dash.speculation} win={win} />}

      {/* GitHub #886: from a text model's load on -- a server that does not say them shows nothing of them. */}
      {dash.speedOptions && <SpeedOptionsCard speed={dash.speedOptions} />}

      {/* GitHub #330: only once the loop guard watched a request or the thinking budget closed a reasoning. */}
      {dash.reasoning && <ReasoningCard reasoning={dash.reasoning} win={win} />}

      {/* #593: only once a request held to a grammar ended. */}
      {dash.structured && <StructuredCard structured={dash.structured} win={win} />}

      {/* #608: only once a tool call block was read, or a strict tool came outside the strict subset. */}
      {dash.toolCalls && <ToolCallsView tools={dash.toolCalls} win={win} />}

      {/* GitHub #324: only once the image model admitted a job -- a text-only server shows nothing of it. */}
      {dash.images && <ImagesCard images={dash.images} win={win} />}

      {/* Spec speech/02: only once the speech model was asked for a transcription -- a server that never transcribed shows nothing of it. */}
      {dash.speech && <SpeechCard speech={dash.speech} win={win} />}

      {/* GitHub #301, #302: only a Flash-Next load has an expert cache and an n-gram table. */}
      {(dash.experts || dash.ngram) && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[2fr_1fr]">
          {dash.experts && <ExpertsCard experts={dash.experts} chart={chart} win={win} />}
          {dash.ngram && <NgramCard ngram={dash.ngram} chart={chart} win={win} />}
        </div>
      )}

      <div className={`grid grid-cols-1 gap-4 ${dash.experts ? "lg:grid-cols-2" : "lg:grid-cols-3"}`}>
        {/* Sibling-prefix reuse is the 27B's; Flash-Next reuses through retained checkpoints (Retained state), so its series is always 0. */}
        {!dash.experts && (
        <Card title="Prefix reuse" subtitle="Prompt tokens skipped through a sibling's prefix">
          <Figures
            items={[
              ["Now", `${formatNumber(dash.prefix.perSec)} tok/s`],
              [`Last ${win}`, formatCount(dash.prefix.window)],
              ["Since start", formatCount(dash.prefix.total)],
            ]}
          />
          <TimeChart label="Prefix tokens reused per second" {...chart} area height={120} format={formatNumber} series={[{ key: "prefix", label: "Reused tok/s", color: "var(--series-3)", values: dash.prefix.perSecSeries }]} />
        </Card>
        )}
        <EvictionsCard evictions={dash.evictions} deviceSlots={dash.memory.slotHomes.deviceSlots} chart={chart} win={win} />
        <ScraperCard dash={dash} state={state} />
      </div>

      <SeriesTable state={state} />
    </>
  );
}

function Verdict({ dash }: { dash: Dashboard }) {
  const { level, summary, notes } = dash.health;
  const verdict = VERDICT[level];
  return (
    <section aria-label="Server health" className="cut relative flex flex-wrap items-center gap-x-6 gap-y-3 bg-surface py-4 pr-5 pl-6 [--cut-size:14px]">
      <span className="absolute inset-y-0 left-0 w-1" style={{ background: verdict.color }} aria-hidden />
      <div className="flex min-w-0 items-center gap-3.5">
        <span className="grid size-11 shrink-0 place-items-center" style={{ color: verdict.color, background: `color-mix(in oklab, ${verdict.color} 14%, transparent)` }}>
          <IconHealth level={level} />
        </span>
        <div className="min-w-0">
          <p className="font-display text-[11px] font-bold tracking-[0.18em] uppercase" style={{ color: verdict.color }}>
            {verdict.label}
          </p>
          <p className="font-display text-xl leading-tight font-semibold">{summary}</p>
        </div>
      </div>
      {notes.length > 0 && (
        <ul className="flex flex-wrap gap-2 lg:ml-auto">
          {notes.map((note) => (
            <li key={note} className="bg-ground px-2.5 py-1 text-xs text-ink">
              {note}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Hero({ dash, chart }: { dash: Dashboard; chart: ChartFrame }) {
  const win = formatWindow(dash.windowMs);
  return (
    <section aria-label="Throughput and load" className="monitor-kiln cut relative overflow-hidden text-[#eae8e4] [--cut-size:20px]">
      <div className="grid gap-6 p-5 md:p-6 lg:grid-cols-[minmax(0,1fr)_minmax(250px,320px)]">
        <div className="min-w-0">
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <h2 className="font-display text-xs font-bold tracking-[0.18em] text-[#939ba4] uppercase">Generated tokens</h2>
            <span className="text-xs text-[#939ba4]">
              {dash.tokens.live ? "counted as they are decoded" : "counted as requests complete"} · {formatWindow(dash.tokens.spanMs)} rolling
            </span>
          </div>
          <div className="mt-2 flex flex-wrap items-end gap-x-8 gap-y-3">
            <p className="hero-glow font-display text-[60px] leading-[0.9] font-semibold text-white">
              {formatNumber(dash.tokens.perSec)}
              <span className="ml-2 text-lg font-medium text-[#939ba4]">tok/s</span>
            </p>
            <dl className="flex flex-wrap gap-x-6 gap-y-1 pb-1">
              <KilnFigure label={`Last ${win}`} value={formatCount(dash.tokens.window)} />
              <KilnFigure label="Per request" value={formatCount(dash.tokens.perRequest)} />
              <KilnFigure label="Since start" value={formatCount(dash.tokens.total)} />
            </dl>
          </div>
          <div className="mt-4">
            <TimeChart
              label="Generated tokens per second"
              {...chart}
              area
              height={180}
              format={formatNumber}
              series={[{ key: "tokens", label: "Tokens/s", color: "var(--series-1)", values: dash.tokens.perSecSeries }]}
            />
          </div>
        </div>

        <div className="flex flex-col gap-5 border-t border-kiln-line pt-5 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-6">
          <h2 className="font-display text-xs font-bold tracking-[0.18em] text-[#939ba4] uppercase">Right now</h2>
          <div className="grid grid-cols-2 gap-4">
            <Gauge label="Running" hint="in a lane" value={dash.running} peak={dash.runningPeak} color="var(--series-1)" win={win} />
            <Gauge label="Waiting" hint="queued" value={dash.waiting} peak={dash.waitingPeak} color="var(--series-2)" win={win} />
          </div>
          <LoadStrip running={dash.running} waiting={dash.waiting} />
          <dl className="mt-auto grid grid-cols-2 gap-x-4 gap-y-3 border-t border-kiln-line pt-4">
            <KilnFigure label="TTFT p95" value={formatSeconds(dash.ttft.p95)} />
            <KilnFigure label="Duration p95" value={formatSeconds(dash.duration.p95)} />
            <KilnFigure label="Accepted / min" value={formatNumber(dash.accepted.perMin)} />
            <KilnFigure label="Rejected / min" value={formatNumber(dash.rejected.perMin)} />
          </dl>
        </div>
      </div>
      <div className="heat" data-busy={(dash.running ?? 0) > 0} aria-hidden />
    </section>
  );
}

function KilnFigure({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-[11px] text-[#939ba4]">{label}</dt>
      <dd className="font-display text-lg leading-tight font-semibold text-[#eae8e4]">{value}</dd>
    </div>
  );
}

function Gauge({ label, hint, value, peak, color, win }: { label: string; hint: string; value: number | null; peak: number | null; color: string; win: string }) {
  return (
    <div>
      <p className="flex items-center gap-2 text-xs text-[#b9bec4]">
        <span className="size-2.5 rounded-[2px]" style={{ background: color }} aria-hidden />
        {label}
        <span className="text-[#939ba4]">{hint}</span>
      </p>
      <p className="mt-1 font-display text-[52px] leading-none font-semibold text-white">{formatCount(value)}</p>
      <p className="mt-1 text-[11px] text-[#939ba4]">
        peak {formatCount(peak)} in {win}
      </p>
    </div>
  );
}

/** The live split of requests between lanes and the queue. */
function LoadStrip({ running, waiting }: { running: number | null; waiting: number | null }) {
  const inLanes = running ?? 0;
  const queued = waiting ?? 0;
  const total = inLanes + queued;
  return (
    <div aria-hidden>
      <div className="flex h-2.5 gap-[2px] bg-[#2e343c]">
        {total > 0 && (
          <>
            <span className="h-full transition-[flex-grow] duration-500 motion-reduce:transition-none" style={{ flexGrow: inLanes, background: "var(--series-1)" }} />
            {queued > 0 && <span className="h-full rounded-r-[3px] transition-[flex-grow] duration-500 motion-reduce:transition-none" style={{ flexGrow: queued, background: "var(--series-2)" }} />}
          </>
        )}
      </div>
      <p className="mt-1.5 text-[11px] text-[#939ba4]">{total === 0 ? "No requests in the engine" : `${formatShare(inLanes, total)} of requests in a lane`}</p>
    </div>
  );
}

function Card({ title, subtitle, aside, children }: { title: string; subtitle?: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section aria-label={title} className="cut flex min-w-0 flex-col gap-3 bg-surface p-4 [--cut-size:14px] md:p-5">
      <header className="flex flex-wrap items-start gap-x-4 gap-y-1">
        <div className="min-w-0">
          <h3 className="font-display text-[15px] font-semibold">{title}</h3>
          {subtitle && <p className="text-xs text-ash">{subtitle}</p>}
        </div>
        {aside && <div className="ml-auto">{aside}</div>}
      </header>
      {children}
    </section>
  );
}

/** One admission counter: its gain over the window, its rate, and its total, keyed by the colour its series draws in. */
function CounterTile({ series, counter, win, spark, children }: { series: Series; counter: Counter; win: string; spark?: (number | null)[]; children?: ReactNode }) {
  return (
    <section aria-label={series.label} className="cut flex min-w-0 flex-col gap-2 bg-surface p-4 [--cut-size:12px]">
      <header className="flex items-center gap-2">
        <span className="size-2.5 rounded-[2px]" style={{ background: series.color }} aria-hidden />
        <h3 className="font-display text-[13px] font-semibold text-ash">{series.label}</h3>
        <span className="ml-auto font-display text-xs text-ash">
          <span className="tabular-nums text-ink">{formatCount(counter.total)}</span> since start
        </span>
      </header>
      <p className="flex flex-wrap items-baseline gap-x-2">
        <span className="font-display text-[34px] leading-none font-semibold">{formatCount(counter.window)}</span>
        <span className="text-xs text-ash">in {win}</span>
        <span className="ml-auto font-display text-sm font-semibold">
          {formatNumber(counter.perMin)}
          <span className="font-medium text-ash">/min</span>
        </span>
      </p>
      {children && <div className="text-xs text-ash">{children}</div>}
      {spark && (
        <div className="mt-auto pt-1">
          <Sparkline values={spark} color={series.color} height={34} />
        </div>
      )}
    </section>
  );
}

function ReasonBars({ byReason }: { byReason: Dashboard["rejected"]["byReason"] }) {
  const max = Math.max(1, ...REJECT_REASONS.map((r) => byReason[r].window ?? 0));
  return (
    <ul className="mt-1 flex flex-col gap-1.5">
      {REJECT_REASONS.map((r) => {
        const count = byReason[r].window ?? 0;
        return (
          <li key={r} className="grid grid-cols-[96px_1fr_auto] items-center gap-2">
            <span>{REASON_LABEL[r]}</span>
            <span className="h-1.5 bg-line/70">
              {count > 0 && <span className="block h-full rounded-r-[3px] bg-[var(--series-1)]" style={{ width: `${(100 * count) / max}%` }} />}
            </span>
            <span className="min-w-6 text-right font-display text-[13px] font-semibold tabular-nums text-ink">{formatCount(count)}</span>
          </li>
        );
      })}
    </ul>
  );
}

/** What each residency tier is called on screen, and what leaving it costs (GitHub #224). */
const EVICTION_TIER_LABEL: Record<EvictionTierName, { name: string; note: string }> = {
  vram: { name: "VRAM", note: "work survives in host RAM" },
  ram: { name: "RAM", note: "work is lost, the request re-prefills" },
  disk: { name: "Disk", note: "arrivals into the tier, nothing below it" },
};

/** The disk row's note on a load without the KV-disk tier (spec vram-budget/03). */
const DISK_OFF_NOTE = "off on this load";

/** The VRAM row's Retained cell on a load with no device retained slots (GitHub #306). */
const RETAINED_IN_HOST_RAM = "This load has no device retained slots: its retained state lives in host RAM";

/**
 * What each tier gave up over the window (GitHub #224). One row per tier, one
 * column per kind of departure - a live sequence, retained state dropped, and
 * state demoted a tier down - because those three cost different things and a
 * single "evictions" figure could not say which one happened.
 *
 * The chart carries only the `live` column: it is the one that costs a request
 * its prefill, and the only one worth watching move.
 */
function EvictionsCard({ evictions, deviceSlots, chart, win }: { evictions: Evictions; deviceSlots: number | null; chart: ChartFrame; win: string }) {
  const series = [
    { key: "vram", label: "VRAM/min", color: "var(--series-4)", values: evictions.vram.live?.perMinSeries ?? [] },
    { key: "ram", label: "RAM/min", color: "var(--series-1)", values: evictions.ram.live?.perMinSeries ?? [] },
  ];
  return (
    <Card title="Evictions" subtitle={`Departures from each tier in the last ${win}`}>
      <table className="w-full text-xs">
        <thead className="text-ash">
          <tr>
            <th className="pb-1 text-left font-normal">Tier</th>
            <th className="pb-1 text-right font-normal">Live</th>
            <th className="pb-1 text-right font-normal" title="Cached state that left the tier - under pressure, or superseded by a newer turn">
              Retained
            </th>
            <th className="pb-1 text-right font-normal">Demoted</th>
          </tr>
        </thead>
        <tbody>
          {EVICTION_TIERS.map((tier) => {
            const row = evictions[tier];
            const label = EVICTION_TIER_LABEL[tier];
            // A load with no device retained slots (Flash-Next: --reuse-retained-device 0) keeps its retained state in host RAM, so the VRAM row's Retained cell is host RAM's; the Live cell is still the sequences that left VRAM.
            const retainedTitle = tier === "vram" && deviceSlots === 0 ? RETAINED_IN_HOST_RAM : undefined;
            return (
              <tr key={tier} className={row.implemented ? undefined : "text-ash/50"}>
                <th scope="row" className="py-1 text-left font-display text-[13px] font-semibold">
                  {label.name}
                  <span className="ml-1.5 font-sans text-[10px] font-normal text-ash">{row.implemented ? label.note : tier === "disk" ? DISK_OFF_NOTE : label.note}</span>
                </th>
                <EvictionCell counter={row.live} emphasis={tier === "ram"} />
                <EvictionCell counter={row.retained} title={retainedTitle} />
                <EvictionCell counter={row.demoted} />
              </tr>
            );
          })}
        </tbody>
      </table>
      <TimeChart label="Live evictions per minute, by tier" {...chart} area height={120} format={formatNumber} series={series} />
    </Card>
  );
}

/**
 * One tier/column cell: the window's gain, with the lifetime total under it.
 * An em dash where the tier has no such departure to report at all - never a
 * zero, which would read as "it did not happen" rather than "it cannot".
 */
function EvictionCell({ counter, emphasis, title }: { counter: Counter | null; emphasis?: boolean; title?: string }) {
  if (!counter) return <td className="py-1 text-right text-ash/50">&mdash;</td>;
  const hot = emphasis && (counter.window ?? 0) > 0;
  return (
    <td className="py-1 text-right tabular-nums" title={title}>
      <span className={`font-display text-[15px] font-semibold ${hot ? "text-[var(--series-1)]" : ""}`}>{formatCount(counter.window)}</span>
      <span className="ml-1 text-[10px] text-ash">/ {formatCount(counter.total)}</span>
    </td>
  );
}

function Figures({ items }: { items: [string, string][] }) {
  return (
    <dl className="grid grid-cols-3 gap-3">
      {items.map(([label, value]) => (
        <div key={label}>
          <dt className="text-[11px] text-ash">{label}</dt>
          <dd className="font-display text-lg leading-tight font-semibold">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function LatencyCard({ title, subtitle, latency, chart, win, none }: { title: string; subtitle: string; latency: Latency; chart: ChartFrame; win: string; none: string }) {
  const figures: [string, number | null][] = [
    ["p50", latency.p50],
    ["p95", latency.p95],
    ["p99", latency.p99],
    ["Mean", latency.mean],
  ];
  const trend: Series[] = [
    { key: "p50", label: "p50", color: "var(--series-2)", values: latency.trendP50 },
    { key: "p95", label: "p95", color: "var(--series-1)", values: latency.trendP95 },
  ];
  return (
    <Card
      title={title}
      subtitle={`${subtitle} · last ${win}`}
      aside={
        <span className="font-display text-xs text-ash">
          <span className="font-semibold tabular-nums text-ink">{formatCount(latency.count)}</span> requests
        </span>
      }
    >
      <dl className="grid grid-cols-4 gap-3 border-b border-line pb-3">
        {figures.map(([k, v]) => (
          <div key={k}>
            <dt className="font-display text-[11px] font-bold tracking-[0.14em] text-ash uppercase">{k}</dt>
            <dd className={`font-display leading-tight font-semibold ${k === "p95" ? "text-[26px]" : "text-[22px]"}`}>{formatSeconds(v)}</dd>
          </div>
        ))}
      </dl>
      {latency.window ? (
        <Distribution
          label={`${title} distribution`}
          bounds={latency.window.bounds}
          counts={bucketCounts(latency.window)}
          color="var(--series-2)"
          marks={[
            { label: "p50", value: latency.p50 },
            { label: "p95", value: latency.p95 },
          ]}
          formatBound={formatBound}
          empty={`${none} in the last ${win}`}
        />
      ) : (
        <p className="grid h-[150px] place-items-center text-xs text-ash">Needs two scrapes in the window.</p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <h4 className="font-display text-xs font-semibold text-ash">Trend · sliding {formatWindow(TREND_SPAN_MS)}</h4>
        <Legend series={trend} />
      </div>
      <TimeChart label={`${title} p50 and p95 trend`} {...chart} height={130} format={formatSeconds} series={trend} />
      <p className="text-[11px] text-ash">
        Since start: p95 {formatSeconds(latency.lifetimeP95)} over {formatCount(latency.lifetimeCount)} requests. Quantiles are interpolated inside ADR 0017's fixed buckets.
      </p>
    </Card>
  );
}

function ScraperCard({ dash, state }: { dash: Dashboard; state: MonitorState }) {
  const spanMs = state.points.length > 1 ? state.points.at(-1)!.at - state.points[0].at : 0;
  const scrapeMs = state.last?.scrapeMs ?? null;
  return (
    <Card title="Scraper" subtitle="This browser, polling /ui/metrics">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-sm">
        <Row label="Build" value={dash.version ?? "—"} />
        <Row label="Interval" value={state.paused ? "paused" : `${state.intervalMs / 1000} s`} />
        <Row label="Last scrape" value={scrapeMs === null ? "—" : `${Math.round(scrapeMs)} ms`} />
        <Row label="History" value={`${formatWindow(spanMs)} · ${state.points.length} scrapes`} />
        <Row label="Restarts seen" value={String(state.restarts.length)} />
        <Row label="Unreadable lines" value={String(state.last?.errors.length ?? 0)} />
      </dl>
      <div>
        <p className="mb-1 text-[11px] text-ash">Scrape round trip</p>
        <Sparkline values={dash.scrapeMsSeries.slice(dash.visibleStart)} color="var(--series-4)" height={40} />
      </div>
    </Card>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-[11px] text-ash">{label}</dt>
      <dd className="truncate font-display font-semibold">{value}</dd>
    </div>
  );
}

/** The plan's lines in words, in the order the load reserves them. */
const LINE_LABEL: Record<VramLine, string> = {
  weights: "Weights",
  cuda_context: "CUDA context",
  workspace: "Workspace",
  trellis_workspace: "Trellis workspace",
  trellis_dense: "Dense prefill buffer",
  tma_descriptors: "TMA descriptor slots",
  media_embedding: "Media embedding",
  sampling: "Sampling",
  decode_graph: "Decode graph",
  verify_round: "Verify round",
  drafter_round: "Drafter round",
  mixed_graphs: "Mixed round graphs",
  draft_length_graphs: "Draft length graphs",
  prefill_graphs: "Prompt chunk graphs",
  lane_state: "Lane state",
  retained_slots: "Retained slots",
  hq_residual_window: "hq residual window",
  residual: "Residual",
  residency: "Residency",
  expert_cache: "Expert cache",
  condition_budget: "Condition budget",
};

const FAMILY_LABEL: Record<RetainedFamily, string> = {
  reusedTokens: "Tokens reused",
  hits: "Hits",
  misses: "Misses",
  spills: "Spills",
  discards: "Discards",
  restores: "Restores",
};

const TIER_LABEL: Record<RetainedTier, string> = { device: "Device", kv_ram: "KV-RAM", disk: "Disk" };
const KIND_LABEL: Record<RetainedKind, string> = { checkpoint: "Checkpoint", prefix: "Prefix" };

const SKIP_LABEL: Record<SlotSkipReason, string> = {
  publish_skipped_no_slot: "A prefix found no slot to publish into",
  capture_skipped_no_slot: "A checkpoint found no slot to capture into",
  capture_skipped_no_page: "A checkpoint found no tail page to capture",
};

/**
 * A plan line's colour: the four series hues, each cycle mixed a step further
 * into the ground, so twelve lines stay apart without inventing a palette.
 */
const planColor = (i: number) => `color-mix(in oklab, var(--series-${(i % 4) + 1}) ${100 - 20 * Math.floor(i / 4)}%, var(--ground))`;

type PlanSegment = { key: string; label: string; bytes: number; color: string; note?: string };

/**
 * The plan's segments in budget order: the twelve lines, the pool the rest
 * bought, and the budget neither took. The bytes come from `deriveMemory`;
 * what this adds is only how each one is drawn and what it is called.
 */
function planSegments(memory: Memory): PlanSegment[] {
  const segments: PlanSegment[] = memory.lines
    .filter((l) => (l.bytes ?? 0) > 0)
    .map((l, i) => ({ key: l.line, label: LINE_LABEL[l.line], bytes: l.bytes as number, color: planColor(i) }));
  if ((memory.kvPool.bytes ?? 0) > 0) {
    segments.push({
      key: "kv_pool",
      label: "KV pool",
      bytes: memory.kvPool.bytes as number,
      color: "var(--ember)",
      note: `${formatCount(memory.kvPool.pages)} pages of ${formatBytes(memory.kvPool.pageBytes)}`,
    });
  }
  if (memory.spareBytes !== null && memory.spareBytes > 0) {
    segments.push({
      key: "spare",
      label: "Unspent budget",
      bytes: memory.spareBytes,
      color: "var(--line)",
      note:
        memory.conditionBudgetBytes > 0
          ? "what the condition budget's whole tokens did not buy"
          : "what the pages did not buy, the pool's own tables included",
    });
  }
  return segments;
}

/** What the load reserved: the plan's lines laid out inside the budget they were planned in. */
function PlanCard({ memory }: { memory: Memory }) {
  const segments = planSegments(memory);
  const budget = memory.budgetBytes;
  return (
    <Card title="VRAM plan" subtitle="What this load reserved, laid out inside its budget">
      {!memory.planned || segments.length === 0 ? (
        <p className="grid h-[150px] place-items-center px-4 text-center text-xs text-ash">
          This scrape carries no plan: either the load holds no model and reserved nothing, or the server predates the memory series. The panel cannot tell the
          two apart, so it says neither.
        </p>
      ) : (
        <>
          <div className="flex flex-wrap items-baseline gap-x-3">
            <span className="font-display text-[34px] leading-none font-semibold">{formatBytes(memory.linesBytes)}</span>
            <span className="text-xs text-ash">
              reserved of a {formatBytes(budget)} budget ·{" "}
              {memory.oversubscribed
                ? `${formatBytes(Math.abs(memory.spareBytes ?? 0))} over it`
                : memory.conditionBudgetBytes > 0
                  ? // The image model (GitHub #324): no KV pool; its condition budget takes what the weights and the arena leave.
                    "the condition budget took what the weights and the arena left"
                  : memory.expertCacheBytes > 0
                  ? // Flash-Next sizes its pool by context and lanes; the expert cache takes whatever that leaves.
                    `${formatBytes(memory.kvRoomBytes)} for the KV pool${
                      memory.kvPool.tokens === null ? "" : ` (${formatCount(memory.kvPool.tokens)} tokens)`
                    }, sized by context and lanes; the expert cache took the rest`
                  : `${formatBytes(memory.kvRoomBytes)} left for the KV pool${
                      memory.kvPool.tokens === null ? "" : ` (${formatCount(memory.kvPool.tokens)} tokens)`
                    }`}
            </span>
          </div>
          <div className="flex h-3 gap-px bg-line/40" aria-hidden>
            {segments.map((s) => (
              <span key={s.key} className="h-full" style={{ flexGrow: s.bytes, background: s.color }} title={`${s.label} · ${formatBytes(s.bytes)}`} />
            ))}
          </div>
          <ul className="grid grid-cols-1 gap-x-5 gap-y-1 sm:grid-cols-2">
            {segments.map((s) => (
              <li key={s.key} className="grid grid-cols-[10px_1fr_auto_44px] items-baseline gap-2 text-xs">
                <span className="size-2.5 translate-y-px rounded-[2px]" style={{ background: s.color }} aria-hidden />
                <span className="truncate text-ash" title={s.note}>
                  {s.label}
                </span>
                <span className="font-display font-semibold tabular-nums">{formatBytes(s.bytes)}</span>
                <span className="text-right tabular-nums text-ash">{formatShare(s.bytes, budget)}</span>
              </li>
            ))}
          </ul>
          {memory.conditionBudgetBytes > 0 ? (
            <p className="text-[11px] text-ash">
              The image model has no KV pool. Its condition budget is the room its jobs' condition prefixes — the prompt and the condition images, encoded
              once a job — are allocated from as each job encodes, and freed as it ends; In use now reads what they hold. Its weights and its one arena are
              the plan's other lines, and the budget is laid out from what was free (less the headroom, or the explicit figure) with its CUDA context already held, so no context line is charged. The line includes the encode's transient chunked-pass BF16 K/V, so In use reads below 100% at a full budget.
              {memory.oversubscribed && " This load reserved more than its budget (--vram-allow-oversubscription), so the bar is the plan, not the budget."}
            </p>
          ) : (
            <p className="text-[11px] text-ash">
              The pool is {formatCount(memory.kvPool.pages)} pages of {formatBytes(memory.kvPool.pageBytes)}, {TOKENS_PER_KV_PAGE} tokens to a page: the tokens
              beside the room above are those pages multiplied, the whole pool rather than what is free at this moment. What the budget left beyond those pages
              is the rounding a whole page forces, plus the pool's own block tables — neither is exported apart, so it is shown as one unspent remainder rather
              than split into a figure nothing measured.
              {memory.oversubscribed && " This load reserved more than its budget (--vram-allow-oversubscription), so the bar is the plan, not the budget."}
            </p>
          )}
        </>
      )}
    </Card>
  );
}

/** One live figure drawn against the constant that bounds it — never a bare number, never a bare percentage. */
function MeterRow({
  label,
  meter,
  format,
  color,
  unit,
  aside,
  children,
}: {
  label: string;
  meter: Meter;
  format: (v: number | null) => string;
  color: string;
  unit?: string;
  aside?: string;
  children?: ReactNode;
}) {
  const share = meter.share === null ? null : Math.min(1, Math.max(0, meter.share));
  return (
    <div className="flex flex-col gap-1.5">
      <p className="flex flex-wrap items-baseline gap-x-2">
        <span className="font-display text-[13px] font-semibold">{label}</span>
        <span className="ml-auto font-display text-sm tabular-nums">
          <span className="font-semibold">{format(meter.used)}</span>
          <span className="text-ash">
            {" / "}
            {format(meter.capacity)}
            {unit ? ` ${unit}` : ""}
          </span>
        </span>
      </p>
      <span className="block h-2.5 bg-line/70" aria-hidden>
        {share !== null && <span className="block h-full transition-[width] duration-500 motion-reduce:transition-none" style={{ width: `${100 * share}%`, background: color }} />}
      </span>
      <p className="text-[11px] text-ash">
        {/* A bound of zero is a load that hands none out; a bound of none is a
            scrape that does not carry one. The two read differently. */}
        {meter.share !== null
          ? `${formatShare(meter.used, meter.capacity)} in use`
          : meter.capacity === 0
            ? "this load has none of it to give"
            : `this scrape carries no ${meter.capacity === null ? "bound to read it against" : "figure to read against the bound"}`}
        {aside && ` · ${aside}`}
      </p>
      {children}
    </div>
  );
}

/**
 * Where the retained slots live (GitHub #281): the host ones and their pinned
 * block, then the device ones when there are any. Nothing from a scrape
 * without the host gauges.
 */
function slotHomes(home: Memory["slotHomes"]): string | undefined {
  if (home.hostSlots === null) return undefined;
  const host = home.hostSlots > 0 ? `${formatCount(home.hostSlots)} on the host (${formatBytes(home.hostBytes)} pinned)` : null;
  const device = home.deviceSlots !== null && home.deviceSlots > 0 ? `${formatCount(home.deviceSlots)} in VRAM` : null;
  return [host, device].filter((part) => part !== null).join(", ") || undefined;
}

/** What is occupied right now, each figure against its own bound. */
function OccupancyCard({ memory, win }: { memory: Memory; win: string }) {
  const pageBytes = memory.kvPool.pageBytes;
  const bytesOf = (pages: number | null) => (pages === null || pageBytes === null ? null : pages * pageBytes);
  const skips = memory.skips;
  return (
    <Card title="In use now" subtitle="Each live figure against the constant that bounds it">
      <div className="flex flex-col gap-4">
        {memory.conditionInUse && (
          <MeterRow
            label="Condition prefixes"
            meter={memory.conditionInUse}
            format={formatBytes}
            color="var(--series-3)"
            aside="what the image jobs' encoded prompts and condition images hold, against the condition budget"
          >
            <Sparkline values={memory.conditionInUse.series} color="var(--series-3)" height={30} />
          </MeterRow>
        )}
        <MeterRow
          label="KV pool pages"
          meter={memory.pagesInUse}
          format={formatCount}
          unit="pages"
          color="var(--series-1)"
          aside={pageBytes === null ? undefined : `${formatBytes(bytesOf(memory.pagesInUse.used))} of ${formatBytes(bytesOf(memory.pagesInUse.capacity))}`}
        >
          <Sparkline values={memory.pagesInUse.series} color="var(--series-1)" height={30} />
        </MeterRow>
        <MeterRow label="KV-RAM arena" meter={memory.arenaInUse} format={formatBytes} color="var(--series-2)" aside="pinned host memory, whole at start">
          <Sparkline values={memory.arenaInUse.series} color="var(--series-2)" height={30} />
        </MeterRow>
        {memory.diskInUse && (
          <MeterRow label="KV-disk" meter={memory.diskInUse} format={formatBytes} color="var(--series-3)" aside="bytes the committed files hold, against the tier's budget">
            <Sparkline values={memory.diskInUse.series} color="var(--series-3)" height={30} />
          </MeterRow>
        )}
        <MeterRow
          label="Retained slots"
          meter={memory.slotsInUse}
          format={formatCount}
          unit="slots"
          color="var(--series-4)"
          aside={memory.slotsInUse.capacity === 0 ? "this load hands out none" : slotHomes(memory.slotHomes)}
        >
          <Sparkline values={memory.slotsInUse.series} color="var(--series-4)" height={30} />
          <div className="border-l-2 border-line pl-3">
            <p className="text-[11px] text-ash">
              {skips.total === null ? (
                "This scrape carries no skip counter, so whether reuse was dropped for want of a slot is not known."
              ) : skips.total > 0 ? (
                <>
                  <span className="font-display font-semibold text-ink">{formatCount(skips.total)}</span> publishes and captures found no room since start
                  {skips.window ? `, ${formatCount(skips.window)} in the last ${win}` : ""} — reuse was not left behind.
                </>
              ) : (
                "Every publish and capture found room; no reuse was dropped for want of a slot."
              )}
            </p>
            <ul className="mt-1 flex flex-col gap-0.5">
              {SLOT_SKIP_REASONS.map((reason) => (
                <li key={reason} className="grid grid-cols-[1fr_auto] gap-2 text-[11px] text-ash">
                  <span className="truncate">{SKIP_LABEL[reason]}</span>
                  <span className="font-display font-semibold tabular-nums text-ink">{formatCount(skips.byReason[reason].total)}</span>
                </li>
              ))}
            </ul>
          </div>
        </MeterRow>
      </div>
    </Card>
  );
}

/**
 * The six retained-state families, each split by the tier it lived in and the
 * kind of state it was — a checkpoint and a prefix cost differently to bring
 * back, so they are never summed into one figure here.
 */
function RetainedCard({ memory, win }: { memory: Memory; win: string }) {
  // The disk columns exist only on a load with the KV-disk tier (spec vram-budget/03).
  const columns = RETAINED_TIERS.filter((tier) => tier !== "disk" || memory.diskInUse !== null).flatMap((tier) =>
    RETAINED_KINDS.map((kind) => ({ tier, kind, key: `${tier}/${kind}` })),
  );
  return (
    <Card title="Retained state" subtitle={`What reuse held, moved and gave up · gains over the last ${win}`}>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-[13px]">
          <thead>
            <tr className="border-b border-line text-left text-ash">
              <th className="py-1.5 pr-4 font-display font-medium">Family</th>
              {columns.map((c) => (
                <th key={c.key} className="py-1.5 pr-4 text-right font-display font-medium whitespace-nowrap">
                  {TIER_LABEL[c.tier]} <span className="text-ink">{KIND_LABEL[c.kind]}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {RETAINED_FAMILY_KEYS.map((family) => (
              <tr key={family} className="border-b border-line/50">
                <td className="py-1.5 pr-4 font-display font-semibold">{FAMILY_LABEL[family]}</td>
                {columns.map((c) => {
                  const cell = memory.retained[family][c.tier][c.kind];
                  // A zero where the meters above would show a dash: `render()`
                  // writes all twenty-four of these (thirty-six with KV-disk)
                  // on every scrape, so an
                  // absent one means a server older than #216, not an idle
                  // tier — and reading it as zero is the truthful thing.
                  // Since #222 the prefix walk raises its own misses, so the
                  // prefix column of that row is a count like the others.
                  return (
                    <td key={c.key} className="py-1.5 pr-4 text-right tabular-nums">
                      <span className="font-display font-semibold">{formatCount(cell.total ?? 0)}</span>
                      {cell.window ? <span className="ml-1.5 text-[11px] text-ash">+{formatCount(cell.window)}</span> : null}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-ash">
        Tokens reused counts prompt tokens skipped and the two lookup rows count lookups; spills, discards and restores count images. A load that never spilled
        shows KV-RAM at zero, and a load with prompt reuse off shows every column at zero. A column shows a zero whether the load reported one or reported
        nothing at all: the server emits all twenty-four series (thirty-six on a load with the disk tier) on every scrape, so an absent one means an older server, not an idle tier.
      </p>
    </Card>
  );
}

/** A share of one, as the page writes every share. */
const asShare = (share: number | null) => formatShare(share, 1);

/** A tally's total, with its window gain beside it when it moved. */
function TallyCell({ tally }: { tally: { total: number | null; window: number | null } }) {
  return (
    <>
      <span className="font-display font-semibold">{formatCount(tally.total ?? 0)}</span>
      {tally.window ? <span className="ml-1.5 text-[11px] text-ash">+{formatCount(tally.window)}</span> : null}
    </>
  );
}

/**
 * Flash-Next's expert residency (GitHub #301, spec flash-next/03 story 7):
 * the decode hit rate, the misses each token cost and the PCIe traffic —
 * what tells a slow turn caused by misses from one caused by compute — the
 * time the expert kernels waited on those copies (GitHub #306), then each K
 * class's slots against their capacity: the LRU's, without a pinned hot set's
 * slots (ADR 0055), which the series does not count.
 */
function ExpertsCard({ experts, chart, win }: { experts: Experts; chart: ChartFrame; win: string }) {
  const { issued, used } = experts.prefetch;
  return (
    <Card title="Expert residency" subtitle={`The VRAM expert cache and what it copied in · last ${win}`}>
      <Figures
        items={[
          ["Decode hit rate", asShare(experts.decodeHitShare)],
          ["Misses per token", formatNumber(experts.missesPerToken)],
          ["Host to device", `${formatBytes(experts.bytesPerSec)}/s`],
        ]}
      />
      <Figures
        items={[
          ["Prefill hit rate", asShare(experts.prefillHitShare)],
          ["Prefetches used", `${formatCount(used.window)} of ${formatCount(issued.window)}`],
          [`Copied in, last ${win}`, formatBytes(experts.bytesMoved.window)],
        ]}
      />
      <Figures
        items={[
          ["Stall per token", formatMs(experts.stallPerToken === null ? null : experts.stallPerToken * 1000)],
          ["Waiting on copies", asShare(experts.stallShare)],
          [`Stalled, last ${win}`, formatSeconds(experts.stall.window)],
        ]}
      />
      <Figures
        items={[
          ["Lent now", formatBytes(experts.lentBytes)],
          [`Lends · hand-backs, last ${win}`, `${formatCount(experts.lends.window)} · ${formatCount(experts.handBacks.window)}`],
          [`Extents moved, last ${win}`, formatCount(experts.transfers.window)],
        ]}
      />
      <TimeChart
        label="Expert bytes copied in per second"
        {...chart}
        area
        height={120}
        format={(v) => `${formatBytes(v)}/s`}
        series={[{ key: "experts", label: "Bytes/s", color: "var(--series-2)", values: experts.bytesPerSecSeries }]}
      />
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-[13px]">
          <thead>
            <tr className="border-b border-line text-left text-ash">
              <th className="py-1.5 pr-4 font-display font-medium">K class</th>
              <th className="py-1.5 pr-4 text-right font-display font-medium">LRU slots in use</th>
              <th className="py-1.5 pr-4 text-right font-display font-medium">Hits</th>
              <th className="py-1.5 pr-4 text-right font-display font-medium">Misses</th>
            </tr>
          </thead>
          <tbody>
            {experts.classes.map(({ cls, slots, hits, misses }) => (
              <tr key={cls} className="border-b border-line/50">
                <td className="py-1.5 pr-4 font-display font-semibold">{cls}</td>
                <td className="py-1.5 pr-4 text-right tabular-nums">
                  <span className="font-display font-semibold">{formatCount(slots.used)}</span>
                  <span className="text-ash"> / {formatCount(slots.capacity)}</span>
                </td>
                <td className="py-1.5 pr-4 text-right tabular-nums">
                  <TallyCell tally={hits} />
                </td>
                <td className="py-1.5 pr-4 text-right tabular-nums">
                  <TallyCell tally={misses} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-ash">
        Hits and misses count selected projections over both phases since start, the window's gain beside them. A slot in use stays in use: an eviction
        hands it to the next projection, so a full pool is the steady state, and the hit rate says whether it holds the right ones. The slots counted are
        the LRU's. A pinned hot set's slots are not among them: they never turn over, and the load's log names them (ADR 0055).
        {experts.lentBytes !== null && " The capacity moves with rebalancing and lending, and includes the slots lent now."}
        {experts.handBackRelocatedBytes.window !== null && ` The hand-backs copied ${formatBytes(experts.handBackRelocatedBytes.window)} on the card in the last ${win}.`}
      </p>
    </Card>
  );
}

/** The drafter a load runs, as the card names it (GitHub #815). */
const DRAFTER_LABEL: Record<Drafter, string> = { dflash2: "DFlash2", mtp: "MTP head" };

/** Speculative decoding (GitHub #307): how many drafts the verify rounds kept, overall and by draft position, and by which drafter (#815). */
function SpeculationCard({ speculation, win }: { speculation: Speculation; win: string }) {
  const positions = speculation.byPosition
    .map((share, j) => [`Draft ${j + 1}`, asShare(share)] as [string, string])
    .filter((_, j) => speculation.byPosition[j] !== null);
  return (
    <Card title="Speculation" subtitle={`Drafts the verify rounds committed · last ${win}`}>
      <Figures
        items={[
          ...(speculation.drafter === null ? [] : [["Drafter", DRAFTER_LABEL[speculation.drafter]] as [string, string]]),
          ["Acceptance", asShare(speculation.acceptance)],
          ["Tokens per round", speculation.tokensPerRound === null ? "-" : speculation.tokensPerRound.toFixed(2)],
          ["Rounds", formatCount(speculation.rounds.window)],
          ["Drafts committed", formatCount(speculation.accepted.window)],
          ...(speculation.extendedShare === null ? [] : [["Extended rounds", asShare(speculation.extendedShare)] as [string, string]]),
          ...(speculation.mixedShare === null ? [] : [["Mixed rounds", asShare(speculation.mixedShare)] as [string, string]]),
        ]}
      />
      {positions.length > 0 && <Figures items={positions} />}
    </Card>
  );
}

/** Where a speed option's value came from, as the card says it (GitHub #886); a source not listed is shown as the server names it. */
const SPEED_SOURCE_LABEL: Record<string, string> = {
  speed_options: "by the switch",
  default: "by default",
  card: "by the card",
  profile: "by the profile",
  file: "by the config file",
  env: "by an env var",
  flag: "by a flag",
  patch: "by a live change",
};

/** The speed options on the loaded model (GitHub #886): the switch, and each option the model takes, on or off and set by what. */
function SpeedOptionsCard({ speed }: { speed: SpeedOptions }) {
  const on = speed.options.filter((option) => option.on).length;
  return (
    <Card title="Speed options" subtitle="Options that make the model faster and move the bits of its answers · from its load">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-sm">
        <Row label="Switch" value={speed.switch ? "On" : "Off"} />
        <Row label="Options" value={speed.options.length === 0 ? "None for this model" : `${on} of ${speed.options.length} on`} />
        {speed.options.map((option) => (
          <Row
            key={option.option}
            label={option.option}
            value={`${option.on ? "On" : "Off"}, ${option.value}, ${SPEED_SOURCE_LABEL[option.source] ?? option.source}`}
          />
        ))}
      </dl>
      {!speed.switch && on < speed.options.length && <p className="text-[11px] text-ash">--speed-options on turns them on</p>}
    </Card>
  );
}

/** A loop score as its bucket bound: 0.15, 1, +Inf. */
const formatRatioBound = (le: number) => (le === Infinity ? "+Inf" : String(le));

const LOOP_OUTCOME_LABEL: Record<LoopOutcome, string> = {
  rewound: "Rewound",
  closed: "Closed",
  detected: "Only logged",
  too_little_kept: "Held, too little kept",
  no_room: "No room",
  no_tokenizer: "No tokenizer",
  submit_refused: "Continuation refused",
};

/**
 * The reasoning cut short (GitHub #330): what the loop guard did about the
 * loops it saw, the tokens it took back and how close each watched turn came
 * to the threshold, beside the thinking budget's own forced closes.
 */
function ReasoningCard({ reasoning, win }: { reasoning: Reasoning; win: string }) {
  // Rewound and closed always, once the guard is on; the loops it could not act on only when there were some.
  const outcomes = LOOP_OUTCOMES.filter((outcome) => outcome === "rewound" || outcome === "closed" || reasoning.outcomes[outcome].window);
  return (
    <Card title="Reasoning" subtitle={`Loops the guard saw and closes the budget forced · last ${win}`}>
      <Figures
        items={[
          ...(reasoning.guard
            ? [
                ["Turns looped", `${formatCount(reasoning.looped.window)} of ${formatCount(reasoning.watched.window)}`] as [string, string],
                ["Share looped", asShare(reasoning.loopedShare)] as [string, string],
                ["Tokens taken back", formatCount(reasoning.rewoundTokens.window)] as [string, string],
                ["Of tokens decoded", asShare(reasoning.rewoundShare)] as [string, string],
              ]
            : []),
          ["Budget closes", formatCount(reasoning.forcedCloses.window)],
        ]}
      />
      {reasoning.guard && (
        <>
          <dl className="grid grid-cols-3 gap-3 border-t border-line pt-3">
            {outcomes.map((outcome) => (
              <div key={outcome}>
                <dt className="text-[11px] text-ash">{LOOP_OUTCOME_LABEL[outcome]}</dt>
                <dd className="font-display text-lg leading-tight font-semibold">{formatCount(reasoning.outcomes[outcome].window)}</dd>
              </div>
            ))}
          </dl>
          <div>
            <h4 className="font-display text-[11px] font-bold tracking-[0.14em] text-ash uppercase">Lowest loop score per turn</h4>
            {reasoning.minRatio ? (
              <Distribution
                label="Lowest loop score per turn"
                bounds={reasoning.minRatio.bounds}
                counts={bucketCounts(reasoning.minRatio)}
                color="var(--series-2)"
                formatBound={formatRatioBound}
                empty={`No turn scored in the last ${win}`}
              />
            ) : null}
          </div>
          <p className="text-[11px] text-ash">
            Each turn's lowest loop score. The guard reads a window under its ratio (0.265 by default) as a loop and acts once one persists, so a turn
            that never looped sits well above it. A turn too short to fill one window is watched but never scored. The budget's closes are the thinking
            budget's own, not the guard's.
          </p>
        </>
      )}
    </Card>
  );
}

/** Structured output (#593): the requests held to a grammar, held tool calls among them (#611), the sampled tokens it rejected, and how long a repair took. */
function StructuredCard({ structured, win }: { structured: StructuredOutputCard; win: string }) {
  return (
    <Card title="Structured output" subtitle={`Answers and tool calls held to a grammar · last ${win}`}>
      <Figures
        items={[
          ["Requests", formatCount(structured.requests.window)],
          ["Misses", formatCount(structured.misses.window)],
          ["Repairs", formatCount(structured.repairs.window)],
          ["Misses per request", structured.missesPerRequest === null ? "-" : structured.missesPerRequest.toFixed(2)],
          ["Median repair", formatShortSeconds(structured.repairP50)],
          ["p95 repair", formatShortSeconds(structured.repairP95)],
        ]}
      />
      <p className="text-[11px] text-ash">
        A miss is a sampled token the grammar rejected; a repair samples that position again from the same scores, restricted to what the grammar
        allows. A request that sampled no miss costs nothing extra.
      </p>
    </Card>
  );
}

/** How the Tool calls card names each kind of violation (#608). */
const VIOLATION_WORDS: Record<ToolCallViolation, string> = {
  missing: "missing a required parameter",
  type: "of the wrong type",
  enum: "outside an enum",
  unknown_parameter: "with an undeclared parameter",
  constraint: "breaking a pattern, format, bound or length",
  undeclared_tool: "to an undeclared tool",
};

/** Tool calls (#608): the call blocks the model wrote, checked against their tools' parameters, and what failed. */
function ToolCallsView({ tools, win }: { tools: ToolCallsCard; win: string }) {
  const kinds = TOOL_CALL_VIOLATIONS.filter((kind) => tools.violations[kind].window).map(
    (kind) => `${formatCount(tools.violations[kind].window)} ${VIOLATION_WORDS[kind]}`,
  );
  return (
    <Card title="Tool calls" subtitle={`Checked against their tools' parameters · last ${win}`}>
      <Figures
        items={[
          ["Calls", formatCount(tools.calls.window)],
          ["Valid", formatCount(tools.byOutcome.valid.window)],
          ["Invalid", formatCount(tools.byOutcome.invalid.window)],
          ["Dropped", formatCount(tools.byOutcome.dropped.window)],
          ["Failed", formatShare(tools.failedShare, 1)],
          ["Strict, outside the subset", formatCount(tools.strictOutsideSubset.window)],
          ["Values split at a tag", formatCount(tools.valuesSplit.window)],
          ["Calls with a key held would close", formatCount(tools.undeclaredParameters.window)],
        ]}
      />
      {kinds.length > 0 && <p className="text-[11px] text-ash">Invalid calls: {kinds.join("; ")}.</p>}
      <p className="text-[11px] text-ash">
        Every call the model writes is checked as it closes and delivered as written. A dropped call is a block that did not parse, which the
        client never sees. A strict tool outside OpenAI's strict subset is refused with a 400, and counted here. A value split at a tag is a string the parser
        ended at a tag inside it, dropping text after the tag that a held tool's rule would have kept. A call with a key held would close holds a parameter an
        open object does not declare: JSON Schema admits it, and the switch at held would close the object to it.
      </p>
    </Card>
  );
}

/** The image jobs (GitHub #324): what ended and how, how long the completed ones took, the queue, and where the time went. */
function ImagesCard({ images, win }: { images: Images; win: string }) {
  const phases = images.phases.filter((p) => p.share !== null);
  const notCompleted = IMAGE_OUTCOMES.filter((outcome) => outcome !== "completed" && images.jobs.byOutcome[outcome].window).map(
    (outcome) => `${formatCount(images.jobs.byOutcome[outcome].window)} ${outcome}`,
  );
  return (
    <Card title="Image jobs" subtitle={`Jobs the image model ran · last ${win}`}>
      <Figures
        items={[
          ["Jobs ended", formatCount(images.jobs.window)],
          ["Images made", formatCount(images.images.window)],
          ["Median duration", images.duration.p50 === null ? "-" : formatSeconds(images.duration.p50)],
          ["Running", formatCount(images.running)],
          ["Waiting", formatCount(images.waiting)],
          ["Since start", formatCount(images.jobs.total)],
        ]}
      />
      {notCompleted.length > 0 && <p className="mt-2 text-[11px] text-ash">Not completed: {notCompleted.join(" · ")}</p>}
      {phases.length > 0 && <Figures items={phases.map((p) => [`Time ${p.phase}`, asShare(p.share)] as [string, string])} />}
    </Card>
  );
}

/** The speech model (spec speech/02): transcriptions that ended and how, the audio they covered, how long they waited, and the queue. */
function SpeechCard({ speech, win }: { speech: Speech; win: string }) {
  const notCompleted = SPEECH_OUTCOMES.filter((outcome) => outcome !== "completed" && speech.transcriptions.byOutcome[outcome].window).map(
    (outcome) => `${formatCount(speech.transcriptions.byOutcome[outcome].window)} ${outcome}`,
  );
  return (
    <Card title="Transcriptions" subtitle={`Audio the speech model transcribed on the CPU · last ${win}`}>
      <Figures
        items={[
          ["Transcriptions", formatCount(speech.transcriptions.window)],
          ["Audio, seconds", formatCount(speech.audioSeconds.window)],
          ["Median wait", speech.wait.p50 === null ? "-" : formatSeconds(speech.wait.p50)],
          ["Sessions open", formatCount(speech.sessionsOpen)],
          ["Queued", formatCount(speech.queueLength)],
          ["Since start", formatCount(speech.transcriptions.total)],
        ]}
      />
      {notCompleted.length > 0 && <p className="mt-2 text-[11px] text-ash">Not completed: {notCompleted.join(" · ")}</p>}
    </Card>
  );
}

/** Flash-Next's n-gram rows (GitHub #302): where the rows came from, and what reading the rest from the file cost. */
function NgramCard({ ngram, chart, win }: { ngram: Ngram; chart: ChartFrame; win: string }) {
  return (
    <Card title="N-gram rows" subtitle={`Embedding rows staged, from RAM or the artifact file · last ${win}`}>
      <Figures
        items={[
          ["From RAM", asShare(ngram.hotShare)],
          ["Rows", formatCount(ngram.rows.window)],
          ["File reads", formatCount(ngram.reads.window)],
        ]}
      />
      <Figures
        items={[
          ["Read now", `${formatBytes(ngram.readBytesPerSec)}/s`],
          [`Read, last ${win}`, formatBytes(ngram.readBytes.window)],
          ["Read since start", formatBytes(ngram.readBytes.total)],
        ]}
      />
      <TimeChart
        label="N-gram bytes read from the file per second"
        {...chart}
        area
        height={120}
        format={(v) => `${formatBytes(v)}/s`}
        series={[{ key: "ngram", label: "Bytes/s", color: "var(--series-3)", values: ngram.readBytesPerSecSeries }]}
      />
    </Card>
  );
}

/** Every sample of the latest scrape — the table view of the whole page — plus unreadable lines and the raw text. */
function SeriesTable({ state }: { state: MonitorState }) {
  const families = state.last?.families ?? [];
  const samples = families.flatMap((f) => f.samples.map((sample) => ({ sample, type: f.type })));
  // The snapshot's unknown samples are the very objects this scrape parsed.
  const unknown = new Set(state.points.at(-1)?.snap.unknown ?? []);
  const errors = state.last?.errors ?? [];
  return (
    <details className="cut group bg-surface [--cut-size:14px]">
      <summary className="flex cursor-pointer list-none flex-wrap items-baseline gap-x-3 gap-y-1 px-5 py-3.5 [&::-webkit-details-marker]:hidden">
        <span className="font-display text-[15px] font-semibold">All series</span>
        <span className="text-xs text-ash">
          {samples.length} samples in {families.length} metrics
          {unknown.size > 0 && ` · ${unknown.size} outside the contract`}
          {errors.length > 0 && ` · ${errors.length} unreadable lines`}
        </span>
        <IconChevron className="ml-auto self-center text-ash transition-transform group-open:rotate-180 motion-reduce:transition-none" />
      </summary>
      <div className="flex flex-col gap-4 px-5 pb-5">
        <div className="max-h-[420px] overflow-auto">
          <table className="w-full border-collapse font-display text-[13px]">
            <thead className="sticky top-0 bg-surface text-left text-ash">
              <tr className="border-b border-line">
                <th className="py-1.5 pr-4 font-medium">Series</th>
                <th className="py-1.5 pr-4 font-medium">Labels</th>
                <th className="py-1.5 pr-4 font-medium">Type</th>
                <th className="py-1.5 text-right font-medium">Value</th>
              </tr>
            </thead>
            <tbody>
              {samples.map(({ sample, type }, i) => (
                <tr key={i} className="border-b border-line/50">
                  <td className="py-1 pr-4">
                    {sample.name}
                    {unknown.has(sample) && <span className="ml-2 bg-ground px-1.5 py-0.5 text-[11px] text-ash">not in ADR 0017</span>}
                  </td>
                  <td className="py-1 pr-4 text-ash">
                    {Object.entries(sample.labels)
                      .map(([k, v]) => `${k}="${v}"`)
                      .join(", ")}
                  </td>
                  <td className="py-1 pr-4 text-ash">{type}</td>
                  <td className="py-1 text-right tabular-nums">{Number.isInteger(sample.value) ? formatCount(sample.value) : String(sample.value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {errors.length > 0 && (
          <ul className="flex flex-col gap-1 text-xs">
            {errors.map((e) => (
              <li key={e.line} className="text-fault">
                line {e.line}: {e.reason} — <code>{e.text}</code>
              </li>
            ))}
          </ul>
        )}
        <details>
          <summary className="cursor-pointer font-display text-xs font-semibold text-ash hover:text-ink">Raw exposition</summary>
          <pre className="md-code cut mt-2 max-h-[360px] overflow-auto p-4 font-mono text-xs leading-relaxed">{state.last?.raw}</pre>
        </details>
      </div>
    </details>
  );
}
