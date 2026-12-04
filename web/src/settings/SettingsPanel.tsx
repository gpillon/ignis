import { useEffect, useState } from "react";
import type { ReasoningEffort } from "../api/request.ts";
import { chooseTransport, useTransport } from "../api/transport.ts";
import { ignisPrompt, setAllTools, type ToolsState, toolsInUse } from "../tools/index.ts";
import { useMemoryNotes } from "../tools/local/memory.ts";
import { setTavilyKey, useTavilyKey } from "../tools/web/tavilyKey.ts";
import {
  askForPersistence,
  askViaNotifications,
  type Keeping,
  type NotificationsLike,
  type NotificationsStep,
  notificationsStep,
  type Persistence,
  readKeeping,
  type StorageManagerLike,
  startSettled,
  type ViaNotifications,
} from "../store/persist.ts";
import { actionInk, actionShape, caption, field } from "../ui/classes.ts";
import { chooseSilence, SILENCE_CHOICES, useSilence } from "../speech/silence.ts";
import { Segmented } from "../ui/Segmented.tsx";
import { Slider } from "../ui/Slider.tsx";
import { Switch } from "../ui/Switch.tsx";
import { EFFORT_LABELS, type PlaygroundSettings, UNNAMED_EFFORTS } from "./defaults.ts";
import { SystemPromptField } from "./SystemPromptField.tsx";
import { ThinkingBudgetField } from "./ThinkingBudgetField.tsx";

type Tab = "general" | "tools";

/** The right-hand panel, in two tabs: request settings and display, and the tools. A drawer below `lg`, shown when `open`. */
export function SettingsPanel(props: {
  open: boolean;
  /** The thinking efforts the model has, where it names them. */
  efforts?: ReasoningEffort[];
  settings: PlaygroundSettings;
  set: <K extends keyof PlaygroundSettings>(key: K, value: PlaygroundSettings[K]) => void;
  tools: ToolsState;
  onToolsChange: (tools: ToolsState) => void;
  markdown: boolean;
  onMarkdownChange: (on: boolean) => void;
  parallel: boolean;
  onParallelChange: (on: boolean) => void;
  onOpenMemory: () => void;
}) {
  const [tab, setTab] = useState<Tab>("general");
  const { tools } = props;
  const toolsOn = toolsInUse(tools);
  return (
    <aside
      aria-label="Settings"
      className={`fixed inset-y-0 right-0 z-40 flex w-72 flex-col overflow-y-auto border-l border-line bg-ground px-5 pb-5 transition-transform motion-reduce:transition-none lg:static lg:z-auto lg:w-68 lg:translate-x-0 ${props.open ? "translate-x-0" : "max-lg:invisible max-lg:translate-x-full"}`}
    >
      <div role="tablist" aria-label="Settings sections" className="sticky top-0 z-10 -mx-5 mb-5 flex gap-5 border-b border-line bg-ground px-5 pt-4">
        {(["general", "tools"] as const).map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            id={`settings-tab-${t}`}
            aria-selected={tab === t}
            aria-controls="settings-tab-panel"
            onClick={() => setTab(t)}
            className={`-mb-px flex items-center gap-1.5 border-b-2 pb-2 font-display text-[13px] font-semibold ${tab === t ? "border-ember text-ink" : "border-transparent text-ash hover:text-ink"}`}
          >
            {t === "general" ? "General" : "Tools"}
            {t === "tools" && (
              <span className="font-display text-xs font-medium tabular-nums text-ash" aria-label={`${toolsOn} on`}>
                {toolsOn}
              </span>
            )}
          </button>
        ))}
      </div>
      <div id="settings-tab-panel" role="tabpanel" aria-labelledby={`settings-tab-${tab}`} className="flex flex-1 flex-col gap-6">
        {tab === "general" ? <GeneralSettings {...props} /> : <ToolsSetting tools={tools} onChange={props.onToolsChange} onOpenMemory={props.onOpenMemory} />}
      </div>
    </aside>
  );
}

function GeneralSettings(props: {
  efforts?: ReasoningEffort[];
  settings: PlaygroundSettings;
  set: <K extends keyof PlaygroundSettings>(key: K, value: PlaygroundSettings[K]) => void;
  tools: ToolsState;
  markdown: boolean;
  onMarkdownChange: (on: boolean) => void;
  parallel: boolean;
  onParallelChange: (on: boolean) => void;
}) {
  const { settings, set, efforts = UNNAMED_EFFORTS } = props;
  // ignis refuses greedy sampling with a top_p it would ignore.
  const greedyConflict = settings.temperature === 0 && settings.topP !== 1;
  return (
    <>
      <SystemPromptField
        value={settings.systemPrompt}
        onChange={(v) => set("systemPrompt", v)}
        ignis={ignisPrompt(props.tools)}
      />

      <div className="flex flex-col gap-4">
        <Segmented
          legend="Thinking"
          name="effort"
          columns={3}
          value={settings.reasoningEffort ?? "default"}
          options={[{ value: "default", label: "Default" }, ...efforts.map((effort) => ({ value: effort, label: EFFORT_LABELS[effort] }))]}
          onChange={(v) => set("reasoningEffort", v === "default" ? null : v)}
        />
        <ThinkingBudgetField
          budget={settings.thinkingBudget}
          effort={settings.reasoningEffort}
          maxTokens={settings.maxTokens}
          onChange={(v) => set("thinkingBudget", v)}
        />
      </div>

      <div className="flex flex-col gap-4">
        <Slider label="Temperature" name="temperature" min={0} max={2} step={0.05} value={settings.temperature} onChange={(v) => set("temperature", v)} />
        <Slider label="top_p" name="top-p" min={0} max={1} step={0.05} value={settings.topP} onChange={(v) => set("topP", v)} />
        {greedyConflict && (
          <p className="border-l-2 border-fault pl-2 text-xs leading-snug text-fault">
            Temperature 0 needs top_p at 1, or ignis answers 400.
          </p>
        )}
      </div>

      <label className="flex flex-col gap-2">
        <span className={caption}>Max tokens</span>
        <input
          className={`${field} font-display tabular-nums`}
          type="number"
          name="max-tokens"
          min={1}
          placeholder="Engine cap"
          value={settings.maxTokens ?? ""}
          onChange={(e) => set("maxTokens", e.target.value === "" ? null : Number(e.target.value))}
        />
      </label>

      <Segmented
        legend="Lane tag"
        name="lane"
        value={settings.laneTag}
        options={[
          { value: "interactive", label: "Interactive" },
          { value: "agent", label: "Agent" },
        ]}
        onChange={(v) => set("laneTag", v)}
      />

      <ParallelSetting on={props.parallel} onChange={props.onParallelChange} />

      <SilenceSetting />

      <TransportSetting />

      <KeepSessionsSetting />

      <MarkdownSetting on={props.markdown} onChange={props.onMarkdownChange} />
    </>
  );
}

/** The Tools tab: the switch for all of them, the rounds they get, and each tool's own row. */
export function ToolsSetting({
  tools,
  onChange,
  onOpenMemory,
}: {
  tools: ToolsState;
  onChange: (tools: ToolsState) => void;
  onOpenMemory: () => void;
}) {
  return (
    <fieldset className="flex flex-col gap-2">
      <legend className="sr-only">Tools</legend>
      <div className="mb-2 flex items-center justify-between gap-3">
        <span id="tools-all-label" className={caption}>
          All tools
        </span>
        <Switch on={tools.enabled} onChange={(on) => onChange(setAllTools(tools, on))} labelledBy="tools-all-label" />
      </div>
      {tools.enabled && (
        <div className="flex flex-col gap-4">
          <ToolRoundsField rounds={tools.maxRounds} onChange={(maxRounds) => onChange({ ...tools, maxRounds })} />
          <ToolRow
            id="agents"
            label="Agents"
            on={tools.agents}
            onChange={(agents) => onChange({ ...tools, agents })}
            description="The model can hand sub-tasks to agents that run in parallel on agent lanes. Agents get the other tools that are on, except asking you."
          />
          <ToolRow
            id="web"
            label="Web"
            on={tools.web}
            onChange={(web) => onChange({ ...tools, web })}
            description="The model can search the web and read pages, from this browser."
          />
          {tools.web && <TavilyKeyField />}
          <ToolRow
            id="ask-user"
            label="Ask me"
            on={tools.askUser}
            onChange={(askUser) => onChange({ ...tools, askUser })}
            description="The model can stop to ask you a question, with answers to pick or your own."
          />
          <ToolRow
            id="date-time"
            label="Date and time"
            on={tools.dateTime}
            onChange={(dateTime) => onChange({ ...tools, dateTime })}
            description="The day, date and time this session began, in this browser's time zone, go into the ignis system prompt."
          />
          {tools.dateTime && (
            <div className="-mt-2 flex flex-col gap-1.5 border-l-2 border-line pl-3">
              <div className="flex items-start justify-between gap-3">
                <div className="flex flex-col gap-0.5">
                  <span id="tool-date-live-label" className="font-display text-xs font-semibold text-ink">
                    Update every prompt
                  </span>
                  <span className="text-xs leading-snug text-ash">
                    Each turn carries the moment it was sent, as a developer message after the conversation, instead of the session's
                    moment in the system prompt.
                  </span>
                </div>
                <Switch
                  on={tools.dateTimeLive}
                  onChange={(dateTimeLive) => onChange({ ...tools, dateTimeLive })}
                  labelledBy="tool-date-live-label"
                />
              </div>
            </div>
          )}
          <ToolRow
            id="run-js"
            label="Run JavaScript"
            on={tools.runJs}
            onChange={(runJs) => onChange({ ...tools, runJs })}
            description="The model can run JavaScript in a sandboxed worker with no network, for exact results."
          />
          {tools.runJs && (
            <div className="-mt-2 flex flex-col gap-1.5 border-l-2 border-line pl-3">
              <div className="flex items-start justify-between gap-3">
                <div className="flex flex-col gap-0.5">
                  <span id="tool-js-check-label" className="font-display text-xs font-semibold text-ink">
                    Safety check
                  </span>
                  <span className="text-xs leading-snug text-ash">The model reviews each piece of code on an agent lane before it runs.</span>
                </div>
                <Switch on={tools.jsSafetyCheck} onChange={(jsSafetyCheck) => onChange({ ...tools, jsSafetyCheck })} labelledBy="tool-js-check-label" />
              </div>
              {!tools.jsSafetyCheck && (
                <span className="border-l-2 border-fault pl-2 text-xs leading-snug text-fault">
                  Off: the code the model writes runs without review.
                </span>
              )}
            </div>
          )}
          <ToolRow
            id="plan"
            label="Plan"
            on={tools.plan}
            onChange={(plan) => onChange({ ...tools, plan })}
            description="The model keeps a checklist of its steps in the reply as it works."
          />
          <ToolRow
            id="memory"
            label="Memory"
            on={tools.memory}
            onChange={(memory) => onChange({ ...tools, memory })}
            description="The model saves short notes in this browser and sees them in every session."
          />
          {tools.memory && <MemorySummary onOpen={onOpenMemory} />}
          <ToolRow
            id="workspace"
            label="Workspace"
            on={tools.workspace}
            onChange={(workspace) => onChange({ ...tools, workspace })}
            description="The model lists, reads, writes, edits and deletes the files of the chat's workspace, and the prompt box attaches text, PDF and audio files, and pictures, to it. Off, the files stay yours."
          />
          <ToolRow
            id="images"
            label="Pictures"
            on={tools.images}
            onChange={(images) => onChange({ ...tools, images })}
            description="The model can make and edit pictures with the image model. Each reply that does unloads the text model for about half a minute: there, and back."
          />
        </div>
      )}
    </fieldset>
  );
}

function ToolRow(props: { id: string; label: string; description: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <div className="flex flex-col gap-0.5">
        <span id={`tool-${props.id}-label`} className="font-display text-sm font-semibold text-ink">
          {props.label}
        </span>
        <span className="text-xs leading-snug text-ash">{props.description}</span>
      </div>
      <Switch on={props.on} onChange={props.onChange} labelledBy={`tool-${props.id}-label`} />
    </div>
  );
}

/**
 * The rounds a turn gets: the conversation's own tool loop and each agent's.
 * It sits under the switch for all tools and goes with them — with every tool
 * off nothing calls anything, and a budget for those calls says nothing. The
 * box holds what is typed, half-typed numbers too; only a whole round of one
 * or more is kept, and leaving the box shows the value that was.
 */
function ToolRoundsField({ rounds, onChange }: { rounds: number; onChange: (rounds: number) => void }) {
  const [draft, setDraft] = useState(String(rounds));
  const type = (text: string) => {
    setDraft(text);
    const value = Math.floor(Number(text));
    if (text.trim() !== "" && Number.isFinite(value) && value >= 1) onChange(value);
  };
  return (
    <label className="flex flex-col gap-1.5">
      <span className={caption}>Tool rounds</span>
      <input
        className={`${field} font-display tabular-nums`}
        type="number"
        name="tool-rounds"
        min={1}
        step={1}
        value={draft}
        onChange={(e) => type(e.target.value)}
        onBlur={() => setDraft(String(rounds))}
      />
      <span className="text-xs leading-snug text-ash">
        How many replies in a row may call tools, in a turn and inside each agent. Past it the calls come back unrun.
      </span>
    </label>
  );
}

/** How many notes are saved, and the way into the memory sheet. */
function MemorySummary({ onOpen }: { onOpen: () => void }) {
  const notes = useMemoryNotes();
  return (
    <div className="-mt-2 flex items-center justify-between gap-3">
      <span className="text-xs text-ash">
        {notes.length === 0 ? "No notes yet" : `${notes.length} ${notes.length === 1 ? "note" : "notes"} saved`}
      </span>
      <button
        type="button"
        onClick={onOpen}
        className="cut shrink-0 bg-kiln px-3 py-1.5 font-display text-xs font-semibold text-[#eae8e4] [--cut-size:6px] hover:bg-kiln-line"
      >
        Open memory
      </button>
    </div>
  );
}

/** The Tavily key, saved in this browser as it is typed. */
function TavilyKeyField() {
  const key = useTavilyKey();
  return (
    <label className="flex flex-col gap-1.5">
      <span className="font-display text-xs font-medium text-ash">Tavily API key</span>
      <input
        className={`${field} font-display text-xs`}
        type="password"
        name="tavily-key"
        autoComplete="off"
        spellCheck={false}
        placeholder="tvly-…"
        value={key ?? ""}
        onChange={(e) => setTavilyKey(e.target.value)}
      />
      {key ? (
        <span className="text-xs leading-snug text-ash">Kept in this browser, sent only to Tavily.</span>
      ) : (
        <span className="border-l-2 border-ember pl-2 text-xs leading-snug text-ash">
          No key: searches go to search.tiago.zip, then to DuckDuckGo Lite through r.jina.ai if that fails. Keyless, but
          less reliable.
        </span>
      )}
    </label>
  );
}

/** The parallel switch: other sessions may run their own turn while one streams. */
function ParallelSetting({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <div className="flex flex-col gap-0.5">
        <span id="parallel-label" className="font-display text-sm font-semibold text-ink">
          Parallel sessions
        </span>
        <span className="text-xs leading-snug text-ash">
          Send in one session while another still streams. A session still answers one reply at a time. The WebSocket
          carries every stream at once; over HTTP the browser carries five, agents included, and the rest wait for a
          connection.
        </span>
      </div>
      <Switch on={on} onChange={onChange} labelledBy="parallel-label" />
    </div>
  );
}

/** What the section shows: the state, what the last click came of, and the notifications step as the browser has it. */
export type KeepView = {
  keeping: Keeping | null;
  asked: Persistence | null;
  via: ViaNotifications | null;
  step: NotificationsStep;
  busy: boolean;
};

const INSTALL = "Installing the page as an app (the browser's install option) is the other way.";
const FAILED = "The browser's answer failed. Try again.";

/** The sentence under the status line: what the last click came of, or why the notifications step is not offered. */
function keepNote({ asked, via, step }: KeepView): string | null {
  if (via) {
    if (via.persistence === "granted" || via.persistence === "persistent") return "Granted once notifications were allowed.";
    if (via.persistence === "failed" || via.permission === "failed") return FAILED;
    if (via.permission === "default") return "The notifications question was closed without an answer: ask again.";
    if (via.permission === "granted") return `Still refused, with notifications allowed. ${INSTALL}`;
    if (via.permission === "unsupported") return `Still refused. This browser has no Notification API. ${INSTALL}`;
    return `Still refused, and notifications are blocked for this site. ${INSTALL}`;
  }
  if (asked === "failed") return FAILED;
  if (asked !== "refused") return null;
  if (step === "denied") return `Refused. Notifications are blocked for this site, so that step is not offered. ${INSTALL}`;
  if (step === "granted") return `Refused, though notifications are allowed. ${INSTALL}`;
  if (step === "unsupported") return `Refused. This browser has no Notification API. ${INSTALL}`;
  return null;
}

/**
 * The sessions section of General, drawn from `view`; the buttons are the user's click, which both asks need. After
 * a refusal the notifications step takes the first button's place while the permission is undecided; otherwise the
 * first button stays, to ask again.
 */
export function KeepSessions({ view, onAsk, onNotify }: { view: KeepView; onAsk: () => void; onNotify: () => void }) {
  const { keeping, asked, via, step, busy } = view;
  const note = keepNote(view);
  const refused = via ? via.persistence === "refused" : asked === "refused";
  const offerNotify = keeping === "best-effort" && refused && step === "available";
  const offerAsk = keeping === "best-effort" && !offerNotify;
  const buttonClass = `${actionShape} ${actionInk} self-start px-3 py-1.5 [--cut-size:6px]`;
  return (
    <div className="flex flex-col gap-2">
      <span className="font-display text-sm font-semibold text-ink">Keeping the sessions</span>
      {keeping === null ? (
        <span className="text-xs leading-snug text-ash">Reading the browser's storage state.</span>
      ) : keeping === "kept" ? (
        <span className="text-xs leading-snug text-ash">
          Kept: the browser will not delete the sessions in this browser on its own.
        </span>
      ) : keeping === "unsupported" ? (
        <span className="border-l-2 border-ember pl-2 text-xs leading-snug text-ash">
          This browser has no Storage API, so it cannot be asked to keep the sessions. The page opens and saves as
          before.
        </span>
      ) : (
        <span className="border-l-2 border-ember pl-2 text-xs leading-snug text-ash">
          Best-effort: the browser may delete the sessions in this browser when the disk runs short.
        </span>
      )}
      {note && <span className="text-xs leading-snug text-ash">{note}</span>}
      {offerAsk && (
        <button type="button" disabled={busy} onClick={onAsk} className={buttonClass}>
          Ask the browser to keep them
        </button>
      )}
      {offerNotify && (
        <>
          <span className="text-xs leading-snug text-ash">
            A Chromium-based browser keeps the storage only of sites it counts as important, and allowing
            notifications is one sign of that. The Playground sends none.
          </span>
          <button type="button" disabled={busy} onClick={onNotify} className={buttonClass}>
            Allow notifications, then ask again
          </button>
        </>
      )}
    </div>
  );
}

/**
 * The sessions section: reads the state once the page's ask at start has its answer (the panel stays mounted, so
 * that is at load and on a switch back to General), asks on the clicks and reads it again after each.
 */
function KeepSessionsSetting() {
  // Read outside a browser too: the panel's tests render it in Node, where neither exists.
  const storage = typeof navigator === "undefined" ? undefined : (navigator.storage as StorageManagerLike | undefined);
  const notifications = typeof Notification === "undefined" ? undefined : (Notification as NotificationsLike);
  const [keeping, setKeeping] = useState<Keeping | null>(null);
  const [asked, setAsked] = useState<Persistence | null>(null);
  const [via, setVia] = useState<ViaNotifications | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let live = true;
    void startSettled()
      .then(() => readKeeping(storage))
      .then((k) => live && setKeeping(k));
    return () => {
      live = false;
    };
  }, [storage]);
  const settle = async (run: () => Promise<void>) => {
    setBusy(true);
    await run();
    setKeeping(await readKeeping(storage));
    setBusy(false);
  };
  const ask = async () => {
    setVia(null);
    setAsked(await askForPersistence(storage));
  };
  return (
    <KeepSessions
      view={{ keeping, asked, via, step: notificationsStep(notifications), busy }}
      onAsk={() => void settle(ask)}
      onNotify={() => void settle(async () => setVia(await askViaNotifications(storage, notifications)))}
    />
  );
}

/** How long a silence ends a dictation by itself (Q80): this browser's, kept like the transport. */
export function SilenceSetting() {
  const silence = useSilence();
  return (
    <div className="flex flex-col gap-2">
      <Segmented
        legend="Dictation stops after"
        name="dictation-silence"
        value={String(silence)}
        options={SILENCE_CHOICES.map((c) => ({ value: String(c.value), label: c.label }))}
        onChange={(v) => chooseSilence(v === "null" ? null : Number(v))}
      />
      <span className="text-xs leading-snug text-ash">
        {silence === null
          ? "A dictation ends when you press Done. A held Ctrl+Shift+Space ends when you let go."
          : "A silence this long ends a dictation as Done does. A held Ctrl+Shift+Space never stops by itself."}
      </span>
    </div>
  );
}

/** The wire the conversation goes over (GitHub #283): the Responses WebSocket, or HTTP chat completions. */
export function TransportSetting() {
  const transport = useTransport();
  return (
    <div className="flex flex-col gap-2">
      <Segmented
        legend="Transport"
        name="transport"
        // The wire in use: after a fallback that is HTTP, and WebSocket is there to pick again.
        value={transport.fellBack ? "http" : transport.choice}
        options={[
          { value: "websocket", label: "WebSocket" },
          { value: "http", label: "HTTP" },
        ]}
        onChange={chooseTransport}
      />
      {transport.choice === "websocket" && transport.fellBack ? (
        <span className="border-l-2 border-ember pl-2 text-xs leading-snug text-ash">
          ignis did not open the WebSocket, so this page talks to it over HTTP. Pick WebSocket to try it again.
        </span>
      ) : (
        <span className="text-xs leading-snug text-ash">
          {transport.choice === "websocket"
            ? "One connection for every session and agent; a turn sends only what is new."
            : "Chat completions, one connection per stream. The Decide tab uses HTTP either way."}
        </span>
      )}
    </div>
  );
}

/** The Markdown switch: replies formatted, or their raw text. */
function MarkdownSetting({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <div className="mt-auto border-t border-line pt-5">
      <div className="flex items-start justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <span id="markdown-label" className="font-display text-sm font-semibold text-ink">
            Markdown in replies
          </span>
          <span className="text-xs leading-snug text-ash">Headings, lists, tables and code, formatted.</span>
        </div>
        <Switch on={on} onChange={onChange} labelledBy="markdown-label" />
      </div>
    </div>
  );
}
