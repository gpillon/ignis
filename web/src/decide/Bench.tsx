import type { SpeechStatus } from "../api/model.ts";
import type { ReasoningEffort } from "../api/request.ts";
import { useDictation } from "../speech/useDictation.ts";
import { caption, fieldLook } from "../ui/classes.ts";
import { IconPlus } from "../ui/icons.tsx";
import { EvidenceEditor } from "./EvidenceEditor.tsx";
import { jsonString } from "./json.ts";
import {
  chooseRequest,
  DEFAULT_UNDETERMINED,
  type Draft,
  evidenceContext,
  type Fault,
  offeredEfforts,
  type Primitive,
  PRIMITIVES,
  type Question,
  questionContext,
  REASONING_BLURB,
  reasonsAnywhere,
  type Spare,
  UNDETERMINED,
  UNDETERMINED_BLURB,
  type Undetermined,
} from "./model.ts";
import { QuestionCard } from "./QuestionCard.tsx";

// The bench (GitHub #247): the right-hand column where a decision is written,
// in the shape the chat's settings panel has — a drawer below `lg`, a static
// column above it, its own scroll, and the action pinned at the foot the way
// the composer is pinned under the transcript.
//
// Wider than the chat's panel, because a question is a paragraph and a list of
// options rather than a row of switches.
//
// The prose fields — each question, and a text evidence — take dictation, a
// mic each (spec speech/04, Q17); the JSON ones take none: speech is for
// prose.

export type Mode = "build" | "json";

export function Bench({
  draft,
  spare,
  mode,
  json,
  jsonError,
  faults,
  ready,
  speech,
  busy,
  loading,
  dictating = false,
  open,
  efforts,
  onEdit,
  onSpare,
  onFiles,
  fileError,
  onMode,
  onJson,
  onAdd,
  onSend,
  onStop,
}: {
  draft: Draft;
  spare: Spare;
  mode: Mode;
  json: string;
  jsonError: string | null;
  faults: Fault[];
  ready: boolean;
  speech?: SpeechStatus;
  busy: boolean;
  loading: boolean;
  /** A field is being dictated into: Decide waits until the words have landed (Q4). */
  dictating?: boolean;
  open: boolean;
  /** The loaded model's reasoning efforts, where it names them, for a reasoned decision's (GitHub #1002). */
  efforts?: ReasoningEffort[];
  onEdit: (draft: Draft) => void;
  onSpare: (spare: Spare) => void;
  onFiles: (files: File[]) => void;
  fileError: string | null;
  onMode: (mode: Mode) => void;
  onJson: (text: string) => void;
  onAdd: (kind: Primitive) => void;
  onSend: () => void;
  onStop: () => void;
}) {
  const jsonFault = faults.find((f) => f.code === "invalid_state_json");
  // `no_questions` is what the footer already says, and saying it to somebody
  // who has not written anything yet is scolding, not helping.
  const loose = faults.filter((f) => f.uid === undefined && f.code !== "invalid_state_json" && f.code !== "no_questions");
  const blocked = faults.length > 0 || jsonError !== null;
  const evidenceDictation = useDictation({
    onChange: (text) => onEdit({ ...draft, evidence: { mode: "text", text } }),
    context: () => evidenceContext(draft.questions, draft.evidence),
    speech,
  });

  return (
    <aside
      aria-label="Questions"
      className={`fixed inset-y-0 right-0 z-40 flex w-[22rem] flex-col border-l border-line bg-ground transition-transform motion-reduce:transition-none sm:w-[28rem] lg:static lg:z-auto lg:translate-x-0 xl:w-[33rem] ${open ? "translate-x-0" : "max-lg:invisible max-lg:translate-x-full"}`}
    >
      <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto overflow-x-hidden px-4 py-4">
        <EvidenceEditor
          evidence={draft.evidence}
          spare={spare}
          onChange={(evidence) => onEdit({ ...draft, evidence })}
          onSpare={onSpare}
          onFiles={onFiles}
          fileError={fileError}
          invalid={jsonFault?.message}
          dictation={evidenceDictation}
        />

        <RequestRow draft={draft} efforts={efforts} onEdit={onEdit} />

        <section>
          <div className="flex items-center justify-between gap-3">
            <h2 className="font-display text-[15px] font-semibold text-ink">
              Questions
              {draft.questions.length > 0 && <span className="ml-2 font-normal tabular-nums text-ash">{draft.questions.length}</span>}
            </h2>
            <div role="group" aria-label="How to edit the request" className="flex border border-line bg-surface p-0.5">
              {(["build", "json"] as Mode[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={mode === m}
                  onClick={() => onMode(m)}
                  className={`px-2.5 py-1 font-display text-[12px] font-medium ${
                    mode === m ? "bg-ink text-ground" : "text-ash hover:text-ink"
                  }`}
                >
                  {m === "build" ? "Build" : "JSON"}
                </button>
              ))}
            </div>
          </div>

          {mode === "build" ? (
            <Builder draft={draft} faults={faults} speech={speech} efforts={efforts} onEdit={onEdit} onAdd={onAdd} />
          ) : (
            <JsonEditor text={json} error={jsonError} faults={faults} onChange={onJson} />
          )}
        </section>

        {mode === "build" && loose.length > 0 && (
          <ul className="flex flex-col gap-1">
            {loose.map((fault) => (
              <li key={fault.code} className="text-[13px] leading-snug text-warn">
                {fault.message}
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Pinned, like the composer: the action does not scroll away from the
          questions it is about. */}
      <div className="shrink-0 border-t border-line px-4 py-3">
        {busy ? (
          <button type="button" onClick={onStop} className="cut w-full bg-surface px-4 py-2.5 font-display text-[14px] font-semibold text-ink hover:bg-line">
            Stop
          </button>
        ) : (
          <button
            type="button"
            disabled={blocked || !ready || loading || dictating}
            onClick={onSend}
            className="cut w-full bg-ink px-4 py-2.5 font-display text-[14px] font-semibold text-ground hover:bg-ember disabled:cursor-not-allowed disabled:bg-line disabled:text-ash"
          >
            Decide
          </button>
        )}
        <p className="mt-1.5 text-center font-display text-[11px] text-ash">
          {!ready
            ? "Waiting for the model."
            : busy
              ? "One prefill of the evidence, shared by every question."
              : dictating
                ? "A dictation is under way. Decide waits until its words land."
                : draft.questions.length === 0
                  ? "Add a question, or pick an example."
                  : blocked
                    ? "Something above needs finishing."
                    : `${draft.questions.length} question${draft.questions.length === 1 ? "" : "s"}, one request.`}
        </p>
      </div>
    </aside>
  );
}

/**
 * What the request asks of every question (GitHub #998, #1002), between the
 * evidence and the questions as the body writes it: the undetermined option
 * and the effort a reasoned decision reasons at, each empty choice the
 * default and sent as no field — the server's own undetermined setting, and
 * no reasoning — and, once a question reasons, whether its answer carries the
 * reasoning's text. A question's own, under its More, wins over these.
 *
 * The box stays on the page while it is ticked, whatever reasons: nothing the
 * request sends is out of sight.
 */
function RequestRow({ draft, efforts, onEdit }: { draft: Draft; efforts?: ReasoningEffort[]; onEdit: (draft: Draft) => void }) {
  const reasons = reasonsAnywhere(draft);
  return (
    <div role="group" aria-label="What the request asks of every question">
      <div className="flex flex-wrap items-end gap-x-3 gap-y-2">
        <label className="block">
          <span className={`${caption} block`}>Undetermined</span>
          <select
            value={draft.undetermined ?? ""}
            onChange={(e) => onEdit(chooseRequest(draft, "undetermined", e.target.value === "" ? undefined : (e.target.value as Undetermined)))}
            name="request-undetermined"
            aria-label="The undetermined option, for every question"
            className={`${fieldLook} mt-1 block w-[9rem] font-display text-[13px]`}
          >
            <option value="">{DEFAULT_UNDETERMINED.label}</option>
            {UNDETERMINED.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className={`${caption} block`}>Reasoning</span>
          <select
            value={draft.reasoningEffort ?? ""}
            onChange={(e) => onEdit(chooseRequest(draft, "reasoningEffort", e.target.value === "" ? undefined : (e.target.value as ReasoningEffort)))}
            name="request-reasoning"
            aria-label="The effort every question reasons at"
            className={`${fieldLook} mt-1 block w-[7.5rem] font-display text-[13px]`}
          >
            <option value="">none</option>
            {offeredEfforts(efforts, draft.reasoningEffort).map((effort) => (
              <option key={effort} value={effort}>
                {effort}
              </option>
            ))}
          </select>
        </label>
        {(reasons || draft.includeReasoning) && (
          <label className="flex items-center gap-2 pb-2 text-[13px] text-ink">
            <input
              type="checkbox"
              name="request-include-reasoning"
              checked={draft.includeReasoning ?? false}
              onChange={(e) => onEdit(chooseRequest(draft, "includeReasoning", e.target.checked ? true : undefined))}
              className="size-3.5 shrink-0 cursor-pointer accent-ember"
            />
            Show the reasoning
          </label>
        )}
      </div>
      <p className="mt-1.5 text-[12px] leading-snug text-ash">
        {draft.undetermined ? UNDETERMINED_BLURB[draft.undetermined] : DEFAULT_UNDETERMINED.blurb}
        {reasons && ` ${REASONING_BLURB}`}
      </p>
    </div>
  );
}

function Builder({
  draft,
  faults,
  speech,
  efforts,
  onEdit,
  onAdd,
}: {
  draft: Draft;
  faults: Fault[];
  speech?: SpeechStatus;
  efforts?: ReasoningEffort[];
  onEdit: (draft: Draft) => void;
  onAdd: (kind: Primitive) => void;
}) {
  const replace = (index: number, question: Question) =>
    onEdit({ ...draft, questions: draft.questions.map((q, i) => (i === index ? question : q)) });
  const move = (index: number, by: -1 | 1) => {
    const questions = [...draft.questions];
    const [moved] = questions.splice(index, 1);
    questions.splice(index + by, 0, moved);
    onEdit({ ...draft, questions });
  };
  return (
    <>
      <ol className="mt-2 flex flex-col gap-2">
        {draft.questions.map((question, index) => (
          <DictatedQuestion
            key={question.uid}
            speech={speech}
            question={question}
            evidence={draft.evidence}
            faults={faults.filter((f) => f.uid === question.uid)}
            inherited={{ undetermined: draft.undetermined, reasoningEffort: draft.reasoningEffort }}
            efforts={efforts}
            first={index === 0}
            last={index === draft.questions.length - 1}
            onChange={(next) => replace(index, next)}
            onRemove={() => onEdit({ ...draft, questions: draft.questions.filter((_, i) => i !== index) })}
            onMove={(by) => move(index, by)}
          />
        ))}
      </ol>
      <div className="mt-3">
        <p className={caption}>Add a question</p>
        <div className="mt-1 flex flex-wrap gap-1.5">
          {PRIMITIVES.map((kind) => (
            <button
              key={kind}
              type="button"
              onClick={() => onAdd(kind)}
              className="cut flex items-center gap-1 bg-surface px-2.5 py-1.5 font-display text-[13px] font-medium text-ink hover:bg-line [--cut-size:6px]"
            >
              <IconPlus />
              {kind}
            </button>
          ))}
        </div>
      </div>
    </>
  );
}

function JsonEditor({
  text,
  error,
  faults,
  onChange,
}: {
  text: string;
  error: string | null;
  /** Every fault, not only the loose ones: the builder that shows the rest is not on screen. */
  faults: Fault[];
  onChange: (text: string) => void;
}) {
  return (
    <div className="mt-2">
      <textarea
        value={text}
        onChange={(e) => onChange(e.target.value)}
        name="decide-request"
        aria-label="The request, as JSON"
        spellCheck={false}
        rows={22}
        className={`w-full resize-y rounded-[2px] border bg-surface px-2.5 py-2 font-mono text-[12.5px] leading-relaxed text-ink focus:outline-none ${
          error ? "border-warn" : "border-line focus:border-ember"
        }`}
      />
      {error ? (
        <p className="mt-1 text-[12px] leading-snug text-warn">{error}. The builder still holds the last version that parsed.</p>
      ) : (
        <p className="mt-1 text-[12px] leading-snug text-ash">
          This is the body that will be sent. Option order is part of the prompt, so it is kept exactly as written here — even for keys
          that look like numbers.
        </p>
      )}
      {faults.length > 0 && (
        <ul className="mt-2 flex flex-col gap-1">
          {faults.map((fault) => (
            <li key={fault.code + fault.message} className="text-[12px] leading-snug text-warn">
              {fault.message}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** A question card with its own dictation, into its own field. */
function DictatedQuestion({ speech, ...card }: Omit<Parameters<typeof QuestionCard>[0], "dictation"> & { speech?: SpeechStatus }) {
  const dictation = useDictation({
    onChange: (text) => card.onChange({ ...card.question, instructions: jsonString(text) }),
    context: () => questionContext(card.evidence, card.question),
    speech,
  });
  return <QuestionCard {...card} dictation={dictation} />;
}
