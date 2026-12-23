import { useState } from "react";
import type { ReasoningEffort } from "../api/request.ts";
import { DictationMic, DictationStrip, HintText, toneClass } from "../speech/Dictation.tsx";
import { dictationHint } from "../speech/dictation.ts";
import { type Dictation, dictationKeys, useDictationState } from "../speech/useDictation.ts";
import { caption, field, fieldLook } from "../ui/classes.ts";
import { IconClose, IconPlus, IconTrash } from "../ui/icons.tsx";
import { asText, jsonString, writeOrdered } from "./json.ts";
import {
  chooseField,
  COMPRESSION_BLURB,
  COMPRESSIONS,
  DEFAULT_COMPRESSION,
  LOCATE_KIND_BLURB,
  LOCATE_KINDS,
  LOCATE_METHOD_BLURB,
  LOCATE_METHODS,
  type LocateMethod,
  type ResolvedKind,
  emptyOption,
  type Fault,
  DEFAULT_CEILING,
  hasFixedWidth,
  MAX_CEILING,
  MAX_DIGITS,
  MIN_DIGITS,
  type Option,
  DEFAULT_METHOD,
  type Evidence,
  isSpatial,
  locateTarget,
  SPATIAL_METHOD_BLURB,
  SPATIAL_METHODS,
  type SpatialMethod,
  PRIMITIVE_BLURB,
  PRIMITIVES,
  type Primitive,
  type Question,
  questionProse,
  DEFAULT_UNDETERMINED,
  headsAnswer,
  offeredEfforts,
  offeredUndetermined,
  REASONING_BLURB,
  takesUndetermined,
  UNDETERMINED_BLURB,
  UNDETERMINED_HEADS,
  UNDETERMINED_POINT_NOTE,
  type Undetermined,
} from "./model.ts";

// One question in the builder (GitHub #247).
//
// Every primitive's fields live on the question at once, so switching the type
// keeps what was already written: the selector is not a destructive control.
// The order of the options is editable because it is part of the prompt — each
// one is bound to the answer token at its position — and not a presentation.
//
// What the question asks takes dictation while it is prose: a mic on the
// card's top row, the strip under the field (spec speech/04).

export function QuestionCard({
  question,
  evidence,
  faults,
  first,
  last,
  inherited,
  efforts,
  onChange,
  onRemove,
  onMove,
  dictation,
}: {
  question: Question;
  /** What the question is asked over: a `locate` shows the segments its target cuts into. */
  evidence: Evidence;
  faults: Fault[];
  /** What the request asks of every question, which this one takes unless it has its own (GitHub #998, #1002). */
  inherited?: Inherited;
  /** The loaded model's reasoning efforts, where it names them. */
  efforts?: ReasoningEffort[];
  first: boolean;
  last: boolean;
  onChange: (next: Question) => void;
  onRemove: () => void;
  onMove: (by: -1 | 1) => void;
  /** Dictation into what the question asks. */
  dictation: Dictation;
}) {
  const set = <K extends keyof Question>(key: K, value: Question[K]) => onChange({ ...question, [key]: value });
  const bad = faults.length > 0;
  const mic = useDictationState(dictation);
  const said = dictationHint(mic, "Decide");
  const prose = questionProse(question) !== null;

  return (
    <li
      className={`cut border-l-2 bg-surface p-3 ${bad ? "border-l-warn" : "border-l-line"}`}
      {...dictationKeys(dictation, prose)}
    >
      {/* The type and the controls; what the question *asks* is the field
          below, because that is what a reader is here to write. */}
      <div className="flex items-center gap-2">
        <select
          value={question.kind}
          onChange={(e) => set("kind", e.target.value as Primitive)}
          name={`${question.uid}-type`}
          aria-label="Question type"
          className={`${fieldLook} w-[7.5rem] shrink-0 font-display text-[13px]`}
        >
          {PRIMITIVES.map((kind) => (
            <option key={kind} value={kind}>
              {kind}
            </option>
          ))}
        </select>
        <span className="min-w-0 flex-1" />
        {prose && (
          <DictationMic dictation={dictation} state={mic} label="Dictate into Question" title="Dictate into Question" compact />
        )}
        <div className="flex shrink-0 items-center">
          <MoveButton label="Move up" disabled={first} onClick={() => onMove(-1)}>
            ↑
          </MoveButton>
          <MoveButton label="Move down" disabled={last} onClick={() => onMove(1)}>
            ↓
          </MoveButton>
          <button
            type="button"
            aria-label="Delete this question"
            title="Delete this question"
            onClick={onRemove}
            className="grid size-8 place-items-center text-ash hover:bg-fault hover:text-ground"
          >
            <IconTrash />
          </button>
        </div>
      </div>

      <p className="mt-1.5 text-[12px] leading-snug text-ash">{PRIMITIVE_BLURB[question.kind]}</p>

      {question.instructions.kind === "string" ? (
        <>
          <textarea
            ref={dictation.field}
            value={question.instructions.value}
            onChange={(e) => set("instructions", jsonString(e.target.value))}
            name={`${question.uid}-instructions`}
            aria-label="What the model should decide"
            placeholder="What should the model decide?"
            rows={2}
            className={`${field} mt-2 resize-y text-[15px]`}
            // The field being dictated into keeps its ember border.
            style={mic.phase !== "idle" ? { borderColor: "var(--ember)" } : undefined}
          />
          {mic.phase !== "idle" && (
            <div className="mt-2">
              <DictationStrip dictation={dictation} state={mic} compact />
            </div>
          )}
          {said && (
            <p className={`mt-1 text-[12px] leading-snug ${toneClass(said.tone)}`}>
              <HintText text={said.text} />
            </p>
          )}
        </>
      ) : (
        <div className="mt-2">
          <pre className="max-h-24 overflow-auto border border-line bg-ground p-2 font-mono text-[12px] text-ink">
            {writeOrdered(question.instructions, 2)}
          </pre>
          <button
            type="button"
            onClick={() => set("instructions", jsonString(asText(question.instructions)))}
            className="mt-1 font-display text-[12px] text-ember hover:underline"
          >
            Edit as text
          </button>
        </div>
      )}

      {question.kind === "noul" && (
        <div className="mt-2 grid grid-cols-2 gap-2">
          <Labelled label="A yes means">
            <input value={question.yes} onChange={(e) => set("yes", e.target.value)} name={`${question.uid}-yes`} placeholder="Yes" className={field} />
          </Labelled>
          <Labelled label="A no means">
            <input value={question.no} onChange={(e) => set("no", e.target.value)} name={`${question.uid}-no`} placeholder="No" className={field} />
          </Labelled>
        </div>
      )}

      {question.kind === "choice" && (
        <OptionList options={question.options} stem={question.uid} onChange={(options) => set("options", options)} />
      )}

      {question.kind === "score" && <LevelList levels={question.levels} stem={question.uid} onChange={(levels) => set("levels", levels)} />}

      {hasFixedWidth(question.kind) && (
        <DigitField label="Digits per number" value={question.digits} max={MAX_DIGITS} name={`${question.uid}-digits`} onChange={(digits) => set("digits", digits ?? 0)}>
          {question.kind === "number"
            ? `Up to ${nines(question.digits)}.`
            : `The prompt declares a 0–${nines(question.digits)} scale on each axis.`}
        </DigitField>
      )}

      {/* Which way a `point` or a `box` is answered (GitHub #260, #263). The
          empty value is not a missing choice: it is the default the endpoint
          would pick, and the two primitives do not pick alike — a point
          follows the load (head where it has a calibrated pointing head,
          chain where it has none) and a box is the chain on every load. The
          answer says which ran either way, so the default is left as an
          absent field rather than guessed at here. */}
      {isSpatial(question.kind) && (
        <div className="mt-2 flex items-start gap-3">
          <Labelled label="Answered by">
            <select
              value={question.method ?? ""}
              onChange={(e) => set("method", e.target.value === "" ? null : (e.target.value as SpatialMethod))}
              name={`${question.uid}-method`}
              aria-label={`How this ${question.kind} is answered`}
              className={`${fieldLook} w-[8.5rem] font-display text-[13px]`}
            >
              <option value="">{DEFAULT_METHOD[question.kind as "point" | "box"].label}</option>
              {SPATIAL_METHODS.map((method) => (
                <option key={method} value={method}>
                  {method}
                </option>
              ))}
            </select>
          </Labelled>
          <p className="pb-1 text-[12px] leading-snug text-ash">
            {question.method === null
              ? DEFAULT_METHOD[question.kind as "point" | "box"].blurb
              : SPATIAL_METHOD_BLURB[question.kind as "point" | "box"][question.method]}
          </p>
        </div>
      )}

      {/* A scalar's field is a **ceiling**, so blank is its default and blank
          is a legal request: the run closes itself when the number is
          complete, and the caller who does not know the magnitude is the one
          this primitive exists for. */}
      {question.kind === "scalar" && (
        <DigitField
          label="Digits at most"
          value={question.ceiling}
          max={MAX_CEILING}
          name={`${question.uid}-ceiling`}
          placeholder={String(DEFAULT_CEILING)}
          onChange={(ceiling) => set("ceiling", ceiling)}
        >
          A ceiling, not a width — the answer ends as soon as the number is complete, and may have a decimal part or a sign. Leave
          it empty when you do not know the magnitude and it asks for {DEFAULT_CEILING}; {MAX_CEILING} is the most you can ask for,
          which is where an f64 stops.
        </DigitField>
      )}

      {question.kind === "locate" && (
        <WithinField value={question.within} evidence={evidence} name={`${question.uid}-within`} onChange={(within) => set("within", within)} />
      )}

      {/* A locate's route (GitHub #278): three selectors in the shape of a
          point's method, each empty choice the endpoint's default and sent as
          no field. The answer names all three, defaults included, so none is
          resolved here — except that a records array is one by its shape
          alone, which the kind's sentence says. */}
      {question.kind === "locate" && <LocateRoute question={question} evidence={evidence} onChange={onChange} />}

      <label className="mt-3 flex items-baseline gap-2">
        <span className={`${caption} shrink-0`}>Answer name</span>
        <input
          value={question.id}
          onChange={(e) => set("id", e.target.value)}
          name={`${question.uid}-id`}
          title="The key this question's answer comes back under"
          placeholder="answer_name"
          className={`${fieldLook} min-w-0 flex-1 py-1 font-mono text-[12px]`}
        />
      </label>

      <OwnSettings question={question} inherited={inherited ?? {}} efforts={efforts} onChange={onChange} />

      {bad && (
        <ul className="mt-2 flex flex-col gap-1">
          {faults.map((fault) => (
            <li key={fault.code + fault.message} className="text-[12px] leading-snug text-warn">
              {fault.message}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

/**
 * The options of a `choice`, in the order they will be sent.
 *
 * A description is a sentence in a column with room for about six words, so
 * when one is too long to read its neighbours fold away and it takes the whole
 * row. They fold back the moment focus leaves.
 *
 * Only when it is **actually clipped**: a description that fits is left where
 * it is, because moving a row that was already readable is motion for its own
 * sake. And once folded it stays folded until focus leaves — re-checking would
 * find the text fits *because* the row widened, fold it back, find it clipped
 * again, and oscillate.
 *
 * The width rides on a wrapper rather than on the controls themselves: a
 * second width utility on an element that already carries one does not win —
 * Tailwind emits its own in its own order — so the collapsing box is a box of
 * its own, and the control inside it keeps its size and is clipped.
 *
 * Everything stays reachable by keyboard: the name and the delete button are
 * still in the tab order while folded, and focusing either unfolds the row
 * again.
 */
function OptionList({ options, stem, onChange }: { options: Option[]; stem: string; onChange: (options: Option[]) => void }) {
  const [writing, setWriting] = useState<number | null>(null);
  const replace = (index: number, option: Option) => onChange(options.map((o, i) => (i === index ? option : o)));
  /** Widen this row if what it holds does not fit; never narrow it. */
  const widenIfClipped = (index: number, field: HTMLInputElement) => {
    if (isClipped(field)) setWriting(index);
  };
  const fold = "shrink-0 overflow-hidden transition-[width,margin] duration-200 motion-reduce:transition-none";
  return (
    <div className="mt-2">
      <p className={caption}>Options, in the order the prompt lists them</p>
      <ol className="mt-1 flex flex-col gap-1">
        {options.map((option, index) => {
          const wide = writing === index;
          return (
            <li key={index} className="flex items-center">
              <span className={`${fold} ${wide ? "mr-0 w-0" : "mr-1.5 w-[7.5rem]"}`}>
                <input
                  value={option.key}
                  onChange={(e) => replace(index, { ...option, key: e.target.value })}
                  onFocus={() => setWriting(null)}
                  name={`${stem}-option-${index}-key`}
                  aria-label={`Option ${index + 1} name`}
                  placeholder="name"
                  className={`${fieldLook} w-[7.5rem] font-mono text-[13px]`}
                />
              </span>
              <input
                value={option.description}
                onChange={(e) => {
                  replace(index, { ...option, description: e.target.value });
                  // The element already holds the new text, so this measures
                  // the line as it now is: a row widens the moment its
                  // description outgrows it.
                  widenIfClipped(index, e.currentTarget);
                }}
                onFocus={(e) => widenIfClipped(index, e.currentTarget)}
                onBlur={() => setWriting((current) => (current === index ? null : current))}
                name={`${stem}-option-${index}-description`}
                aria-label={`Option ${index + 1} description`}
                placeholder="what it means — blank lets the name speak for itself"
                className={`${fieldLook} min-w-0 flex-1`}
              />
              <span className={`${fold} ${wide ? "ml-0 w-0" : "ml-1.5 w-7"}`} onFocus={() => setWriting(null)}>
                <RemoveButton label={`Remove option ${index + 1}`} onClick={() => onChange(options.filter((_, i) => i !== index))} />
              </span>
            </li>
          );
        })}
      </ol>
      <AddButton onClick={() => onChange([...options, emptyOption()])}>Add an option</AddButton>
    </div>
  );
}

/**
 * Whether a field is showing less than it holds.
 *
 * A pixel of rounding is not an overflow: a box whose content is one pixel
 * over reads as full, and treating that as clipped would widen rows nobody
 * would call unreadable.
 */
export const isClipped = (field: { scrollWidth: number; clientWidth: number }): boolean =>
  field.scrollWidth > field.clientWidth + 1;

/** The levels of a `score`, low to high; the answer is a weighted average of their positions. */
function LevelList({ levels, stem, onChange }: { levels: string[]; stem: string; onChange: (levels: string[]) => void }) {
  return (
    <div className="mt-2">
      <p className={caption}>Levels, lowest first</p>
      <ol className="mt-1 flex flex-col gap-1">
        {levels.map((level, index) => (
          <li key={index} className="flex items-center gap-1.5">
            <span className="w-5 shrink-0 text-right font-display text-[12px] tabular-nums text-ash">{index}</span>
            <input
              value={level}
              onChange={(e) => onChange(levels.map((l, i) => (i === index ? e.target.value : l)))}
              name={`${stem}-level-${index}`}
              aria-label={`Level ${index}`}
              placeholder="what this level means"
              className={`${fieldLook} min-w-0 flex-1`}
            />
            <RemoveButton label={`Remove level ${index}`} onClick={() => onChange(levels.filter((_, i) => i !== index))} />
          </li>
        ))}
      </ol>
      <AddButton onClick={() => onChange([...levels, ""])}>Add a level</AddButton>
    </div>
  );
}

/**
 * How many digits, and what that buys, side by side.
 *
 * `null` is a field left empty, which only a scalar's ceiling may be. A fixed
 * width emptied reads as zero and is reported as the refusal it is, rather
 * than being quietly rewritten to a width nobody typed.
 */
function DigitField({
  label,
  value,
  max,
  name,
  placeholder,
  onChange,
  children,
}: {
  label: string;
  value: number | null;
  /** A width stops at `MAX_DIGITS`; a ceiling reaches further, and says so. */
  max: number;
  name: string;
  placeholder?: string;
  onChange: (value: number | null) => void;
  children: React.ReactNode;
}) {
  return (
    <div className="mt-2 flex items-end gap-3">
      <Labelled label={label}>
        <input
          type="number"
          min={MIN_DIGITS}
          max={max}
          value={value ?? ""}
          onChange={(e) => onChange(e.target.value.trim() === "" ? null : Number(e.target.value))}
          name={name}
          aria-label={label}
          placeholder={placeholder}
          className={`${fieldLook} w-20 tabular-nums`}
        />
      </Labelled>
      <p className="pb-2 text-[12px] leading-snug text-ash">{children}</p>
    </div>
  );
}

/**
 * Where a `locate` searches, and what it will choose between there.
 *
 * The count is the answer to "did I point at the right thing": a pointer at
 * an object key holding a log says how many lines it cut, and a mistyped one
 * says nothing here — its refusal reads with the question's other faults
 * below, in the words the server would use.
 */
function WithinField({ value, evidence, name, onChange }: { value: string; evidence: Evidence; name: string; onChange: (within: string) => void }) {
  const cut = locateTarget(evidence, value);
  return (
    <div className="mt-2 flex items-end gap-3">
      <Labelled label="Search within">
        <input
          value={value}
          onChange={(e) => onChange(e.target.value)}
          name={name}
          aria-label="Search within (a JSON Pointer)"
          title="An RFC 6901 JSON Pointer into the evidence, like /log or /tickets. Empty searches the whole evidence."
          placeholder="the whole evidence"
          spellCheck={false}
          className={`${fieldLook} w-[11rem] font-mono text-[13px]`}
        />
      </Labelled>
      <p className="pb-2 text-[12px] leading-snug text-ash">
        {cut?.ok ? segmentCount(cut.target.unit, cut.target.owns) : "A JSON Pointer to a string, whose lines it chooses between, or to a list, whose elements it does."}
      </p>
    </div>
  );
}

/** "12 lines to choose between", and how many of them are blank and cannot be chosen. */
function segmentCount(unit: "line" | "item", owns: boolean[]): string {
  const blank = owns.filter((own) => !own).length;
  const plural = owns.length === 1 ? unit : `${unit}s`;
  const rest = blank === 0 ? "" : ` — ${blank} of them blank, which it never names`;
  return `${owns.length} ${plural} to choose between, numbered from 0${rest}.`;
}

/** The kinds a question can name, `auto` being the empty choice. */
const NAMED_KINDS = LOCATE_KINDS.filter((kind): kind is ResolvedKind => kind !== "auto");
/** The methods a question can name, the `shortlist` being the empty choice. */
const NAMED_METHODS = LOCATE_METHODS.filter((method): method is Exclude<LocateMethod, "shortlist"> => method !== "shortlist");

/**
 * The kind, the method and the compression of a `locate` (GitHub #278).
 *
 * The sentence beside each says what the current choice does. `auto`'s says
 * what it will tell where the tab can know it: an array of JSON objects is a
 * records array by its shape alone, and a log against prose is the fold's to
 * say, which the server runs.
 */
function LocateRoute({ question, evidence, onChange }: { question: Question; evidence: Evidence; onChange: (next: Question) => void }) {
  const cut = locateTarget(evidence, question.within);
  const records = cut?.ok === true && cut.target.records;
  return (
    <>
      <SelectField
        label="Text kind"
        aria="The kind of text this locate reads"
        name={`${question.uid}-kind`}
        value={question.textKind}
        empty="auto"
        values={NAMED_KINDS}
        onChange={(textKind) => onChange(chooseField(question, "textKind", textKind))}
      >
        {question.textKind === null
          ? `${LOCATE_KIND_BLURB.auto}${records ? " This target is an array of JSON objects: auto reads it as records." : ""}`
          : LOCATE_KIND_BLURB[question.textKind]}
      </SelectField>
      <SelectField
        label="Answered by"
        aria="How this locate is answered"
        name={`${question.uid}-method`}
        value={question.locateMethod}
        empty="shortlist"
        values={NAMED_METHODS}
        onChange={(locateMethod) => onChange(chooseField(question, "locateMethod", locateMethod))}
      >
        {LOCATE_METHOD_BLURB[question.locateMethod ?? "shortlist"]}
      </SelectField>
      <SelectField
        label="Compression"
        aria="What this locate's text is read as"
        name={`${question.uid}-compression`}
        value={question.compression}
        empty={DEFAULT_COMPRESSION.label}
        values={COMPRESSIONS}
        onChange={(compression) => onChange(chooseField(question, "compression", compression))}
      >
        {question.compression === null ? DEFAULT_COMPRESSION.blurb : COMPRESSION_BLURB[question.compression]}
      </SelectField>
    </>
  );
}

/** The request's own fields, as a question that names none of its own takes them. */
type Inherited = { undetermined?: Undetermined; reasoningEffort?: ReasoningEffort };

/**
 * The question's own undetermined option and effort (GitHub #998, #1002),
 * each winning over the request's, under a More: most questions take the
 * request's. Each empty choice names what the request gives it, and is sent
 * as no field. A `locate` keeps its own not-found, so it is offered the
 * effort alone; a `point` or a `box` the heads answer reads no "no value",
 * so it is offered `off` alone, which is what applies to it. A `point` with
 * no method follows the load, which nothing the tab reads describes: it keeps
 * every value, and says where the server refuses them.
 *
 * Open on a question that has one of its own, read once when the card
 * mounts: a disclosure that closed as the reader chose the request's again
 * would be the control moving under their hand.
 */
function OwnSettings({
  question,
  inherited,
  efforts,
  onChange,
}: {
  question: Question;
  inherited: Inherited;
  efforts?: ReasoningEffort[];
  onChange: (next: Question) => void;
}) {
  const [open] = useState(question.undetermined !== undefined || question.reasoningEffort !== undefined);
  const effort = question.reasoningEffort;
  const heads = headsAnswer(question);
  return (
    <details className="mt-2" open={open}>
      <summary className="cursor-pointer select-none font-display text-[12px] text-ember hover:underline">More</summary>
      {takesUndetermined(question.kind) && (
        <SelectField
          label="Undetermined"
          aria="This question's undetermined option"
          name={`${question.uid}-undetermined`}
          value={question.undetermined ?? null}
          empty={heads ? UNDETERMINED_HEADS.label : `request's (${inherited.undetermined ?? DEFAULT_UNDETERMINED.label})`}
          values={offeredUndetermined(question)}
          onChange={(undetermined) => onChange(chooseField(question, "undetermined", undetermined ?? undefined))}
        >
          {heads
            ? UNDETERMINED_HEADS.blurb
            : `${question.undetermined ? UNDETERMINED_BLURB[question.undetermined] : "The request's, which every question takes unless it has its own."}${heads === null ? ` ${UNDETERMINED_POINT_NOTE}` : ""}`}
        </SelectField>
      )}
      <SelectField
        label="Reasoning"
        aria="The effort this question reasons at"
        name={`${question.uid}-reasoning`}
        value={effort ?? null}
        empty={`request's (${inherited.reasoningEffort ?? "none"})`}
        values={["none", ...offeredEfforts(efforts, effort)]}
        onChange={(chosen) => onChange(chooseField(question, "reasoningEffort", chosen ?? undefined))}
      >
        {effort === undefined ? "The request's." : effort === "none" ? "Read with no reasoning, whatever the request asks." : REASONING_BLURB}
      </SelectField>
    </details>
  );
}

/** One selector of a question's chosen field: the empty choice first, then the values it can name. */
function SelectField<T extends string>({
  label,
  aria,
  name,
  value,
  empty,
  values,
  onChange,
  children,
}: {
  label: string;
  aria: string;
  name: string;
  value: T | null;
  /** What the empty choice is called: the default's own name, or what the default follows. */
  empty: string;
  values: readonly T[];
  onChange: (value: T | null) => void;
  children: React.ReactNode;
}) {
  return (
    <div className="mt-2 flex items-start gap-3">
      <Labelled label={label}>
        <select
          value={value ?? ""}
          onChange={(e) => onChange(e.target.value === "" ? null : (e.target.value as T))}
          name={name}
          aria-label={aria}
          className={`${fieldLook} w-[8.5rem] font-display text-[13px]`}
        >
          <option value="">{empty}</option>
          {values.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      </Labelled>
      <p className="pb-1 text-[12px] leading-snug text-ash">{children}</p>
    </div>
  );
}

/** The widest number a field that wide can hold, which is what a reader wants to see. */
const nines = (digits: number) => "9".repeat(Math.max(1, Math.min(MAX_DIGITS, digits)));

function Labelled({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className={`${caption} block`}>{label}</span>
      <span className="mt-1 block">{children}</span>
    </label>
  );
}

function MoveButton({ label, disabled, onClick, children }: { label: string; disabled: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="grid size-7 shrink-0 place-items-center font-display text-[13px] text-ash hover:bg-line hover:text-ink disabled:opacity-30 disabled:hover:bg-transparent"
    >
      {children}
    </button>
  );
}

function RemoveButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={onClick}
      className="grid size-7 shrink-0 place-items-center text-ash hover:bg-line hover:text-fault"
    >
      <IconClose />
    </button>
  );
}

function AddButton({ onClick, children }: { onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="mt-1.5 flex items-center gap-1.5 font-display text-[13px] font-medium text-ember hover:underline"
    >
      <IconPlus />
      {children}
    </button>
  );
}
