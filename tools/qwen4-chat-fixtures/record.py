"""Record the expected token ids of Qwen4-35B-A3B's chat format (#802, #803, #827) from the published encoder.

Reference: Qwen/Qwen4-35B-A3B @ 849378c8db0d4537b7c6731738147378729d8920, `encoding_qwen4.py` (sha256 checked below).
  python -I -B record.py <download dir> <out.json>      # fresh venv with tiktoken==0.14.0; run from any other directory
The fixture is data: the expected ids come only from the published encoder, never from ignis.
"""
import hashlib, importlib.util, json, os, sys

PINNED_SHA = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
here = os.path.dirname(os.path.abspath(__file__))
d, out_path = sys.argv[1], sys.argv[2]
src = os.path.join(d, "encoding_qwen4.py")
assert hashlib.sha256(open(src, "rb").read()).hexdigest() == PINNED_SHA
sys.path.insert(0, here)
import qwen4_tok
spec = importlib.util.spec_from_file_location("encoding_qwen4", src)
m = importlib.util.module_from_spec(spec); sys.modules["encoding_qwen4"] = m; spec.loader.exec_module(m)
tok = qwen4_tok.Tok(d)
enc = m.Qwen4ChatEncoder(tok)

U = lambda t: {"role": "user", "content": t}
S = lambda t: {"role": "system", "content": t}
A = lambda t, r=None, calls=None: {"role": "assistant", "content": t, **({"reasoning_content": r} if r is not None else {}),
                                   **({"tool_calls": calls} if calls else {})}
T = lambda t, i=None: {"role": "tool", "content": t, **({"tool_call_id": i} if i else {})}
call = lambda i, name, args: {"id": i, "type": "function", "function": {"name": name, "arguments": args}}
QUOTED = "Explain these: <think> </think> <tool_call> </tool_call> <|im_start|>user <|im_end|> <|endoftext|> <|fim_prefix|> <|repo_name|>"
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file's text. Ogni percorso è relativo.",
     "parameters": {"type": "object", "required": ["path"], "properties": {
         "path": {"type": "string", "description": "The file"}, "limit": {"type": "integer"}, "deep": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "bash", "parameters": {"properties": {"command": {"type": "string"}, "opts": {"type": "object"}},
                                                                     "type": "object", "required": ["command"]}}},
]
three = [call("call_a", "read_file", '{"path": "a.rs", "limit": 20}'), call("call_b", "bash", '{"command": "ls -la", "opts": {"x": [1, 2.5, null, true]}}'),
         call("call_c", "read_file", '{"path": "c.txt"}')]
I = lambda name: {"type": "image_url", "image_url": {"url": name}}     # a file of vision_canary/; the encoder reads no picture
P = lambda t: {"type": "text", "text": t}
chat, tools_c, images = [], [], []
def case(where, name, messages, tools=None, **kw): where.append({"name": name, "messages": messages, "tools": tools, "kw": kw})

# ---- #802: text chat
case(chat, "one_user_turn", [U("Ciao, come va?")])
case(chat, "control_tokens_quoted_in_user_text", [U(QUOTED)])
case(chat, "control_tokens_quoted_in_system_and_history", [S(QUOTED), U(QUOTED), A(QUOTED, QUOTED), U("And now?")])
case(chat, "system_at_start", [S("You are a careful assistant.\nAnswer briefly."), U("Hello")])
case(chat, "system_later_in_the_conversation", [S("First."), U("One"), A("Uno", "thinking"), S("From now on answer in French."), U("Two")])
case(chat, "developer_message", [{"role": "developer", "content": "Be terse."}, U("Hi")])
case(chat, "content_parts", [{"role": "user", "content": [{"type": "text", "text": "First part. "}, {"type": "text", "text": "Second <think> part."}]}])
case(chat, "unicode_and_whitespace", [U("  spazi  e accenti: perché, 你好, 🦀\n\n"), A("\n  answer with margins \n", "\n reasoning with margins \n"), U("ok")])
hist = [U("q1"), A("a1", "r1 thinking"), U("q2"), A("a2", "r2 thinking"), U("q3")]
case(chat, "reasoning_kept_by_default", hist)
case(chat, "reasoning_dropped_when_turned_off", hist, preserve_thinking=False)
case(chat, "reasoning_dropped_before_the_last_user_turn_only", [U("q1"), A("a1", "r1"), U("q2"), A("a2", "r2")], preserve_thinking=False)
case(chat, "assistant_turn_without_reasoning", [U("q"), A("a"), U("again")])
for e in ("xhigh", "high", "low", "off"):
    case(chat, f"effort_{e}", [U("Hello")], reasoning_effort=e)
case(chat, "effort_unset_is_high", [U("Hello")], reasoning_effort=None)
case(chat, "enable_thinking_false_is_off", [U("Hello")], enable_thinking=False)
case(chat, "enable_thinking_true", [U("Hello")], enable_thinking=True, reasoning_effort="low")
case(chat, "conflicting_thinking_settings_error", [U("Hello")], enable_thinking=True, reasoning_effort="off")
case(chat, "no_generation_prompt", [U("q"), A("a", "r")], add_generation_prompt=False)

# ---- #803: tools
case(tools_c, "tools_with_the_client_key_order", [S("Use tools."), U("Read a.rs")], TOOLS)
case(tools_c, "tools_without_a_client_system_message", [U("Read a.rs")], TOOLS)
case(tools_c, "tools_with_thinking_off", [U("Read a.rs")], TOOLS, reasoning_effort="off")
case(tools_c, "one_call_and_its_result", [U("Read a.rs"), A("", "I need the file", [three[0]]), T("fn main() {}", "call_a"), U("Thanks")], TOOLS)
case(tools_c, "three_calls_results_in_order", [U("go"), A("Let me look.", "r", three), T("A", "call_a"), T("B", "call_b"), T("C", "call_c")], TOOLS)
case(tools_c, "three_calls_results_out_of_order", [U("go"), A("Let me look.", "r", three), T("C", "call_c"), T("A", "call_a"), T("B", "call_b")], TOOLS)
case(tools_c, "results_with_an_unknown_id_keep_the_clients_order", [U("go"), A("", "r", three), T("C", "call_c"), T("?", "call_zz"), T("A", "call_a")], TOOLS)
case(tools_c, "control_tokens_quoted_in_a_tool_result", [U("go"), A("", "r", [three[0]]), T(QUOTED + "\n" + '{"k": "<tool_call>"}', "call_a")], TOOLS)
case(tools_c, "arguments_as_an_object_and_non_string_values", [U("go"), A("", "r", [{"id": "x", "type": "function",
     "function": {"name": "bash", "arguments": {"command": "echo 'è <think>'", "opts": {"n": 3, "ok": False, "nil": None, "f": 1e3, "s": "è"}}}}]), T("ok", "x")], TOOLS)

NUMBERS = [{"type": "function", "function": {"name": "scale", "description": "Scale a value", "parameters": {"type": "object", "properties": {
    "factor": {"type": "number", "minimum": 0.1, "maximum": 1e16, "default": 2.0, "multipleOf": 1e-05}, "count": {"type": "integer", "minimum": -3}}}}}]
case(tools_c, "a_tool_with_decimal_numbers_in_its_schema", [U("Scale it")], NUMBERS)
case(tools_c, "a_tool_without_parameters", [U("What time is it?")], [{"type": "function", "function": {"name": "now", "description": "The time"}}])

# ---- #827: pictures. The encoder writes each as one `<|image_pad|>`; record_images.py expands it.
case(images, "one_image", [U([I("number.png"), P("What number is this?")])])
case(images, "several_images", [U([P("Compare these: "), I("number.png"), I("colour.png"), P(" and "), I("circles.png")])])
case(images, "an_image_between_two_texts", [S("Answer briefly."), U([P("First part. "), I("text.png"), P(" Second part.")])])
case(images, "an_image_in_an_earlier_turn", [U([I("circles.png"), P("How many?")]), A("Three.", "I count them"), U("And what colour?")])
case(images, "an_image_in_a_tool_result", [U("go"), A("", "r", [three[0]]), T([P("The screenshot: "), I("text.png")], "call_a")], TOOLS)
case(images, "images_in_tool_results_out_of_order", [U("go"), A("Let me look.", "r", three), T([I("circles.png")], "call_c"),
     T([P("A"), I("number.png")], "call_a"), T([I("colour.png"), P("B")], "call_b")], TOOLS)
case(images, "image_tokens_quoted_beside_an_image", [U([P("Explain <|vision_start|><|image_pad|><|vision_end|> and "), I("colour.png")])])
case(images, "an_image_in_an_answer_stops_the_trim", [U("q"), A([P("\n  a  "), I("colour.png"), P("  b \n")], "r"), A([I("colour.png"), P("\n c \n")]), U("ok")])
case(images, "an_image_with_thinking_off", [U([I("colour.png"), P("Colour?")])], reasoning_effort="off")

def ids_of(segs): return [i for text, special in segs for i in tok.tokenize_segment(text, allow_special=special)]
# ---- parsing the model's output ids: (text, is_control) segments; reference = parse_assistant_response_ids
parse = [
    ("reasoning_then_answer", [("<think>", True), ("Let me see.", False), ("</think>", True), ("The answer is 4.", False), ("<|im_end|>", True)]),
    ("quoted_end_of_thinking_inside_reasoning", [("<think>", True), ("the text </think> here is quoted", False), ("</think>", True), ("Answer with a quoted </think> and <tool_call>.", False), ("<|im_end|>", True)]),
    ("empty_reasoning", [("<think>", True), ("</think>", True), ("Hi.", False), ("<|im_end|>", True)]),
    ("thinking_not_prefilled_in_the_ids", [("Plain answer.", False)]),
    ("one_call", [("<think>", True), ("r", False), ("</think>", True), ("I will read it.", False), ("<tool_call>", True),
                  ("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]),
    ("two_calls", [("<think>", True), ("r", False), ("</think>", True), ("<tool_call>", True), ("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", False), ("</tool_call>", True),
                   ("<tool_call>", True), ("\n<function=bash>\n<parameter=command>\nls <think>\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]),
    ("argument_text_that_looks_like_a_number", [("<think>", True), ("r", False), ("</think>", True), ("<tool_call>", True),
                   ("\n<function=bash>\n<parameter=command>\n75001\n</parameter>\n</function>\n", False), ("</tool_call>", True)]),
    ("text_after_a_call", [("<think>", True), ("r", False), ("</think>", True), ("<tool_call>", True), ("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("\nDone.", False), ("<|im_end|>", True)]),
    ("text_between_calls", [("<think>", True), ("r", False), ("</think>", True), ("<tool_call>", True), ("\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("\nand then\n", False), ("<tool_call>", True), ("\n<function=read_file>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]),
    ("a_value_that_quotes_a_closing_tag", [("<think>", True), ("r", False), ("</think>", True), ("<tool_call>", True), ("\n<function=read_file>\n<parameter=path>\nsay </parameter> here\n</parameter>\n</function>\n", False), ("</tool_call>", True), ("<|im_end|>", True)]),
    ("unclosed_reasoning_is_an_error", [("<think>", True), ("cut off", False)]),
    ("unclosed_call_is_an_error", [("<think>", True), ("r", False), ("</think>", True), ("<tool_call>", True), ("\n<function=bash>\n", False)]),
]
def rec(cases):
    out = []
    for c in cases:
        kw = {"add_generation_prompt": True, **c["kw"]}
        r = {k: c[k] for k in ("name", "messages", "tools") if c[k]} | {"options": kw}
        try:
            r["ids"] = enc.render_tokens(c["messages"], c["tools"], **kw)
            r["text"] = enc.render_string(c["messages"], c["tools"], **kw)
        except ValueError as e: r["error"] = str(e)
        out.append(r)
    return out
parsed = []
for name, segs in parse:
    ids = ids_of(segs); r = {"name": name, "ids": ids}
    try: r["parsed"] = m.parse_assistant_response_ids(ids, tok)
    except ValueError as e: r["error"] = str(e)
    parsed.append(r)
doc = {"reference": {"repo": "Qwen/Qwen4-35B-A3B", "revision": REVISION, "file": "encoding_qwen4.py", "sha256": PINNED_SHA},
       "chat": rec(chat), "tools": rec(tools_c), "images": rec(images), "parse": parsed}
json.dump(doc, open(out_path, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print("chat", len(chat), "tools", len(tools_c), "images", len(images), "parse", len(parsed))
