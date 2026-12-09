"""GitHub #854: N streamed chat requests at once; per request the time of each chunk.

usage: python -I drive.py <port> <model> <n> <max_tokens> <prompt_dir> <out.json>
Prints one line: n, tokens (usage), the writing window and ms a token over it.
The window: from the last request's first chunk (every lane writing) to the first request's last
chunk; ms a token = window / the chunks every lane received inside it.
"""
import http.client, json, sys, threading, time, os

port, model, n, max_tokens, prompt_dir, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
prompts = [open(os.path.join(prompt_dir, f"long_reply_{i}.txt"), encoding="utf-8").read().strip() for i in range(1, 5)]
results = [None] * n


def one(i):
    p = prompts[i % 4] + ("" if i < 4 else f"\n\nEnd with usage example {i + 1}.")
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": max_tokens,
                       "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
    c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=600)
    c.request("POST", "/v1/chat/completions", body, {"content-type": "application/json"})
    r = c.getresponse()
    stamps, usage, buf, text = [], None, b"", []
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        now = time.perf_counter()
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    continue
                j = json.loads(data)
                if j.get("usage"):
                    usage = j["usage"].get("completion_tokens")
                for ch in j.get("choices", []):
                    d = ch.get("delta", {})
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                        stamps.append(now)
                        text.append((d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or ""))
    results[i] = {"stamps": stamps, "tokens": usage, "text": "".join(text)}


t0 = time.perf_counter()
threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
for t in threads:
    t.start()
for t in threads:
    t.join()
first = max(r["stamps"][0] for r in results)
last = min(r["stamps"][-1] for r in results)
inside = sum(sum(1 for s in r["stamps"] if first < s <= last) for r in results)
tokens = sum(r["tokens"] or len(r["stamps"]) for r in results)
ms = (last - first) * 1000 / inside if inside else float("nan")
summary = {"n": n, "tokens": tokens, "chunks": [len(r["stamps"]) for r in results], "window_ms": (last - first) * 1000,
           "inside": inside, "ms_a_token": ms, "wall_ms": (time.perf_counter() - t0) * 1000}
json.dump({"summary": summary, "stamps": [[s - t0 for s in r["stamps"]] for r in results],
           "texts": [r["text"] for r in results]}, open(out, "w"))
print(json.dumps(summary))
