"""Tokens a verify round of a served DFlash2 load on HumanEval's 164 prompts, counted as the drafter's
publisher counts them (GitHub #813): its model card's figure is the output tokens divided by the verify
steps, summed over all calls, greedy (temperature 0), thinking on, each prompt in the wording of the
benchmark harness the card names (its HumanEval task, cap 1,024 tokens), one call at a time. Not timed:
it prints no rate.

  python tools/humaneval-acceptance/acceptance.py --server <ignis-server> --artifact <main .ninfer>
         --prompts <prompts.json> --out <dir> [--port 18813] [--metrics-port 19813] [--max-tokens 1024]
         [--task humaneval|mtbench] [--spec dflash2|mtp]

`prompts.json` is a list of {"task_id", "prompt"}: the public `openai_humaneval` test split's prompts,
nothing else of it. The DFlash2 drafter's container (or the MTP head's) lies beside the artifact.

`--task mtbench` (GitHub #829) runs MT-Bench's 80 public questions as the harness's task does: `--prompts` is the
public `question.jsonl` ({"question_id", "category", "turns": [first, second]}), each question one conversation, the
second turn sent after the first's answer (its content, not its reasoning), cap 2,048 tokens (the harness's default for
the task) unless `--max-tokens` says otherwise. The summary also gives the figure by turn and by category. `--spec mtp`
serves the MTP head at 2 drafts (the profile's window) in place of DFlash2 at 7, for the comparison.

The script starts the server itself and stops it on every way out: an empty config file of the run's own
in `<dir>` (the user's config.yaml has no effect, which the load's `ignis.config.source` must confirm),
its own listeners, no `IGNIS_` variable, the rtx5090 profile, DFlash2 at 7 drafts, vision off, no prompt
reuse (the publisher served with its prefix cache off), no thinking budget (a 1,024-token cap would
otherwise force the reasoning closed at once) and no loop guard. Each call's output tokens are its
`usage.completion_tokens`, its verify rounds the change of `ignis_speculative_rounds_total` around it.
It writes `<dir>/calls.jsonl`, one line a call, and `<dir>/summary.json`, and prints the summary. Run it
through the GPU lock: `make gpu-run CMD='python tools/humaneval-acceptance/acceptance.py ...'`.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

# The harness's HumanEval prompt, as its task formats a row's `prompt`.
PROMPT = "Write a solution to the following problem and make sure that it passes the tests:\n```python\n{prompt}\n```"
MODEL_ID = "qwen4-35b-a3b"
# The MT-Bench task keeps the harness's default cap; HumanEval's task sets its own.
MAX_TOKENS = {"humaneval": 1024, "mtbench": 2048}
SPECS = {"dflash2": ("dflash2", "7"), "mtp": ("mtp", "2")}
COUNTERS = {"rounds": "ignis_speculative_rounds_total", "drafted": "ignis_speculative_drafted_tokens_total",
            "accepted": "ignis_speculative_accepted_tokens_total"}


def chat_body(model, messages, max_tokens):
    """The chat-completions body of a conversation: greedy, thinking on."""
    return {"model": model, "messages": messages,
            "temperature": 0, "max_tokens": max_tokens, "enable_thinking": True, "stream": False}


def request_body(model, prompt, max_tokens=1024):
    """The chat-completions body of one HumanEval prompt."""
    return chat_body(model, [{"role": "user", "content": PROMPT.format(prompt=prompt)}], max_tokens)


def load_rows(path, task):
    """The task's prompts as rows of {"id", "category", "turns"}: the user turns of one conversation."""
    with open(path, encoding="utf-8") as f:
        if task == "mtbench":
            raw = [json.loads(line) for line in f if line.strip()]
            return [{"id": r["question_id"], "category": r["category"], "turns": list(r["turns"])} for r in raw]
        return [{"id": r["task_id"], "category": None, "turns": [PROMPT.format(prompt=r["prompt"])]}
                for r in json.load(f)]


def grouped(records, key):
    """The figure of `summary` for each value of `key` over the records (the turn, the category)."""
    values = sorted({r[key] for r in records if r.get(key) is not None})
    return {str(v): summary([r for r in records if r.get(key) == v]) for v in values}


def counters(metrics_text):
    """The speculative counters of a metrics page; a family not rendered yet (no round run) is 0."""
    out = {}
    for key, name in COUNTERS.items():
        m = re.search(rf"^{name} (\d+)\s*$", metrics_text, re.M)
        out[key] = int(m.group(1)) if m else 0
    return out


def summary(records):
    """The figure over all calls: output tokens / verify rounds, and what the rounds alone committed."""
    total = {k: sum(r[k] for r in records) for k in ("completion_tokens", "rounds", "accepted", "drafted")}
    rounds = total["rounds"]
    return {
        "requests": len(records),
        **total,
        "tokens_a_round": total["completion_tokens"] / rounds if rounds else None,
        "committed_a_round": (rounds + total["accepted"]) / rounds if rounds else None,
        "outside_rounds": total["completion_tokens"] - rounds - total["accepted"],
        "requests_without_rounds": sum(1 for r in records if r["rounds"] == 0),
    }


def server_command(exe, artifact, config, port, metrics_port, spec="dflash2"):
    """The server's command line: its own config file and listeners, the load the figure is read on."""
    flags = [
        ("--config", config), ("--server-bind", f"127.0.0.1:{port}"),
        ("--server-metrics-bind", f"127.0.0.1:{metrics_port}"), ("--server-ui", "false"),
        ("--model-idle-unload", "0"), ("--model-loop-guard", "off"), ("--model-id", MODEL_ID),
        ("--model-artifact", artifact), ("--profile", "rtx5090"), ("--spec-backend", SPECS[spec][0]),
        ("--spec-draft-tokens", SPECS[spec][1]), ("--vision-enabled", "false"), ("--reuse-prompt", "off"),
        ("--model-thinking-budget", "off"), ("--server-request-timeout", "0"), ("--server-stream-timeout", "0"),
    ]
    return [exe] + [str(v) for pair in flags for v in pair]


def server_env(environ):
    """The server's environment: every `IGNIS_` variable taken out, whatever its case."""
    return {k: v for k, v in environ.items() if not k.upper().startswith("IGNIS_")}


def config_source_problem(log_text, config):
    """None when the load says it read `config` and no other file; else what is wrong."""
    for line in log_text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event_name") == "ignis.config.source":
            attributes = event.get("attributes") or {}
            if attributes.get("source") == "explicit" and attributes.get("path") == config:
                return None
            return f"the load read another config file than the run's: {attributes}"
    return "the load does not say which config file it read"


def _get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8")


def _post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as r:
        return json.loads(r.read().decode("utf-8"))


def _run(args, server):
    base, metrics = f"http://127.0.0.1:{args.port}", f"http://127.0.0.1:{args.metrics_port}/metrics"
    began = time.time()
    while True:
        if server.poll() is not None:
            raise SystemExit(f"the server exited ({server.returncode}) before it served: see {args.out}/server.log.err")
        try:
            if json.loads(_get(base + "/v1/models", timeout=5)).get("status") == "serving":
                break
        except (OSError, ValueError):
            pass
        if time.time() - began > args.ready_timeout:
            raise SystemExit(f"the server did not serve within {args.ready_timeout} s")
        time.sleep(2)
    with open(os.path.join(args.out, "server.log"), encoding="utf-8", errors="replace") as f:
        problem = config_source_problem(f.read(), args.config)
    if problem:
        raise SystemExit(problem)
    prompts = load_rows(args.prompts, args.task)
    records = []
    with open(os.path.join(args.out, "calls.jsonl"), "w", encoding="utf-8", newline="\n") as calls:
        for i, row in enumerate(prompts):
            messages = []
            for turn, text in enumerate(row["turns"], 1):
                messages.append({"role": "user", "content": text})
                before = counters(_get(metrics))
                reply = _post(base + "/v1/chat/completions", chat_body(MODEL_ID, messages, args.max_tokens))
                after = counters(_get(metrics))
                message = reply["choices"][0]["message"]
                messages.append({"role": "assistant", "content": message.get("content") or ""})
                record = {"task_id": row["id"], "category": row["category"], "turn": turn,
                          "completion_tokens": reply["usage"]["completion_tokens"],
                          **{k: after[k] - before[k] for k in COUNTERS},
                          "finish_reason": reply["choices"][0].get("finish_reason"),
                          "reasoning_chars": len(message.get("reasoning_content") or ""),
                          "content_chars": len(message.get("content") or "")}
                records.append(record)
                calls.write(json.dumps(record) + "\n")
                calls.flush()
                print(f"{i + 1}/{len(prompts)} {row['id']} turn {turn}: {record['completion_tokens']} tokens, "
                      f"{record['rounds']} rounds, {record['accepted']} drafts accepted, {record['finish_reason']}", flush=True)
    s = summary(records)
    if args.task == "mtbench":
        s["by_turn"], s["by_category"] = grouped(records, "turn"), grouped(records, "category")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=18813)
    p.add_argument("--metrics-port", type=int, default=19813)
    p.add_argument("--task", choices=sorted(MAX_TOKENS), default="humaneval")
    p.add_argument("--spec", choices=sorted(SPECS), default="dflash2")
    p.add_argument("--max-tokens", type=int, default=None, help="the task's cap: 1,024 HumanEval, 2,048 MT-Bench")
    p.add_argument("--ready-timeout", type=int, default=900)
    args = p.parse_args()
    args.max_tokens = args.max_tokens or MAX_TOKENS[args.task]
    os.makedirs(args.out, exist_ok=True)
    args.config = os.path.join(args.out, "config.yaml").replace("\\", "/")
    with open(args.config, "w", encoding="utf-8"):
        pass
    command = server_command(args.server, args.artifact, args.config, args.port, args.metrics_port, args.spec)
    with open(os.path.join(args.out, "command.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(" ".join(command) + "\n")
    with open(os.path.join(args.out, "server.log"), "w") as out, open(os.path.join(args.out, "server.log.err"), "w") as err:
        server = subprocess.Popen(command, stdout=out, stderr=err, stdin=subprocess.DEVNULL, env=server_env(os.environ))
        try:
            _run(args, server)
        finally:
            server.kill()
            server.wait()


if __name__ == "__main__":
    sys.exit(main())
