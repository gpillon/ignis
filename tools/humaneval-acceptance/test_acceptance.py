"""CPU tests of the served HumanEval run (acceptance.py, GitHub #813): the request it sends, the
counters it reads, the figure it makes of them, and the server it starts.

python -m pytest tools/humaneval-acceptance      or, without pytest:      python tools/humaneval-acceptance/test_acceptance.py
"""
import acceptance

METRICS = """# HELP ignis_speculative_rounds_total Verify rounds run.
# TYPE ignis_speculative_rounds_total counter
ignis_speculative_rounds_total 40
# TYPE ignis_speculative_drafted_tokens_total counter
ignis_speculative_drafted_tokens_total 280
# TYPE ignis_speculative_accepted_tokens_total counter
ignis_speculative_accepted_tokens_total 131
# TYPE ignis_speculative_position_accepted_total counter
ignis_speculative_position_accepted_total{position="1"} 33
"""


def test_the_request_is_the_publishers_humaneval_task_greedy_with_thinking_on():
    body = acceptance.request_body("qwen4-35b-a3b", "def f():\n    pass\n")
    # The harness's wording (its HumanEval task), one user turn, no system message.
    assert body["messages"] == [{"role": "user", "content": "Write a solution to the following problem and make sure "
                                 "that it passes the tests:\n```python\ndef f():\n    pass\n\n```"}]
    assert body["model"] == "qwen4-35b-a3b"
    assert body["temperature"] == 0 and body["enable_thinking"] is True and body["stream"] is False
    # The task's own cap, unless asked otherwise.
    assert body["max_tokens"] == 1024
    assert acceptance.request_body("m", "x", max_tokens=4096)["max_tokens"] == 4096


def test_the_counters_are_read_off_the_metrics_and_a_family_not_shown_yet_is_zero():
    assert acceptance.counters(METRICS) == {"rounds": 40, "drafted": 280, "accepted": 131}
    # Before the first verify round the families are not rendered at all.
    assert acceptance.counters("# TYPE ignis_requests_total counter\nignis_requests_total 3\n") == \
        {"rounds": 0, "drafted": 0, "accepted": 0}


def test_tokens_a_round_are_the_output_tokens_over_the_verify_rounds_of_all_calls():
    records = [
        {"completion_tokens": 101, "rounds": 20, "accepted": 80, "drafted": 140},
        {"completion_tokens": 50, "rounds": 10, "accepted": 39, "drafted": 70},
        # A call that drafted nothing: its tokens count, it has no round.
        {"completion_tokens": 9, "rounds": 0, "accepted": 0, "drafted": 0},
    ]
    s = acceptance.summary(records)
    assert s["requests"] == 3 and s["completion_tokens"] == 160 and s["rounds"] == 30
    assert abs(s["tokens_a_round"] - 160 / 30) < 1e-12
    # The rounds' own count: each commits its accepted drafts and one token of the target.
    assert abs(s["committed_a_round"] - (30 + 119) / 30) < 1e-12
    # Tokens no round committed: each call's first, and the 9 - 1 of the call without rounds.
    assert s["outside_rounds"] == 160 - 30 - 119 == 11
    assert s["requests_without_rounds"] == 1
    assert acceptance.summary([])["tokens_a_round"] is None


def test_the_server_runs_on_its_own_config_and_listeners_with_dflash2_and_vision_off():
    cmd = acceptance.server_command("srv.exe", "m.ninfer", "run/config.yaml", 18813, 19813)
    flag = lambda name: cmd[cmd.index(name) + 1]  # noqa: E731
    assert cmd[0] == "srv.exe"
    assert flag("--config") == "run/config.yaml"
    assert flag("--server-bind") == "127.0.0.1:18813" and flag("--server-metrics-bind") == "127.0.0.1:19813"
    assert flag("--model-artifact") == "m.ninfer"
    assert flag("--spec-backend") == "dflash2" and flag("--spec-draft-tokens") == "7"
    assert flag("--vision-enabled") == "false"
    # As the publisher ran: no prefix cache, no thinking budget forced into a 1,024-token reply.
    assert flag("--reuse-prompt") == "off" and flag("--model-thinking-budget") == "off"
    assert flag("--model-loop-guard") == "off" and flag("--server-ui") == "false"
    env = acceptance.server_env({"PATH": "p", "IGNIS_MODEL_ID": "x", "ignis_lower": "y", "CUDA_VISIBLE_DEVICES": "0"})
    assert env == {"PATH": "p", "CUDA_VISIBLE_DEVICES": "0"}


def test_a_load_that_read_another_config_file_or_says_none_is_named():
    line = '{"event_name":"ignis.config.source","attributes":{"source":"explicit","path":"run/config.yaml"}}'
    assert acceptance.config_source_problem("noise\n" + line + "\n", "run/config.yaml") is None
    other = line.replace("run/config.yaml", "C:/Users/u/AppData/Roaming/ignis/config.yaml")
    assert "AppData" in acceptance.config_source_problem(other, "run/config.yaml")
    assert "does not say" in acceptance.config_source_problem("plain text\n", "run/config.yaml")


def test_mtbench_rows_are_two_turn_conversations_and_the_figure_is_grouped_by_turn_and_category():
    import json
    import os
    import tempfile
    line = {"question_id": 81, "category": "writing", "turns": ["first", "second"]}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "question.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n\n")
        assert acceptance.load_rows(path, "mtbench") == [{"id": 81, "category": "writing", "turns": ["first", "second"]}]
    body = acceptance.chat_body("m", [{"role": "user", "content": "x"}], 2048)
    assert body["temperature"] == 0 and body["enable_thinking"] is True and body["max_tokens"] == 2048
    assert acceptance.MAX_TOKENS == {"humaneval": 1024, "mtbench": 2048}
    records = [
        {"turn": 1, "category": "a", "completion_tokens": 10, "rounds": 2, "accepted": 6, "drafted": 14},
        {"turn": 2, "category": "a", "completion_tokens": 9, "rounds": 3, "accepted": 4, "drafted": 21},
        {"turn": 2, "category": "b", "completion_tokens": 8, "rounds": 2, "accepted": 4, "drafted": 14},
    ]
    assert acceptance.grouped(records, "turn")["1"]["tokens_a_round"] == 5
    assert acceptance.grouped(records, "turn")["2"]["tokens_a_round"] == 17 / 5
    assert acceptance.grouped(records, "category")["b"]["requests"] == 1


def test_the_mtp_head_is_served_at_its_two_drafts():
    cmd = acceptance.server_command("srv.exe", "m.ninfer", "c.yaml", 1, 2, spec="mtp")
    assert cmd[cmd.index("--spec-backend") + 1] == "mtp" and cmd[cmd.index("--spec-draft-tokens") + 1] == "2"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
