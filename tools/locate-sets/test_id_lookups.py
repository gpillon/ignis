"""The id lookups' promises (GitHub #1031): python tools/locate-sets/test_id_lookups.py."""
import re

import id_lookups as ids

logs = ids.make()
assert logs == ids.make(), "a seed writes the same set"
assert len(logs) == 45 and sum(len(l["questions"]) for l in logs) == 360
for one in logs:
    for q in one["questions"]:
        asked = re.search(r"request (\S+)\?", q["instructions"])[1]
        holding = [i for i, line in enumerate(one["lines"]) if f"request={asked} " in line]
        assert holding == [q["target"]], "an id names one line"
        for render in ("full", "last", "lines", "whole"):
            rows = ids.rendered(one, render)
            assert [i for i, r in enumerate(rows) if re.search(rf"\b{asked}\b", r)] == [q["row"]], render
    # The rows this set was asked over no longer hold the id: its `request=r` is cut at least.
    assert not any(q["instructions"].split()[-1][:-1] in ids.rendered(one, "cut")[q["row"]] for q in one["questions"])
    # The fold writes the ids whole since.
    assert ids.payments(one)[0] == ids.rendered(one, "whole")
assert ids.affixes_off(["request=r4024", "request=r4031"]) == ["24", "31"]
assert ids.affixes_off(["core.194", "core.1941"]) == ["core.194", "1"], "one nothing would be left of stays whole"
# With absent ids: every present one still names one line, and no line holds an absent one.
for kind in ids.IDS:
    one = ids.log(7, 30, kind, questions=4, absent=2)
    asked = {q["id"]: re.search(r"request (\S+)\?", q["instructions"])[1] for q in one["questions"]}
    assert len(set(asked.values())) == 6 and sum(q["target"] is None for q in one["questions"]) == 2
    for q in one["questions"]:
        holding = [i for i, line in enumerate(one["lines"]) if asked[q["id"]] in line]
        assert holding == ([] if q["target"] is None else [q["target"]]), q
    if kind == "sequence":
        held = sorted(re.search(r"request=r(\d+)", line)[1] for line in one["lines"] if "request=" in line)
        assert all(held[0] < asked[q["id"]][1:] < held[-1] for q in one["questions"] if q["target"] is None), "a gap"
assert ids.verdict(360 * 34 // 37, 360) == "as recorded"
assert ids.verdict(180, 360) == "worse than recorded" and ids.verdict(358, 360) == "better than recorded"
print("ok")
