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
        for render in ("full", "last", "lines"):
            rows = ids.rendered(one, render)
            assert [i for i, r in enumerate(rows) if re.search(rf"request={asked}\b", r)] == [q["row"]], render
    # The fold's own rows no longer hold the id as asked: its `request=r` is cut at least.
    assert not any(q["instructions"].split()[-1][:-1] in ids.rendered(one, "cut")[q["row"]] for q in one["questions"])
    answers = {q["id"]: {"right": True, "segment": 0} for q in one["questions"]}
assert ids.verdict(360 * 34 // 37, 360) == "as recorded"
assert ids.verdict(180, 360) == "worse than recorded" and ids.verdict(358, 360) == "better than recorded"
print("ok")
