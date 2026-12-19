"""Share of repair attempts that returned exactly the code of the failed first attempt.
Usage: python code/repair_identical_check.py data/results_v3.csv.text.jsonl"""
import sys, json, pandas as pd
L = pd.DataFrame([json.loads(l) for l in open(sys.argv[1])]).drop_duplicates(
    ["model", "precision", "task_id", "policy", "attempt"], keep="last")
L["code"] = L.text.map(lambda t: t.split("```")[0].strip())
for nm, g in L.groupby("model"):
    first = g[g.policy == "first"].set_index("task_id").code
    rep = g[g.policy == "repair"]
    share = rep.apply(lambda r: r.code == first[r.task_id], axis=1).mean()
    print(f"{nm}: {100 * share:.0f}% of repair attempts identical to the first attempt")
