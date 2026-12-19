"""MBPP+ runner (seeded 150-task subset) with the same policies, logging and energy measurement as exp.py."""
import os, re, csv, json, random
import pandas as pd
import evalplus.evaluate as ev
from evalplus.data import get_mbpp_plus, get_mbpp_plus_hash
import exp                                   # reuses HFGenerator, _code, REPAIR_TAIL, COLS

EXCLUDE = {"Mbpp/255"}                        # its own reference solution fails the scorer
_P = _GT = None

def load():
    global _P, _GT
    if _P is None:
        _P = get_mbpp_plus()
        _GT = ev.get_groundtruth(_P, get_mbpp_plus_hash(), ev.MBPP_OUTPUT_NOT_NONE_TASKS)
    return _P

def subset(n=150, seed=0):
    P = load(); num = lambda s: int(s.split("/")[1])
    ids = sorted([i for i in P if i not in EXCLUDE], key=num)
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))), key=num)

def first_prompt(t):
    return ("Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
            "```python\n" + t["prompt"].strip() + "\n```")

def evaluate(task_id, text):
    P = load(); t = P[task_id]
    r = ev.check_correctness("mbpp", 0, t, exp._code(text), _GT[task_id])
    (bs, bd), (ps, _) = r["base"], r["plus"]
    if bs == "pass" and ps == "pass": return True, ""
    if bs != "pass":
        if bd and 0 in bd:
            i = bd.index(0)
            inp = repr(t["base_input"][i])[:300]; expo = repr(_GT[task_id]["base"][i])[:300]
            return False, f"Your code gave a wrong answer for input {inp}. The expected output is {expo}."
        return False, "Your code failed the tests (it may have crashed, timed out, or not defined the function)."
    return False, "Your code passes the basic tests but fails on additional edge cases."

def run_config(gen, model, precision, out_csv, limit=150, max_k=3):
    P = load(); ids = subset(limit)
    done_file = out_csv + f".done.{model.split('/')[-1]}.{precision}"
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()
    if os.path.exists(out_csv):
        d = pd.read_csv(out_csv); mine = (d.model == model) & (d.precision == precision)
        d[~mine | d.task_id.isin(done)].to_csv(out_csv, index=False)
    new = not os.path.exists(out_csv)
    f = open(out_csv, "a", newline=""); w = csv.writer(f)
    if new: w.writerow(exp.COLS)
    tf = open(out_csv + ".text.jsonl", "a")
    def log(tid, policy, att, r, ok):
        w.writerow([model, precision, tid, policy, att, round(r["energy_j"], 3), round(r["seconds"], 3),
                    r["in_tokens"], r["out_tokens"], int(ok)]); f.flush()
        tf.write(json.dumps(dict(model=model, precision=precision, task_id=tid, policy=policy, attempt=att,
                                 passed=int(ok), text=r["text"])) + "\n"); tf.flush()
    fenced = lambda text: "```python\n" + exp._code(text).strip() + "\n```"
    for n, tid in enumerate(ids):
        if tid in done: continue
        t = P[tid]; msgs0 = [{"role": "user", "content": first_prompt(t)}]
        r1 = gen.generate(msgs0, sample=False, seed=n)
        ok1, fb = evaluate(tid, r1["text"]); log(tid, "first", 1, r1, ok1)
        if not ok1:
            for a in range(2, max_k + 1):                                   # blind resampling
                r = gen.generate(msgs0, sample=True, seed=n * 10 + a)
                ok, _ = evaluate(tid, r["text"]); log(tid, "resample", a, r, ok)
                if ok: break
            msgs = msgs0 + [{"role": "assistant", "content": fenced(r1["text"])},
                            {"role": "user", "content": fb + exp.REPAIR_TAIL}]
            for a in range(2, max_k + 1):                                   # test-feedback repair
                r = gen.generate(msgs, sample=False, seed=n)
                ok, fb2 = evaluate(tid, r["text"]); log(tid, "repair", a, r, ok)
                if ok: break
                msgs += [{"role": "assistant", "content": fenced(r["text"])}, {"role": "user", "content": fb2 + exp.REPAIR_TAIL}]
        open(done_file, "a").write(tid + "\n")
    f.close(); tf.close()
