"""Step 2 driver: energy of retries vs self-repair on HumanEval+ (resumable)."""
import os, re, csv, time, json
import pandas as pd
from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash
import evalplus.evaluate as ev

# ------------------------- scoring + feedback -------------------------
_P = _GT = None
def load():
    global _P, _GT
    if _P is None:
        _P = get_human_eval_plus()
        _GT = ev.get_groundtruth(_P, get_human_eval_plus_hash(), [])
    return _P

def _code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    if m: return m.group(1)
    return text.split("```")[0]          # continuation after a prefilled fence ends at the closing fence

def _solution(t, text):
    code = _code(text)
    if re.search(rf"def\s+{re.escape(t['entry_point'])}\s*\(", code):
        return t["prompt"] + "\n" + code    # full prompt keeps imports AND helper functions; model's def overrides the stub
    return t["prompt"] + code

def evaluate(task_id, text):
    """Returns (passed, feedback). Feedback shows only BASE-test info; plus-only failures get a generic hint."""
    P = load(); t = P[task_id]
    r = ev.check_correctness("humaneval", 0, t, _solution(t, text), _GT[task_id])
    (bs, bd), (ps, pd_) = r["base"], r["plus"]
    if bs == "pass" and ps == "pass":
        return True, ""
    if bs != "pass":
        if bd and 0 in bd:
            i = bd.index(0)
            inp = repr(t["base_input"][i])[:300]; exp = repr(_GT[task_id]["base"][i])[:300]
            return False, f"Your code gave a wrong answer for input {inp}. The expected output is {exp}."
        return False, "Your code failed the tests (it may have crashed, timed out, or not defined the function)."
    return False, "Your code passes the basic tests but fails on additional edge cases."

# ------------------------- prompts -------------------------
def first_prompt(t):
    return ("Please provide a self-contained Python script that solves the following problem in a markdown code block:\n"
            "```python\n" + t["prompt"].strip() + "\n```")
REPAIR_TAIL = "\n\nFix the function. Return only the complete corrected function in a code block."

# ------------------------- driver -------------------------
EXCLUDE = {"HumanEval/32"}   # reference solution fails in our environment (disclose in paper)
COLS = ["model", "precision", "task_id", "policy", "attempt", "energy_j", "seconds",
        "in_tokens", "out_tokens", "passed"]

def run_config(gen, model, precision, out_csv, limit=164, max_k=3):
    """gen.generate(messages, sample, seed) -> dict(text, energy_j, seconds, in_tokens, out_tokens)."""
    P = load(); ids = [i for i in P if i not in EXCLUDE][:limit]   # 163 tasks max
    done_file = out_csv + f".done.{model.split('/')[-1]}.{precision}"
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()
    if os.path.exists(out_csv):  # drop rows of tasks that were interrupted mid-way
        d = pd.read_csv(out_csv)
        mine = (d.model == model) & (d.precision == precision)
        d = d[~mine | d.task_id.isin(done)]
        d.to_csv(out_csv, index=False)
    new = not os.path.exists(out_csv)
    f = open(out_csv, "a", newline=""); w = csv.writer(f)
    if new: w.writerow(COLS)

    tf = open(out_csv + ".text.jsonl", "a")
    def log(tid, policy, att, r, ok):
        w.writerow([model, precision, tid, policy, att, round(r["energy_j"], 3), round(r["seconds"], 3),
                    r["in_tokens"], r["out_tokens"], int(ok)]); f.flush()
        tf.write(json.dumps(dict(model=model, precision=precision, task_id=tid, policy=policy, attempt=att,
                                 passed=int(ok), text=r["text"])) + "\n"); tf.flush()
    fenced = lambda text: "```python\n" + _code(text).strip() + "\n```"

    for n, tid in enumerate(ids):
        if tid in done: continue
        t = P[tid]; msgs0 = [{"role": "user", "content": first_prompt(t)}]
        r1 = gen.generate(msgs0, sample=False, seed=n)
        ok1, fb = evaluate(tid, r1["text"]); log(tid, "first", 1, r1, ok1)
        if not ok1:
            # branch A: blind resampling (fresh prompt, sampled)
            for a in range(2, max_k + 1):
                r = gen.generate(msgs0, sample=True, seed=n * 10 + a)
                ok, _ = evaluate(tid, r["text"]); log(tid, "resample", a, r, ok)
                if ok: break
            # branch B: test-feedback repair (conversation grows)
            msgs = msgs0 + [{"role": "assistant", "content": fenced(r1["text"])},
                            {"role": "user", "content": fb + REPAIR_TAIL}]
            for a in range(2, max_k + 1):
                r = gen.generate(msgs, sample=False, seed=n)
                ok, fb2 = evaluate(tid, r["text"]); log(tid, "repair", a, r, ok)
                if ok: break
                msgs += [{"role": "assistant", "content": fenced(r["text"])}, {"role": "user", "content": fb2 + REPAIR_TAIL}]
        open(done_file, "a").write(tid + "\n")
    f.close(); tf.close()

# ------------------------- real GPU generator (Colab) -------------------------
class HFGenerator:
    def __init__(self, name, precision="fp16", max_new_tokens=384, idle_seconds=20):
        import torch, pynvml
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.nv = torch, pynvml
        pynvml.nvmlInit(); self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = dict(device_map="cuda")
        if precision == "int4":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
        self.max_new = max_new_tokens
        self.add_special = "deepseek" not in name.lower()
        self.model.generate(**self.tok("def f():", return_tensors="pt").to("cuda"), max_new_tokens=8)  # warm-up
        e0, t0 = self._mj(), time.time(); time.sleep(idle_seconds)
        self.idle_w = (self._mj() - e0) / 1000 / (time.time() - t0)
        print(f"idle power with model loaded: {self.idle_w:.1f} W")

    def _mj(self): return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)

    def generate(self, messages, sample, seed):
        torch = self.torch
        chat = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "```python\n"
        inp = self.tok(chat, return_tensors="pt", add_special_tokens=self.add_special).to("cuda")
        kw = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=0) if sample else dict(do_sample=False)
        torch.manual_seed(seed); torch.cuda.synchronize()
        e0, t0 = self._mj(), time.time()
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, repetition_penalty=1.0,
                                     stop_strings=["```"], tokenizer=self.tok, **kw)
        torch.cuda.synchronize(); dt = time.time() - t0
        gross = (self._mj() - e0) / 1000
        gen = out[0][inp["input_ids"].shape[1]:]
        return dict(text=self.tok.decode(gen, skip_special_tokens=True), seconds=dt,
                    energy_j=max(0.0, gross - self.idle_w * dt),
                    in_tokens=int(inp["input_ids"].shape[1]), out_tokens=int(len(gen)))
