# ONE COLAB CELL. Base-tests-only oracle check. CPU is enough (choose Runtime > Change runtime type > CPU).
# Estimated run time: about 20 to 45 minutes for ~1,900 saved answers (an estimate, not timed).
# Resumable: every scored answer is appended to Drive at once, so a disconnect loses nothing; just run the cell again.
#
# What it does: re-scores the SAVED answers (first attempts and resample attempts) with the same scoring code as the
# experiments, but records the base-test result and the extended-test result separately. No model is run again.
# Output: /content/drive/MyDrive/green_llm/oracle_check.csv
#   columns: benchmark, model, precision, task_id, policy, attempt, logged_passed, base_pass, plus_pass
# Upload that CSV to the chat afterwards.

import os, sys, json, shutil, subprocess, time
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'evalplus'], check=True)
from google.colab import drive
drive.mount('/content/drive')
G = '/content/drive/MyDrive/green_llm'
for f in ('exp.py', 'exp_mbpp.py'):
    shutil.copy(f'{G}/{f}', f'/content/{f}')
sys.path.insert(0, '/content')
import pandas as pd
import evalplus.evaluate as ev
import exp, exp_mbpp

OUT = f'{G}/oracle_check.csv'
KEEP = {'first', 'resample'}          # repair attempts are not needed for the cascade analysis
JOBS = [('humaneval', f'{G}/results_v3.csv.text.jsonl', exp),
        ('mbpp',      f'{G}/results_mbpp.csv.text.jsonl', exp_mbpp)]
COLS = ['benchmark', 'model', 'precision', 'task_id', 'policy', 'attempt', 'logged_passed', 'base_pass', 'plus_pass']

def score(bench, task_id, text):
    if bench == 'humaneval':
        P = exp.load(); t = P[task_id]
        r = ev.check_correctness('humaneval', 0, t, exp._solution(t, text), exp._GT[task_id])
    else:
        P = exp_mbpp.load(); t = P[task_id]
        r = ev.check_correctness('mbpp', 0, t, exp._code(text), exp_mbpp._GT[task_id])
    (bs, _), (ps, _) = r['base'], r['plus']
    return int(bs == 'pass'), int(ps == 'pass')

key = lambda r: (r['benchmark'], r['model'], r['precision'], r['task_id'], r['policy'], int(r['attempt']))
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT)
    done = {key(r) for r in d0.to_dict('records')}
new = not os.path.exists(OUT)
fh = open(OUT, 'a');
if new: fh.write(','.join(COLS) + '\n'); fh.flush()

t0 = time.time(); n = 0
for bench, path, mod in JOBS:
    rows = {}
    for line in open(path):                       # keep the last copy of any duplicated attempt
        r = json.loads(line); r['benchmark'] = bench
        if r['policy'] in KEEP: rows[key(r)] = r
    todo = [r for k, r in rows.items() if k not in done]
    print(f'{bench}: {len(rows)} answers, {len(todo)} still to score', flush=True)
    for r in todo:
        b, p = score(bench, r['task_id'], r['text'])
        fh.write(','.join(str(v) for v in [bench, r['model'], r['precision'], r['task_id'], r['policy'],
                                            int(r['attempt']), int(r['passed']), b, p]) + '\n'); fh.flush()
        n += 1
        if n % 50 == 0: print(f'  {n} scored, {time.time()-t0:.0f} s', flush=True)
fh.close()

d = pd.read_csv(OUT)
d['full'] = (d.base_pass & d.plus_pass).astype(int)
print('\nrows:', len(d), '| mismatch between logged result and re-score:', int((d.full != d.logged_passed).sum()))
f = d[d.policy == 'first']
print('\nFirst attempts, by model: share passing base tests / full tests / base-pass-but-fail-extended')
print(f.groupby(['benchmark', 'model']).agg(base=('base_pass', 'mean'), full=('full', 'mean'),
      false_accept=('base_pass', lambda s: int(((s == 1) & (f.loc[s.index, 'plus_pass'] == 0)).sum()))).round(3))
print('\nDone. Upload oracle_check.csv from the green_llm folder in Google Drive.')
