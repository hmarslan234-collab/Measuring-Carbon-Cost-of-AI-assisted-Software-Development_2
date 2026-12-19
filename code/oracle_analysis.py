"""Replay retry and cascade policies under two stopping rules, using re-scored answers.

Usage:
    python code/oracle_analysis.py data/results_v3.csv data/results_mbpp.csv data/results_idle.csv data/oracle_check.csv results/oracle

Rules: 'full' stops when an answer passes base and plus tests; 'base' stops when it passes the base tests.
An answer counts as solved only if it passes the plus tests. Gross = net + idle power x seconds.
Writes: oracle_rescored_policies.csv (single, retry3 and every ordered chain, per benchmark and rule),
        oracle_false_accepts.csv (first attempts that pass base tests but fail plus tests).
"""
import sys, os, itertools
import numpy as np, pandas as pd
SH = {'Qwen/Qwen2.5-Coder-0.5B-Instruct': 'Q0.5', 'Qwen/Qwen2.5-Coder-1.5B-Instruct': 'Q1.5',
      'Qwen/Qwen2.5-Coder-3B-Instruct': 'Q3', 'deepseek-ai/deepseek-coder-1.3b-instruct': 'DS'}

def sim(mg, steps, rule):
    A = {k: g.set_index('task_id') for k, g in mg.groupby(['m', 'attempt'])}
    net = gross = S = 0
    for t in A[(steps[0][0], 1)].index:
        last = None
        for k in steps:
            if t not in A[k].index: break      # no attempt logged: an earlier attempt passed the logged oracle
            r = A[k].loc[t]; net += r.energy_j; gross += r.gross; last = r
            if r.base_pass == 1 and (rule == 'base' or r.plus_pass == 1): break
        S += int(last.plus_pass == 1)
    return net / 1000, gross / 1000, S

def main(he, mb, idle_csv, oc, outdir):
    os.makedirs(outdir, exist_ok=True)
    o = pd.read_csv(oc); o['m'] = o.model.map(SH)
    idle = pd.read_csv(idle_csv); idle['m'] = idle.model.map(SH)
    iw = idle[idle.phase == 'idle_before'].groupby('m').watts.mean().to_dict(); iw['DS'] = float(np.mean(list(iw.values())))
    print('attempts re-scored:', len(o), '| differ from logged outcome:', int((o.logged_passed != o.plus_pass).sum()))
    out, fa = [], []
    for b, f, ob in (('HE+', he, 'humaneval'), ('MBPP+', mb, 'mbpp')):
        d = pd.read_csv(f).drop_duplicates(['model', 'precision', 'task_id', 'policy', 'attempt'], keep='last')
        d['m'] = d.model.map(SH); d = d[d.policy.isin(['first', 'resample'])]
        d['gross'] = d.energy_j + d.m.map(iw) * d.seconds
        q = o[o.benchmark == ob][['m', 'task_id', 'policy', 'attempt', 'base_pass', 'plus_pass']]
        mg = d.merge(q, on=['m', 'task_id', 'policy', 'attempt'], how='left'); assert mg.base_pass.notna().all()
        ms = [m for m in ['Q0.5', 'DS', 'Q1.5', 'Q3'] if m in set(mg.m)]
        for m in ms:
            f1 = mg[(mg.m == m) & (mg.attempt == 1)]
            fa.append(dict(benchmark=b, model=m, base_accepts=int(f1.base_pass.sum()), plus_passes=int(f1.plus_pass.sum()),
                           false_accepts=int(((f1.base_pass == 1) & (f1.plus_pass == 0)).sum())))
        for rule in ('full', 'base'):
            for m in ms:
                for kind, st in (('single', [(m, 1)]), ('retry3', [(m, 1), (m, 2), (m, 3)])):
                    n, g, s = sim(mg, st, rule); out.append(dict(b=b, rule=rule, kind=kind, name=m, net=n, gross=g, solved=s))
            for r in range(2, len(ms) + 1):
                for ch in itertools.permutations(ms, r):
                    n, g, s = sim(mg, [(m, 1) for m in ch], rule); out.append(dict(b=b, rule=rule, kind='chain', name='>'.join(ch), net=n, gross=g, solved=s))
    R = pd.DataFrame(out); R.to_csv(os.path.join(outdir, 'oracle_rescored_policies.csv'), index=False)
    F = pd.DataFrame(fa); F['false_accept_share_pct'] = 100 * F.false_accepts / F.base_accepts
    F.to_csv(os.path.join(outdir, 'oracle_false_accepts.csv'), index=False); print(F.round(1).to_string(index=False))

if __name__ == '__main__':
    main(*sys.argv[1:6])
