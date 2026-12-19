"""Gross versus net energy analysis of retry and cascade policies (CPU only).

Usage:
    python code/gross_energy_analysis.py data/results_v3.csv data/results_mbpp.csv data/results_idle.csv results/gross

Gross energy of an attempt = net energy (energy_j, already net of idle power) + idle power x duration.
Idle power per model is the mean of the 'idle_before' windows in results_idle.csv. A model without an idle
measurement (DeepSeek-Coder-1.3B) gets the mean of the measured models.

Writes: gross_vs_net_models.csv, gross_vs_net_pairs.csv, gross_vs_net_chains.csv, failure_dependence.csv
"""
import sys, os, itertools
import numpy as np
import pandas as pd

SHORT = {'Qwen/Qwen2.5-Coder-0.5B-Instruct': 'Q0.5', 'Qwen/Qwen2.5-Coder-1.5B-Instruct': 'Q1.5',
         'Qwen/Qwen2.5-Coder-3B-Instruct': 'Q3', 'deepseek-ai/deepseek-coder-1.3b-instruct': 'DS'}


def load(path, idle_w):
    d = pd.read_csv(path)
    d = d.drop_duplicates(['model', 'precision', 'task_id', 'policy', 'attempt'], keep='last')
    d['m'] = d.model.map(SHORT)
    d['gross'] = d.energy_j + d.m.map(idle_w) * d.seconds
    return d


def first(d):
    return {m: g.set_index('task_id') for m, g in d[d.policy == 'first'].groupby('m')}


def chain(F, col, ch):
    E = S = 0
    for t in F[ch[0]].index:
        for k in ch:
            E += F[k].loc[t, col]
            if F[k].loc[t, 'passed'] == 1:
                S += 1
                break
    return E / 1000, S


def retry(d, col, m, attempts=3):
    g = d[(d.m == m) & (d.policy.isin(['first', 'resample'])) & (d.attempt <= attempts)]
    return g[col].sum() / 1000, int(g.groupby('task_id').passed.max().sum())


def main(he_csv, mb_csv, idle_csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    idle = pd.read_csv(idle_csv)
    idle['m'] = idle.model.map(SHORT)
    iw = idle[idle.phase == 'idle_before'].groupby('m').watts.mean().to_dict()
    iw['DS'] = float(np.mean(list(iw.values())))
    print('idle power (W):', {k: round(v, 2) for k, v in iw.items()})
    data = {'HumanEval+': load(he_csv, iw), 'MBPP+': load(mb_csv, iw)}

    rows_m, rows_p, rows_c, rows_f = [], [], [], []
    for bench, d in data.items():
        F = first(d)
        ms = list(F)
        for m in ms:
            g = F[m]; S = int(g.passed.sum())
            rows_m.append(dict(benchmark=bench, model=m, solved=S, idle_w=round(iw[m], 2),
                               net_kJ=g.energy_j.sum() / 1000, gross_kJ=g.gross.sum() / 1000,
                               jpp_net=g.energy_j.sum() / S, jpp_gross=g.gross.sum() / S,
                               idle_share=1 - g.energy_j.sum() / g.gross.sum()))
        # pairwise cascades S -> L against L alone
        for S_, L_ in itertools.permutations(ms, 2):
            row = dict(benchmark=bench, small=S_, large=L_)
            for col, lab in (('energy_j', 'net'), ('gross', 'gross')):
                casc, _ = chain(F, col, (S_, L_))
                alone = F[L_][col].sum() / 1000
                row['delta_' + lab + '_pct'] = 100 * (casc / alone - 1)
            rows_p.append(row)
        # all ordered chains and the 3B baselines
        for r in range(1, len(ms) + 1):
            for ch in itertools.permutations(ms, r):
                row = dict(benchmark=bench, policy='>'.join(ch))
                for col, lab in (('energy_j', 'net'), ('gross', 'gross')):
                    E, S = chain(F, col, ch)
                    row[lab + '_kJ'] = E; row['solved'] = S
                rows_c.append(row)
        for m in ms:
            row = dict(benchmark=bench, policy=m + ' x3 attempts')
            for col, lab in (('energy_j', 'net'), ('gross', 'gross')):
                E, S = retry(d, col, m); row[lab + '_kJ'] = E; row['solved'] = S
            rows_c.append(row)
        # failure dependence
        for a, b in itertools.combinations(ms, 2):
            x = F[a].passed.values; y = F[b].loc[F[a].index, 'passed'].values
            rows_f.append(dict(benchmark=bench, model_a=a, model_b=b, phi=np.corrcoef(x, y)[0, 1],
                               p_b=y.mean(), p_b_given_a_fails=y[x == 0].mean(),
                               p_a=x.mean(), p_a_given_b_fails=x[y == 0].mean()))
    for name, rows in (('gross_vs_net_models', rows_m), ('gross_vs_net_pairs', rows_p),
                       ('gross_vs_net_chains', rows_c), ('failure_dependence', rows_f)):
        df = pd.DataFrame(rows); df.to_csv(os.path.join(outdir, name + '.csv'), index=False)
        print('\n==', name); print(df.round(3).to_string(index=False) if len(df) < 40 else df.head(12).round(3).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:5])
