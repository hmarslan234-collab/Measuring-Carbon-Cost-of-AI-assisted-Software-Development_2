# Energy- and Carbon-Aware Optimization of Retry, Repair and Cascade Policies for LLM Code Generation

Repository: https://github.com/hmarslan234-collab/Measuring-Carbon-Cost-of-AI-assisted-Software-Development_2

Replication package for the manuscript *"Energy- and Carbon-Aware Optimization of Retry, Repair and Cascade Policies for LLM Code Generation: A Measurement-Based Study"* (Hafiz Arslan Ramzan, Sadia Ramzan, Shokhjakhon Abdufattokhov), prepared for *Sustainable Computing: Informatics and Systems*.

The study measures the GPU energy of locally run code-generation models (Qwen2.5-Coder 0.5B, 1.5B, 3B; DeepSeek-Coder 1.3B) on HumanEval+ (163 tasks) and a seeded 150-task MBPP+ subset (Qwen models only). It compares four ways to obtain a correct answer: a single attempt, blind retries (resample), test-feedback repair, and cascades that escalate from a small to a larger model. It formulates the choice as an energy- and carbon-minimization problem with a test oracle and derives:

- **joules per passing solution (JPP)** and the **retry tax**;
- an **exact condition for when a two-stage cascade saves energy** (`p_S * E_L(S) > E_S`, with the simple approximation `p_S > E_S / E_L`) and its **carbon-aware form** for stages on different grids;
- an **ordering rule** (order stages by increasing JPP) whose regret is measured against exhaustive search;
- a **marginal energy price** per additional solved task, taken from the lower convex hull of the Pareto frontier.

## Main results (net of idle power; see `results/paper_numbers_journal.json`)
- A passing solution costs 110 to 424 J on the models tested.
- A retried solution costs 3.6 to 10.3 times a first-attempt solution; test-feedback repair added 5 solved tasks in 7 model-benchmark runs.
- Exhaustive search over all ordered chains (64 on HumanEval+, 15 on MBPP+): the best HumanEval+ chain (0.5B, DeepSeek, 3B, then 1.5B) solves 145 of 163 tasks for 52.1 kJ, which is 34% less than the 3B model with three attempts (79.5 kJ, 140 solved) and 6% less than the 3B model alone (55.5 kJ, 131 solved).
- A cross-validated design solved 86.9% of held-out HumanEval+ tasks with 42% less energy than the 3B model with retries.
- The ordering rule is optimal in 11 of 15 model subsets, with regret of at most 6.4%.
- Repeat measurements: 0.6% to 3.1% variation in total energy; per-task median variation 5% to 6%.

## Gross-energy accounting (idle power charged to every request)
All main results use net energy (NVML counter minus idle power times duration). `code/gross_energy_analysis.py` re-evaluates them with **gross energy** (net energy plus idle power times duration, idle power from `data/results_idle.csv`; DeepSeek-Coder-1.3B has no idle measurement and takes the mean of the three Qwen values, 29.0 W). The idle floor is 42% to 73% of gross single-shot energy. Conclusions:
- The saving of the best cascade over retrying the 3B model holds under both conventions: 34% net and 20% gross on HumanEval+; 50% net and 42% gross on MBPP+.
- The advantage over the 3B model alone does **not** hold under gross accounting: the best HumanEval+ chain costs 14% more (122.5 vs 107.3 kJ) and the best MBPP+ chain 3% more (65.6 vs 64.0 kJ).
- Of the nine pairwise cascades, five save energy net (11% to 24%) but only one (1.5B to 3B on MBPP+, -12%) clearly saves gross; the others are at break-even or cost more.
- The best HumanEval+ chain is the same under both conventions. The ordering rule is optimal in 11 of 15 subsets under both, with gross regret of at most 5.3%.
- Failures of different models are positively correlated (phi 0.32 to 0.49 on HumanEval+, 0.55 to 0.71 on MBPP+), so escalation recovers fewer tasks than independence would suggest.

## Stopping-oracle check (weaker tests)
The stopping oracle in the main results is the full EvalPlus suite (base plus extended tests). `code/oracle_check_colab.py` re-scored all 1,906 saved answers with the base and extended results kept separate (`data/oracle_check.csv`), and `code/oracle_analysis.py` replays retries and every ordered cascade with a stopping rule that accepts an answer once it passes the base tests (an answer counts as solved only if it also passes the extended tests). Conclusions:
- Re-scoring reproduces the logged outcome for 1,890 of 1,906 attempts (99.2%); 14 of the 16 differences are answers that failed in the original run and pass now (nine on `HumanEval/15`).
- Base tests alone accept wrong answers: 4.9% to 7.2% of base-passing first attempts fail the extended tests on HumanEval+, and 13.9% to 18.9% on MBPP+.
- The saving over retrying the 3B model holds: -34% (full suite) and -36% (base tests only) net on HumanEval+; -49% and -48% on MBPP+; gross savings 19% (both rules) and 38% / 35%.
- The cost is correctness: the best chains solve 140 instead of 145 tasks on HumanEval+ and 98 instead of 105 on MBPP+. The best chain itself changes under the base rule.
Outputs: `results/oracle/oracle_rescored_policies.csv` (single, three-attempt and every chain, per benchmark and rule, with net and gross energy and solved counts) and `results/oracle/oracle_false_accepts.csv`.

## Layout
```
code/exp.py                       driver: prompts, HumanEval+ scoring (EvalPlus), policies, NVML energy measurement
code/exp_mbpp.py                  MBPP+ runner (seeded 150-task subset; Mbpp/255 excluded)
code/run_model.py                 run one model on HumanEval+ (resumable)
code/run_mbpp.py                  run one model on MBPP+ (resumable)
code/run_noise_study.py           repeatability of energy readings
code/run_idle_study.py            idle power before/after generation, temperature, clocks
code/analyze_v3.py                JPP, retry tax, cascades, bootstrap intervals, tables
code/extended_analysis.py         energy model, exact break-even condition for all pairs, carbon on three grids, McNemar tests
code/idle_sensitivity.py          robustness of conclusions to idle-power error
code/optimal_cascade.py           exhaustive search, Pareto frontier, ordering-rule check, cross-validated design, carbon placement scenarios
code/gross_energy_analysis.py     net versus gross energy, pairwise and chain verdicts, failure dependence (CPU only)
code/oracle_check_colab.py        re-scores saved answers with base tests and extended tests separately (Colab cell, CPU only)
code/oracle_analysis.py           replays retries and cascades under a full-suite versus base-tests-only stopping rule (CPU only)
code/cascade_analysis.py          cascade vs 3B alone / with retries (HumanEval+)
code/repair_identical_check.py    share of repair attempts that returned unchanged code
code/make_figures.py              pipeline schematic and earlier figures
code/make_figures_journal.py      journal figures (JPP by policy, break-even map, energy-accuracy frontier)
data/                             raw logs (see below)
results/paper_numbers_journal.json   aggregate numbers behind the tables and figures
results/gross/                    output of gross_energy_analysis.py
results/oracle/                   output of oracle_analysis.py
figures/, figures/journal/        figures (PNG and PDF)
notebooks/reproduce_on_colab.ipynb   Colab notebook
```

## Data (`data/`)
| File | Content |
|---|---|
| `results_v3.csv` | one row per generation attempt on HumanEval+: `model, precision, task_id, policy, attempt, energy_j, seconds, in_tokens, out_tokens, passed` |
| `results_mbpp.csv` | same columns for the MBPP+ subset |
| `results_v3.csv.text.jsonl`, `results_mbpp.csv.text.jsonl` | the generated answer for every row (`model, precision, task_id, policy, attempt, passed, text`) |
| `results_idle.csv` | idle power windows: `model, session, phase, window, watts, temp_c, sm_mhz, pstate` |
| `results_noise.csv` | repeatability study (four greedy repeats of 30 HumanEval+ tasks) |
| `oracle_check.csv` | output of `code/oracle_check_colab.py`: `benchmark, model, precision, task_id, policy, attempt, logged_passed, base_pass, plus_pass` for each saved answer (first attempts, and resamples where the first attempt failed) |

`policy` is `first`, `resample` or `repair`. `energy_j` is net of idle power; gross energy is `energy_j` plus idle power times `seconds`.

## Reproducing
Requirements: an NVIDIA GPU with an NVML energy counter (the paper used a Tesla T4 on free Colab), Python 3.10+. `pip install -r requirements.txt`.
```bash
python code/run_model.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --out data/results_v3.csv      # repeat for 1.5B, 3B, deepseek-ai/deepseek-coder-1.3b-instruct
python code/run_mbpp.py  --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out data/results_mbpp.csv   # repeat for 0.5B, 3B
python code/run_noise_study.py --models Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-3B-Instruct --out data/results_noise.csv
python code/run_idle_study.py  --models Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-3B-Instruct --out data/results_idle.csv
python code/analyze_v3.py data/results_v3.csv results/he            # tables, JPP, cascades
python code/extended_analysis.py data/results_v3.csv results/he     # energy model, break-even, carbon, exact tests
python code/idle_sensitivity.py data/results_v3.csv                 # robustness to idle-power error
python code/optimal_cascade.py data/results_v3.csv                  # Pareto frontier, ordering rule, cross-validated design
python code/optimal_cascade.py data/results_mbpp.csv
python code/gross_energy_analysis.py data/results_v3.csv data/results_mbpp.csv data/results_idle.csv results/gross
python code/oracle_analysis.py data/results_v3.csv data/results_mbpp.csv data/results_idle.csv data/oracle_check.csv results/oracle
python code/make_figures_journal.py
```
The analysis scripts need only the logs in `data/` and a CPU. Runs are resumable. On free Colab, copy the scripts to Google Drive once and use `drive.flush_and_unmount()` before disconnecting, so the last rows are written.

## Method notes
- **Energy**: NVML cumulative GPU energy counter around the generation call, minus idle power (measured for 20 s after loading the model) times the request duration. CPU and memory energy are not measured. Net energy of an attempt changes by minus delta times duration if the true idle power differs by delta watts; `idle_sensitivity.py` quantifies the effect and `gross_energy_analysis.py` gives the opposite convention, in which idle power is charged in full.
- **Benchmarks**: HumanEval+ and MBPP+ (EvalPlus), correct only if base and extended tests pass. `HumanEval/32` and `Mbpp/255` are excluded because their own reference solutions fail the scorer.
- **Stopping oracle**: the main results stop as soon as an attempt passes the full EvalPlus suite. A developer would usually own only tests like the base ones, so the section above replays the policies with a base-tests-only rule; the solved shares in the main tables are upper bounds on what a weaker oracle delivers.
- **Prompt**: standard EvalPlus instruction; the assistant turn is pre-filled with a code fence and stops at the closing fence.
- **Policies**: attempt 1 greedy. *Resample*: up to two sampled attempts (T=0.6, top-p=0.95, one seed per task). *Repair*: up to two greedy attempts after the failed code and the first failing base test (input and expected output) are shown. *Cascade*: computed offline from single-shot logs of the models.
- **Output limit**: HumanEval+ ran first with 384 tokens; attempts of tasks that reached it were re-run with 768 (decoding is seeded, so other tasks are identical). `run_model.py` defaults to 768.
- **Uncertainty**: 95% bootstrap intervals over tasks; exact McNemar tests (not corrected for multiple comparisons). Each task was run once per policy; run-to-run noise is measured separately in the repeatability study.
- **Carbon**: emissions = energy x PUE x grid intensity. The paper uses 458 gCO2e/kWh (Ember, Global Electricity Review 2026, global average 2025) and PUE 1.09 (Google, 2025 fleet-wide average); EU 170 and India 695 gCO2/kWh (IEA, Electricity 2026) are used for sensitivity.

## Limitations
Models up to 3B parameters from two families, two Python benchmarks of short functions, a 150-task MBPP+ subset without DeepSeek-Coder, one shared cloud GPU, GPU-only energy, a single resampling seed, minimal repair feedback, an idle-power convention that decides some verdicts (see above), cascades that assume a test oracle (checked with a weaker one, see above), and idle power for DeepSeek-Coder-1.3B that is assumed, not measured. See the manuscript's threats-to-validity section.

## AI assistance
An AI assistant (Claude, Anthropic) helped design the protocol and write and revise the code and the manuscript; the authors reviewed the output and re-ran and verified the code and results. See the manuscript's declaration of generative AI use.

## Archive
A tagged release of this repository is archived on Zenodo (DOI to be added after the release is created); cite that DOI for the data and code.

## License
MIT (see `LICENSE`). Set the copyright line to: `Copyright (c) 2026 Hafiz Arslan Ramzan, Sadia Ramzan, Shokhjakhon Abdufattokhov`.
