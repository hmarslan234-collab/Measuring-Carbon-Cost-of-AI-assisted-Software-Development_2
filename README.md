# Measuring the Carbon Cost of AI-Assisted Software Development

Repository: https://github.com/hmarslan234-collab/Measuring-Carbon-Cost-of-AI-assisted-Software-Development_2

Replication package for the manuscript *"Measuring the Carbon Cost of AI-Assisted Software Development: An Empirical Study of LLM Code Generation Tools"*.

The study measures the GPU energy of locally run code-generation models (Qwen2.5-Coder 0.5B, 1.5B, 3B; DeepSeek-Coder 1.3B) on HumanEval+ (163 tasks) and a seeded 150-task MBPP+ subset, and compares four ways to obtain a correct answer: a single attempt, blind retries (resample), test-feedback repair, and cascades that escalate from a small to a larger model. It introduces **joules per passing solution (JPP)**, the **retry tax**, and an **exact condition for when a cascade saves energy**: the small model's pass rate must exceed its energy divided by the large model's energy on the tasks the small model solves.

## Main results (see `results/paper_numbers_journal.json`)
- The choice among retries, repair, and cascades is formulated as an energy- and carbon-minimization problem; `code/optimal_cascade.py` runs exhaustive search over all ordered cascades, tests the JPP ordering rule, and cross-validates the design.
- A passing solution costs 110 to 424 J on the models tested.
- A retried solution costs 3.6 to 10.3 times a first-attempt solution; test-feedback repair added 5 solved tasks in 7 model-benchmark runs.
- Five of nine cascades saved 11% to 24% of the large model's energy; the simple rule predicted the sign in all nine.
- A four-model HumanEval+ cascade solved 145 of 163 tasks, 14 more than the 3B model alone, for the same total energy (55.4 kJ vs 55.5 kJ).
- Repeat measurements: 0.6% to 3.1% variation in total energy; per-task median variation 5% to 6%. An idle-power sensitivity analysis shows which verdicts are robust.

## Layout
```
code/exp.py                   driver: prompts, HumanEval+ scoring (EvalPlus), policies, NVML energy measurement
code/exp_mbpp.py              MBPP+ runner (seeded 150-task subset; Mbpp/255 excluded)
code/run_model.py             run one model on HumanEval+ (resumable)
code/run_mbpp.py              run one model on MBPP+ (resumable)
code/run_noise_study.py       repeatability of energy readings
code/run_idle_study.py        idle power before/after generation, temperature, clocks
code/analyze_v3.py            JPP, retry tax, cascades, bootstrap intervals, tables
code/extended_analysis.py     energy model, exact break-even condition for all pairs, carbon on three grids, McNemar tests
code/idle_sensitivity.py      robustness of conclusions to idle-power error
code/optimal_cascade.py      exhaustive search, Pareto frontier, ordering-rule check, cross-validated design, carbon placement scenarios
code/cascade_analysis.py      cascade vs 3B alone / with retries (HumanEval+)
code/repair_identical_check.py  share of repair attempts that returned unchanged code
code/make_figures.py          pipeline schematic and earlier figures
code/make_figures_journal.py  journal figures (JPP by policy, break-even map, energy-accuracy frontier)
data/                         raw logs go here (see data/README.md)
results/paper_numbers_journal.json   aggregate numbers behind the tables and figures
figures/, figures/journal/    figures (PNG and PDF)
notebooks/reproduce_on_colab.ipynb   Colab notebook
```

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
python code/make_figures_journal.py
```
Runs are resumable. On free Colab, copy the scripts to Google Drive once and use `drive.flush_and_unmount()` before disconnecting, so the last rows are written.

## Method notes
- **Energy**: NVML cumulative GPU energy counter around the generation call, minus idle power (measured for 20 s after loading the model) times the request duration. CPU and memory energy are not measured. Net energy of an attempt changes by -delta x duration if the true idle power differs by delta watts; `idle_sensitivity.py` quantifies the effect.
- **Benchmarks**: HumanEval+ and MBPP+ (EvalPlus), correct only if base and extended tests pass. `HumanEval/32` and `Mbpp/255` are excluded because their own reference solutions fail the scorer.
- **Prompt**: standard EvalPlus instruction; the assistant turn is pre-filled with a code fence and stops at the closing fence.
- **Policies**: attempt 1 greedy. *Resample*: up to two sampled attempts (T=0.6, top-p=0.95). *Repair*: up to two greedy attempts after the failed code and the first failing base test (input and expected output) are shown. *Cascade*: computed offline from single-shot logs of the models.
- **Output limit**: HumanEval+ ran first with 384 tokens; attempts of tasks that reached it were re-run with 768 (decoding is seeded, so other tasks are identical). `run_model.py` defaults to 768.
- **Uncertainty**: 95% bootstrap intervals over tasks; exact McNemar tests. Each task was run once per policy; run-to-run noise is measured separately in the repeatability study.
- **Carbon**: emissions = energy x PUE x grid intensity. The paper uses 458 gCO2e/kWh (Ember, Global Electricity Review 2026, global average 2025) and PUE 1.09 (Google, 2025 fleet-wide average); EU 170 and India 695 gCO2/kWh (IEA, Electricity 2026) are used for sensitivity.

## Limitations
Models up to 3B parameters from two families, two Python benchmarks of short functions, one shared cloud GPU, GPU-only energy, minimal repair feedback, and cascades that assume a test oracle. See the manuscript's threats-to-validity section.

## AI assistance
An AI assistant (Claude, Anthropic) helped design the protocol and write and revise the code and the manuscript; the harness was validated against reference solutions, published pass rates, and sampled power readings. See the manuscript's declaration.

## License
MIT (see `LICENSE`). Update the copyright line with the author names.
