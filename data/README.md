# Data

Copy the raw files produced by the experiments here (they are in your Google Drive folder `MyDrive/green_llm/`).

| File | Content |
|---|---|
| `results_v3.csv` | HumanEval+ attempts: `model, precision, task_id, policy, attempt, energy_j, seconds, in_tokens, out_tokens, passed` |
| `results_v3.csv.text.jsonl` | Generated text of every HumanEval+ attempt (same keys plus `text`) so results can be re-scored |
| `results_mbpp.csv`, `results_mbpp.csv.text.jsonl` | The same for the MBPP+ subset |
| `results_noise.csv` | Repeatability study: `model, session, rep, task_id, energy_j, seconds, out_tokens, idle_w` |
| `results_idle.csv` | Idle-power study: `model, session, phase, window, watts, temp_c, sm_mhz, pstate` |

Notes
- `policy`: `first` (greedy attempt 1), `resample` (sampled attempts 2-3 from the same prompt), `repair` (greedy attempts 2-3 after test feedback).
- `energy_j`: GPU energy of the generation step in joules, net of idle power.
- `passed`: 1 only if the code passes both base and extended tests.
- After a pass, later attempts of that branch are not generated.
- Marker files `*.done.*` and `*.affected.*` only support resuming and need not be committed.
