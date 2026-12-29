# Agent Harness RSI reproducible repository

This repository contains the complete implementation of the minimum RSI loop used in the technical report. The frozen PyTorch router is trained once and then held fixed. Only the structured EVOLVE-BLOCK in `agent_harness.py` is changed by the evolution code.

## Environment

- Python 3.10 or newer
- Dependencies in `requirements.txt`
- CPU execution is deterministic. CUDA can accelerate PyTorch router training when available, but the reported benchmark uses fixed seeds and deterministic task generation.

## One-command reproduction on PowerShell

```powershell
cd RSI_Harness_Reproducible_Repo
powershell -ExecutionPolicy Bypass -File .\scripts\reproduce.ps1
```

The script generates four disjoint 200-task splits, trains and freezes `models/frozen_router.pt`, runs the mechanism gate, executes 7 methods with 5 seeds and 160 evaluations, runs the 80 normal + 80 shifted drift experiment, regenerates figures, and writes the evidence summary.

## Individual commands

```powershell
python -m pip install -r requirements.txt
python gen_tasks.py --out . --seed 2026 --train 200 --val 200 --test 200
python train_router.py
python verify_mechanisms.py
python run_experiment.py --root . --seeds 7,17,27,37,47 --budget 160
python make_figures.py
python make_report.py
```

## Outputs

- `results/sanity_check.json` is the hard mechanism gate. It checks test isolation, frozen weights, stale-cache cost, verification recovery, A2末代评估, normalized feedback, Meta no-op rate, multi-context activation, B2 global search, real curves/AUC, and non-saturation.
- `results/summary.json` contains train, validation, Test ID, Test OOD, AUC, and budget slices.
- `results/metrics.json` contains per-seed trajectories.
- `results/drift_summary.json` contains the full normal-to-shifted trajectories and Stage 1 static baselines.
- `results/mutation_log_*.jsonl` and `results/q_history_meta_*.jsonl` provide auditable iteration traces.
- `figures/` contains the four 300 dpi figures.

## Repository map

```text
agent_harness.py       structured Harness and EVOLVE-BLOCK
base_policy.py         frozen-router inference interface
benchmark.py           deterministic faulty tools and public-task filter
evaluate.py            utility and normalized diagnostics
mutator.py             heuristic and random mutation operators
meta_mutator.py        contextual Q-learning mutation operator
evo.py                 equal-budget evolution and drift gating
run_experiment.py      main and drift experiments
verify_mechanisms.py   hard mechanism audit
gen_tasks.py           deterministic task generation
train_router.py        one-time frozen router training
figures/               publication figures
results/               metrics, traces, Q histories, audit output
```

During optimization, only train and validation tasks are read. Test ID and Test OOD are evaluated after evolution and never update a parent, Q value, or hyperparameter.
