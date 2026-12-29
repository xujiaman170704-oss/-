# Phase 0 audit

## Active tree

The active repository is `harness_rsi/`. Other sibling directories are historical copies and are not modified.

## Call chain

`gen_tasks.py` creates JSON tasks with private oracle fields. `benchmark.public_task` removes private fields before the candidate sees them. `evaluate.py` builds deterministic tools, runs one persistent `Harness`, compares answers against the private oracle, and aggregates feedback. `mutator.py`/`meta_mutator.py` edit numeric literals in `EVOLVE-BLOCK`. `evo.py` evaluates candidates on train, then previously selected the best validation score from the whole archive. `run_experiment.py` runs baselines, ablations, RSI methods, and test evaluation.

## Findings

1. `agent_harness.py` had only 11 global parameters and no feature-bucket routing. `STALE_CHECK_MODE == 1` called lookup and incremented a local step counter but an early return hard-coded `steps=0` and skipped `clock += 1`.
2. Optional verification was below plan termination branches, so planned tasks could exit before verification. A failed verification appended an error and could leave a false value or terminate without recovery.
3. `benchmark.py` made lookup and sort perfectly reliable, limited calculator failure to one buffered error, and had no silent wrong values or persistent failures. Confidence therefore carried no real information.
4. `base_policy.py` was a deterministic keyword/rule scorer with no neural model component and was too accurate on the simple task mix.
5. `evaluate.py` rewarded verification directly, used a weak step penalty, and computed `error_repeated_query_rate` from a field that was never emitted. Feedback lacked bucket-level wrong-tool, silent-error, unnecessary-verification, and budget diagnostics.
6. Only one test split existed. The previous code used the full validation archive to select an endpoint candidate. For A2 this meant the final evaluation was not the末代 harness, violating the no-elitism definition.
7. Evolution budgets were not enforced uniformly across all seven methods. Logs did not contain a consistent per-evaluation learning-curve record or drift experiment.
8. No automated audit checked test-split reads, private-field access, frozen model hashes, the stale-cache bug, verification recovery, equal budgets, or saturation.

## Required redesign

The refactor keeps tools and oracle data outside the candidate boundary, freezes a small PyTorch router, introduces deterministic silent and persistent faults, expands the structured policy space, uses strict train/validation-only optimization, evaluates A2 as the末代 harness, and adds reproducibility, drift, audit, figures, and evidence reporting.
