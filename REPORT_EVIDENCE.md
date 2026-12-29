# REPORT_EVIDENCE

## Refactor scope

The frozen PyTorch router and benchmark fault model were preserved. Feedback rates are normalized. Heuristic routing feedback is bucket and tool specific. Meta uses bidirectional masked actions, validation parent re-evaluation at regime changes, and exponential forgetting. Each split contains 200 tasks.

## Main experiment summary

| Method | Train utility | Train success | Val utility | Val success | Test ID utility | Test ID success | Test OOD utility | Test OOD success | Best-so-far AUC | Online AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_no_feedback | 0.6528 | 0.715 | 0.6500 | 0.712 | 0.6576 | 0.719 | 0.5822 | 0.648 | 0.5926 +/- 0.0496 | 0.5851 +/- 0.0492 |
| A2_no_elitism | 0.5591 | 0.621 | 0.5526 | 0.614 | 0.5557 | 0.616 | 0.4884 | 0.559 | 0.4592 +/- 0.0494 | 0.4533 +/- 0.0468 |
| B0_initial | 0.3253 | 0.363 | 0.3278 | 0.365 | 0.3297 | 0.367 | 0.2454 | 0.285 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| B1_random_walk | 0.5041 | 0.590 | 0.5008 | 0.588 | 0.5096 | 0.595 | 0.3894 | 0.484 | 0.5695 +/- 0.0503 | 0.4927 +/- 0.0329 |
| B2_random_search | 0.6828 | 0.746 | 0.6913 | 0.754 | 0.6932 | 0.755 | 0.6382 | 0.715 | 0.6822 +/- 0.0076 | 0.4878 +/- 0.0140 |
| RSI_Heuristic | 0.6589 | 0.715 | 0.6555 | 0.711 | 0.6627 | 0.718 | 0.5873 | 0.647 | 0.5722 +/- 0.0484 | 0.5658 +/- 0.0466 |
| RSI_Meta | 0.6892 | 0.751 | 0.6966 | 0.759 | 0.6934 | 0.754 | 0.6464 | 0.720 | 0.6542 +/- 0.0161 | 0.6214 +/- 0.0160 |

## AUC definitions

Best-so-far AUC integrates the historical-best validation utility at each step. Online AUC integrates the currently evaluated candidate utility at each step.

All `mean +/- sd` entries in this report use the arithmetic mean and the sample standard deviation across the five fixed seeds (`ddof=1`). The drift Meta final shifted-OOD entry is therefore `0.6495 +/- 0.0207`. Older population-standard-deviation values are not used.

## Per-seed dispersion and average steps

| Method | ID utility | OOD utility | ID avg steps | OOD avg steps |
|---|---:|---:|---:|---:|
| A1_no_feedback | 0.6576 +/- 0.0339 | 0.5822 +/- 0.0193 | 1.5360 +/- 0.3313 | 1.6460 +/- 0.3231 |
| A2_no_elitism | 0.5557 +/- 0.0772 | 0.4884 +/- 0.0910 | 1.5080 +/- 0.2811 | 1.7660 +/- 0.3170 |
| B0_initial | 0.3297 +/- 0.0178 | 0.2454 +/- 0.0222 | 0.9330 +/- 0.0045 | 0.9890 +/- 0.0065 |
| B1_random_walk | 0.5096 +/- 0.0819 | 0.3894 +/- 0.1131 | 2.2170 +/- 1.2415 | 2.5480 +/- 1.3517 |
| B2_random_search | 0.6932 +/- 0.0153 | 0.6382 +/- 0.0154 | 1.5460 +/- 0.0195 | 1.9210 +/- 0.2693 |
| RSI_Heuristic | 0.6627 +/- 0.0305 | 0.5873 +/- 0.0261 | 1.3830 +/- 0.0756 | 1.4920 +/- 0.0819 |
| RSI_Meta | 0.6934 +/- 0.0158 | 0.6464 +/- 0.0156 | 1.5160 +/- 0.0394 | 1.8390 +/- 0.1397 |

## Budget slices (best-so-far validation utility)

| Method | Step 20 | Step 60 | Step 120 | Step 160 |
|---|---:|---:|---:|---:|
| A1_no_feedback | 0.5193 | 0.5886 | 0.6500 | 0.6500 |
| A2_no_elitism | 0.3458 | 0.4151 | 0.6024 | 0.6024 |
| B0_initial | 0.3278 | 0.3278 | 0.3278 | 0.3278 |
| B1_random_walk | 0.5243 | 0.5428 | 0.6340 | 0.6504 |
| B2_random_search | 0.6610 | 0.6886 | 0.6913 | 0.6913 |
| RSI_Heuristic | 0.4316 | 0.5478 | 0.6555 | 0.6555 |
| RSI_Meta | 0.5340 | 0.6942 | 0.6966 | 0.6966 |

## Drift experiment

| Method | Stage 2 minimum val utility | Stage 2 final val utility | Final shifted OOD utility | OOD success |
|---|---:|---:|---:|---:|
| RSI_Heuristic | 0.4378 +/- 0.0147 | 0.5708 +/- 0.0514 | 0.5873 +/- 0.0261 | 0.6470 +/- 0.0244 |
| RSI_Meta | 0.4646 +/- 0.0159 | 0.6351 +/- 0.0199 | 0.6495 +/- 0.0207 | 0.7270 +/- 0.0175 |

## Static Stage 1 parent reference

The Stage 1 parent frozen before the regime switch, evaluated once in shifted OOD without further adaptation, achieved 0.5408 +/- 0.0904 utility for Heuristic and 0.6464 +/- 0.0156 for Meta. The corresponding success rates were 0.599 and 0.720. The final drift-adapted Heuristic reached 0.5873 +/- 0.0261, while Meta reached 0.6495 +/- 0.0207.

## Meta diagnostics

The mechanism gate reports active Meta contexts and no-op rate in `results/sanity_check.json`. Q histories are stored in `results/q_history_meta_*.jsonl`.

## Limitations

The strict Heuristic gate now rejects tied candidates and records rejected actions, which prevents deterministic route-edit repetition. For seed 7, the Stage 1 parent hash differs from the Stage 2 final hash, so Heuristic continues changing after drift but converges to the same normal-run endpoint. OOD remains lower under shifted faults.


