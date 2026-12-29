"""Environment acceptance checks before running the evolutionary study."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from evo import evaluate
from mutator import PARAM_RANGES, _replace, _values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--samples", type=int, default=120)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    source = (root / "agent_harness.py").read_text(encoding="utf-8")
    train = root / "train_tasks.json"
    first = evaluate(source, train, root)
    second = evaluate(source, train, root)
    assert first == second, "repeated evaluation is not deterministic"
    max_source = source
    min_source = source
    for param, (lo, hi, typ) in PARAM_RANGES.items():
        max_source = _replace(max_source, param, hi)
        min_source = _replace(min_source, param, lo)
    max_score = evaluate(max_source, train, root)["score"]
    min_score = evaluate(min_source, train, root)["score"]
    reference = source
    reference = _replace(reference, "LOOKUP_WEIGHT", 1.3)
    reference = _replace(reference, "RETRY_LIMIT", 2)
    reference = _replace(reference, "STALE_CHECK_MODE", 1)
    reference_score = evaluate(reference, train, root)["score"]
    rng = random.Random(991)
    scores = []
    values = _values(source)
    for _ in range(args.samples):
        candidate = source
        for _ in range(rng.randint(1, 3)):
            param = rng.choice(list(PARAM_RANGES))
            lo, hi, typ = PARAM_RANGES[param]
            value = rng.randint(int(lo), int(hi)) if typ is int else rng.uniform(float(lo), float(hi))
            candidate = _replace(candidate, param, value)
        scores.append(evaluate(candidate, train, root)["score"])
    report = {
        "deterministic": True,
        "initial_score": first["score"],
        "sample_min": min(scores),
        "sample_max": max(scores),
        "sample_mean": sum(scores) / len(scores),
        "all_max_score": max_score,
        "all_min_score": min_score,
        "reference_score": reference_score,
        "all_max_below_known_good": max_score < reference_score,
        "sample_count": len(scores),
    }
    (root / "results" / "sanity_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
