"""Reproduce the paired, model-assessed comparison and human calibration summary."""

import csv
import math
from pathlib import Path

import numpy as np


FAMILIES = (
    "caption_to_molecule",
    "molecule_to_caption",
    "retrosynthesis",
    "structured_generation",
)
MODELS = ("chem_r", "faithful")
DRAWS = 100_000
SEED = 20261130

# Aggregate calibration counts. Rows are human yes/no and columns Astra yes/no.
CALIBRATION = ((18, 0), (2, 3))
MISSING = 1


def load_counts():
    """Return four equally sized strata, each with 20 prompt pairs."""
    counts = np.zeros((len(FAMILIES), 20, 2, 3), dtype=int)
    seen = set()
    with Path(__file__).with_name("paired_counts.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            i = FAMILIES.index(row["family"])
            j = int(row["pair_number"]) - 1
            if not 0 <= j < 20 or (i, j) in seen:
                raise ValueError("Invalid or duplicate pair number")
            seen.add((i, j))
            for k, model in enumerate(MODELS):
                n, a, c = (int(row[f"{model}_{v}"]) for v in
                           ("candidates", "assessable", "contradicted"))
                if not 0 <= c <= a <= n or a == 0:
                    raise ValueError("Invalid counts or unassessable trace")
                density = float(row[f"{model}_error_density"])
                if not math.isclose(c / a, density, abs_tol=1e-12):
                    raise ValueError("Inconsistent error density")
                counts[i, j, k] = n, a, c
    if len(seen) != 80:
        raise ValueError("Expected 80 paired prompts")
    return counts


def contrast(values, rng):
    """Paired differences within prompts, resampled independently in each stratum."""
    delta = values[:, :, 1] - values[:, :, 0]
    samples = np.zeros(DRAWS)
    for stratum in delta:
        samples += rng.choice(stratum, (DRAWS, len(stratum)), replace=True).sum(axis=1)
    low, high = np.percentile(samples / delta.size, [2.5, 97.5])
    return delta.mean(), low, high


def exact_mcnemar(left, right):
    n = left + right
    lower_tail = sum(math.comb(n, k) for k in range(min(left, right) + 1)) / 2**n
    return min(1.0, 2 * lower_tail)


def main():
    candidates, assessable, contradicted = np.moveaxis(load_counts(), -1, 0)
    positive = (contradicted > 0).astype(int)
    density = contradicted / assessable
    both, left, right, neither = (
        int(((positive[:, :, 0] == x) & (positive[:, :, 1] == y)).sum())
        for x, y in ((1, 1), (1, 0), (0, 1), (0, 0))
    )
    print("Formal sample, 80 pairs. Model order is Chem-R then Chem-R-Faithful.")
    print("Assessable committed assertions", *assessable.sum(axis=(0, 1)))
    print("Contradicted assertions", *contradicted.sum(axis=(0, 1)))
    print("Traces with a contradiction", *positive.sum(axis=(0, 1)))
    print("Both, Chem-R only, Faithful only, neither", both, left, right, neither)
    print(f"Exact two-sided McNemar p = {exact_mcnemar(left, right):.6f}")
    print("Means and paired differences (Faithful minus Chem-R), 95% intervals.")
    print("Differences between percentages are in percentage points.")
    rng = np.random.default_rng(SEED)
    # Keep the original endpoint order so each interval uses the same random draws.
    for label, values, proportion in (
        ("Any contradiction", positive, True),
        ("Contradicted per trace", contradicted, False),
        ("Assessable per trace", assessable, False),
        ("Candidates per trace", candidates, False),
        ("Mean error density", density, True),
    ):
        factor = 100 if proportion else 1
        unit = "%" if proportion else ""
        r, f = values.mean(axis=(0, 1)) * factor
        diff, lo, hi = (v * factor for v in contrast(values, rng))
        print(f"{label}  {r:.4f}{unit}  {f:.4f}{unit}  {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    agree = CALIBRATION[0][0] + CALIBRATION[1][1]
    total = sum(map(sum, CALIBRATION))
    print("Separate calibration, human rows and Astra columns, yes then no")
    for row in CALIBRATION:
        print(*row)
    print(f"Agreement {agree}/{total} ({100 * agree / total:.1f}%), missing {MISSING}")


if __name__ == "__main__":
    main()
