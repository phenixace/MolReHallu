"""Reproduce the matched molecular draft comparisons in Supplementary Figure 2."""
import csv
import json
from pathlib import Path

from scipy.stats import beta, binomtest

MODELS = ("Chem-R", "Chem-R-Faithful")
ARMS = ("original", "same_graph", "changed_graph")


def read_outcomes():
    models = {model: {} for model in MODELS}
    with Path(__file__).with_name("outcomes.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key, model = int(row.pop("prompt")), row.pop("model")
            assert key not in models[model]
            assert set(row.values()) <= {"", "0", "1"}
            record = {k: int(v) if v else None for k, v in row.items()}
            valid = record["all_valid"]
            assert valid is not None and record["strict_subset"] is not None
            for arm in ARMS:
                assert record[arm + "_correct"] in (0, valid)
            for arm in ARMS[1:]:
                drift = record[arm + "_drift"]
                assert (drift is not None) == bool(valid)
                if record[arm + "_correct"] != record["original_correct"]:
                    assert drift
            assert (record["edits_disagree"] is not None) == bool(valid)
            if record["same_graph_drift"] != record["changed_graph_drift"]:
                assert record["edits_disagree"]
            models[model][key] = record
    return models


def interval(count, n, confidence=0.95):
    """Two-sided Clopper–Pearson interval, in percent."""
    tail = (1 - confidence) / 2
    lo = beta.ppf(tail, count, n - count + 1) if count else 0.0
    hi = beta.ppf(1 - tail, count + 1, n - count) if count < n else 1.0
    return 100 * lo, 100 * hi


def summarize(rows):
    valid = [r for r in rows if r["all_valid"]]
    n = len(valid)
    scores, drift = {}, {}
    for arm in ARMS:
        key = arm + "_correct"
        scores[arm] = {
            "exact": sum(r[key] for r in rows),
            "lost": sum(r["original_correct"] > r[key] for r in rows),
            "gained": sum(r["original_correct"] < r[key] for r in rows),
        }
        if arm != "original":
            k = sum(r[arm + "_drift"] for r in valid)
            drift[arm] = {
                "count": k,
                "percent": round(100 * k / n, 3),
                "ci95_percent": [round(x, 3) for x in interval(k, n)],
            }
    # Contrast two paired changes, accounting for shared drift in both arms.
    a = sum(r["changed_graph_drift"] > r["same_graph_drift"] for r in valid)
    b = sum(r["changed_graph_drift"] < r["same_graph_drift"] for r in valid)
    a_lo, a_hi = interval(a, n, 0.975)
    b_lo, b_hi = interval(b, n, 0.975)
    return {
        "attempted": len(rows),
        "valid": n,
        "scores": scores,
        "drift": drift,
        "changed_graph_only": a,
        "same_graph_only": b,
        "difference_pp": round(100 * (a - b) / n, 3),
        "ci95_pp": [round(a_lo - b_hi, 3), round(a_hi - b_lo, 3)],
        "mcnemar_exact_p": float(binomtest(a, a + b).pvalue) if a + b else 1.0,
        "distinct_edited_answers": sum(r["edits_disagree"] for r in valid),
    }


def analyze():
    models = read_outcomes()
    union = set.union(*(set(d) for d in models.values()))
    shared = set.intersection(*(set(d) for d in models.values()))
    valid = {i for d in models.values() for i, r in d.items() if r["all_valid"]}
    correct = {i for i in shared if all(d[i]["original_correct"] for d in models.values())}
    counts = {
        "distinct_prompts": len(union),
        "distinct_with_valid_triplet": len(valid),
        "jointly_eligible": len(shared),
        "both_originals_correct": len(correct),
    }
    results = {}
    for model, by_id in models.items():
        rows = list(by_id.values())
        lost = [
            {i for i in correct if not by_id[i][arm + "_correct"]}
            for arm in ARMS[1:]
        ]
        results[model] = {
            "all": summarize(rows),
            "joint": summarize([by_id[i] for i in shared]),
            "strict": summarize([r for r in rows if r["strict_subset"]]),
            "both_originals_correct": {
                "retained_same_graph": len(correct) - len(lost[0]),
                "retained_changed_graph": len(correct) - len(lost[1]),
                "lost_under_both_edits": len(lost[0] & lost[1]),
            },
        }
    return {"cohorts": counts, "checkpoints": results}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
