"""Reproduce reaction-level outcomes and paired patent-bootstrap intervals."""

from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
MODELS = ("chemr", "faithful")


def read_table(filename, size):
    rows = np.genfromtxt(HERE / filename, names=True, delimiter=",", dtype=None, encoding="utf-8")
    if len(rows) != size or not np.array_equal(rows[rows.dtype.names[0]], np.arange(size)):
        raise ValueError(f"Unexpected cohort or record order in {filename}")
    for name in rows.dtype.names:
        x = rows[name]
        if not np.all(np.isfinite(x) & (x >= 0)):
            raise ValueError(f"Invalid values in {name}")
        if name.endswith(("_trace", "_valid", "_exact", "_stereo", "_prompt")):
            if not np.all(np.isin(x, [0, 1])):
                raise ValueError(f"Invalid indicator in {name}")
    return rows


def patent_bootstrap(patent_ids, differences):
    """Paired, record-weighted estimates, sampling entire patent groups with replacement."""
    # Preserve order of first appearance within the selected cohort.
    groups = {}
    index = np.array([groups.setdefault(g, len(groups)) for g in patent_ids])
    totals = np.column_stack([np.bincount(index)] +
                             [np.bincount(index, weights=d) for d in differences])
    rng = np.random.default_rng(20261205)
    samples = []
    for _ in range(100):
        draw = rng.integers(len(groups), size=(100, len(groups)), dtype=np.int32)
        counts = totals[draw].sum(axis=1)
        samples.append(100 * counts[:, 1:] / counts[:, :1])
    bounds = np.percentile(np.vstack(samples), [2.5, 97.5], axis=0)
    return [dict(difference_pp=100 * float(np.mean(d)), ci95_pp=bounds[:, i].tolist())
            for i, d in enumerate(differences)]


def summarize(rows, direction):
    def col(model, key):
        return rows[f"{direction}_{model}_{key}"]

    correct = [col(m, "exact") for m in MODELS]
    flags = [(col(m, "er") > 0).astype(int) for m in MODELS]
    report = {}
    for cohort, keep in (("all", np.ones(len(rows), dtype=bool)),
                         ("both_correct", (correct[0] == 1) & (correct[1] == 1))):
        ids = rows["patent_group"][keep]
        block = dict(records=len(ids), patent_groups=len(np.unique(ids)))
        for i, m in enumerate(MODELS):
            specific, unsupported = col(m, "specific")[keep], col(m, "unsupported")[keep]
            if np.any(unsupported > specific):
                raise ValueError("Unsupported specific categories exceed specific categories")
            block[m] = dict(correct=int(correct[i][keep].sum()),
                            accuracy_pct=100 * float(correct[i][keep].mean()),
                            with_trace=int(col(m, "trace")[keep].sum()),
                            flagged=int(flags[i][keep].sum()),
                            flagged_pct=100 * float(flags[i][keep].mean()),
                            mean_er=float(col(m, "er")[keep].mean()),
                            specific=int(specific.sum()), unsupported=int(unsupported.sum()))
        differences = [(flags[1] - flags[0])[keep]]
        if cohort == "all":
            differences.append(correct[1] - correct[0])
        intervals = patent_bootstrap(ids, differences)
        block["flagged_faithful_minus_chemr"] = intervals[0]
        if cohort == "all":
            block["accuracy_faithful_minus_chemr"] = intervals[1]
        report[cohort] = block
    return report


def chemiq(rows):
    report = dict(events=len(rows), identical_prompts=int(rows["same_prompt"].sum()))
    for model in MODELS:
        result = {}
        for variant in ("canonical", "randomized"):
            result[variant] = {k: int(rows[f"{model}_{variant}_{k}"].sum())
                               for k in ("valid", "exact", "stereo")}
        correct = sum(x["exact"] for x in result.values())
        result.update(predictions=2 * len(rows), correct=correct,
                      accuracy_pct=100 * correct / (2 * len(rows)))
        report[model] = result
    return report


if __name__ == "__main__":
    uspto = read_table("uspto.csv", 5007)
    output = {task: summarize(uspto, task) for task in ("forward", "retro")}
    output["chemiq"] = chemiq(read_table("chemiq.csv", 36))
    print(json.dumps(output, indent=2, allow_nan=False))
