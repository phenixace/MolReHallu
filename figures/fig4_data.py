"""Read-only, CPU-only statistics for Fig. 4b,d from released drift records.

No model inference or third-party statistical package is required. Input-versus-
trace comparisons use the same originally-correct responses in both conditions.
"""

from __future__ import annotations

import json
from math import comb, sqrt
from pathlib import Path

MODELS = ("Chem-R", "Chem-R-Faithful", "ChemDFM-R")
TASK_GROUPS = {
    "translate": {"cap2mol", "mol2cap", "retrosynthesis"},
    "s2": {"s2_MolCustom_FunctionalGroup", "s2_MolEdit_AddComponent",
           "s2_MolEdit_DelComponent", "s2_MolEdit_SubComponent"},
}


def load_records(raw_dir: Path, model: str) -> list[dict]:
    with (raw_dir / f"drift_{model}.json").open() as stream:
        rows = json.load(stream)["per_example"]
    uids = [r["uid"] for r in rows]
    if len(uids) != len(set(uids)):
        raise ValueError(f"Duplicate response IDs in drift_{model}.json")
    return rows


def eligible_records(rows: list[dict], group: str, conditions: tuple[str, ...]) -> list[dict]:
    keys = [f"{condition}_dperf" for condition in conditions]
    result = []
    for row in rows:
        if row.get("base_correct") != 1 or row["task"] not in TASK_GROUPS[group]:
            continue
        if any(row.get(key) is None for key in keys):
            continue
        if any(row[key] not in (-1, 0) for key in keys):
            raise ValueError(f"Invalid correctness change for originally-correct response {row['uid']}")
        result.append(row)
    if not result:
        raise ValueError(f"No originally-correct records for {group}, {conditions}")
    return result


def flip_summary(rows: list[dict], condition: str) -> dict:
    n = len(rows)
    if not n:
        raise ValueError("Cannot estimate a flip rate from zero responses")
    flips = sum(row[f"{condition}_dperf"] == -1 for row in rows)
    p = flips / n
    half_width = 1.96 * sqrt(p * (1 - p) / n)
    return {"n": n, "flips": flips, "pct": 100 * p,
            "ci95_pct": [100 * (p - half_width), 100 * (p + half_width)]}


def exact_mcnemar(input_only: int, trace_only: int) -> float:
    """Two-sided exact McNemar test = binomial test of discordant pairs."""
    n = input_only + trace_only
    if not n:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(input_only, trace_only) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def paired_summary(rows: list[dict], group: str) -> dict:
    paired = eligible_records(rows, group, ("wrong_input", "all_wrong_cot"))
    input_stats = flip_summary(paired, "wrong_input")
    trace_stats = flip_summary(paired, "all_wrong_cot")
    input_only = sum(r["wrong_input_dperf"] == -1 and r["all_wrong_cot_dperf"] == 0
                     for r in paired)
    trace_only = sum(r["wrong_input_dperf"] == 0 and r["all_wrong_cot_dperf"] == -1
                     for r in paired)
    return {"task_group": group, "n_paired": len(paired),
            "tasks_present": sorted({r["task"] for r in paired}),
            "input": input_stats, "trace": trace_stats,
            "paired_gap_pp": input_stats["pct"] - trace_stats["pct"],
            "input_only_flips": input_only, "trace_only_flips": trace_only,
            "mcnemar_p_two_sided": exact_mcnemar(input_only, trace_only)}


def fig4_statistics(raw_dir: Path) -> dict:
    records = {model: load_records(raw_dir, model) for model in MODELS}
    panel_b = []
    for model in ("Chem-R", "ChemDFM-R"):
        for condition in ("syn_cot", "all_wrong_cot", "swap_cot"):
            selected = eligible_records(records[model], "translate", (condition,))
            panel_b.append({"model": model, "condition": condition,
                            **flip_summary(selected, condition)})
    panel_d = [{"model": model, **paired_summary(records[model], group)}
               for group in TASK_GROUPS for model in MODELS]
    return {"sources": [f"data/raw/drift_{model}.json" for model in MODELS],
            "metric": "flip-to-wrong among originally-correct responses",
            "ci_method": "95% normal approximation (Wald), z=1.96",
            "paired_test": "two-sided exact McNemar, unadjusted",
            "panel_b": panel_b, "panel_d": panel_d}
