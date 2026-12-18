"""Reproduce the additional paired comparisons from the frozen revision files."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
A = BASE / "Analysis"
MODELS = ("Chem-R", "Chem-R-Faithful")


def rows(name):
    with (A / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def paired_forward():
    wb = load_workbook(BASE / "Source_Data/Supplementary_Table_1.xlsx",
                       read_only=True, data_only=True)
    records = list(wb["USPTO records"].values)[1:]
    subsets = list(wb["USPTO subsets"].values)[1:]
    summary = {r[0]: r for r in list(wb["USPTO checks"].values)[4:] if len(r) == 11 and r[1] == "Forward"}
    wb.close()
    assert len(records) == len(subsets) == 5007
    assert len({r[0] for r in records}) == len(records)
    pairs = []
    for r, s in zip(records, subsets):
        assert r[:2] == s[:2]
        joint = bool(r[4] and r[8])
        overlap = bool(s[7])
        assert joint == s[2] and (not overlap or (s[5] and s[6]))
        assert (joint and not overlap) == s[8]
        if joint:
            pairs.append((r[2], r[5], r[9], overlap))
    assert sum(r[3] for r in pairs) == 15
    for key, cohort in (("Both correct", pairs),
                        ("Pair excluded", [p for p in pairs if not p[3]])):
        n = len(cohort)
        groups = defaultdict(lambda: [0, 0])
        for patent, r, f, _ in cohort:
            groups[patent][0] += 1
            groups[patent][1] += r - f
        # Each draw resamples patents, retaining the paired outcomes of all
        # reactions from each sampled patent. The estimand is per reaction.
        weights, delta = np.array(list(groups.values())).T
        rng = np.random.default_rng(20261205)
        samples = []
        for _ in range(100):
            idx = rng.integers(len(groups), size=(100, len(groups)), dtype=np.int32)
            samples.extend(100 * delta[idx].sum(axis=1) / weights[idx].sum(axis=1))
        lo, hi = np.percentile(samples, [2.5, 97.5])
        r = sum(x[1] for x in cohort)
        f = sum(x[2] for x in cohort)
        gap = 100 * (r - f) / n
        # The workbook uses Chem-RF minus Chem-R. Here we report the reduction.
        row = summary[key]
        assert (n, len(groups), r, f) == tuple(row[2:6]), (n,len(groups),r,f,row)
        np.testing.assert_allclose([r/n, f/n, -gap, -hi, -lo], row[6:11], atol=1e-8)
        print(f"{key} ({n} reactions, {len(groups)} patents) "
              f"Chem-R {r}/{n} ({100*r/n:.3f}%), Chem-RF {f}/{n} ({100*f/n:.3f}%), "
              f"reduction {gap:.4f} pp, 95% interval {lo:.4f} to {hi:.4f}")


def chemiq():
    items = rows("ChemIQ_ER_check/per_prompt.csv")
    assert len(items) == 144
    report = json.loads((A / "ChemIQ_ER_check/summary.json").read_text())
    keys = []
    for model in MODELS:
        group = [r for r in items if r["model"] == model]
        keys.append({(r["reaction"], r["representation"], r["id"]) for r in group})
        assert len(group) == len(keys[-1]) == 72
        assert len({r["reaction"] for r in group}) == 36
        assert len({(r["reaction"], r["representation"]) for r in group}) == 72
        assert {r["representation"] for r in group} == {"canonical", "randomized"}
        for r in group:
            named, wrong = (set(filter(None, r[k].split("|"))) for k in ["claimed", "unsupported"])
            assert wrong <= named
            assert float(r["er"]) == round(60 * len(wrong) / max(len(named), 1), 2)
            assert bool(wrong) == (r["flag"] == "True")
        exact = sum(r["exact"] == "True" for r in group)
        flags = sum(r["flag"] == "True" for r in group)
        assert (exact, flags) == (17, 26 if model == MODELS[0] else 8)
        assert report["all"][model]["flagged"] == flags
        print(f"ChemIQ {model} matched {exact}/72, flagged {flags}/72")
    assert keys[0] == keys[1]


def edits():
    paired = defaultdict(dict)
    items = rows("MolEdit_check/by_prompt.csv")
    assert len(items) == 3000
    for row in items:
        assert int(row["joint"]) == int(row["success"]) * int(row["same_scaffold"])
        paired[row["edit"], row["id"]][row["model"]] = row
    assert len(paired) == 1500 and all(set(p) == set(MODELS) for p in paired.values())
    for op, expected in (("Add", (298, 142, 7)), ("Del", (145, 46, 3)),
                         ("Sub", (329, 92, 23)), (None, (772, 280, 33))):
        selected = [p for (edit, _), p in paired.items() if (not op or op == edit)
                    and all(int(x["joint"]) for x in p.values())]
        observed = (len(selected), *(sum(int(p[m]["flag"]) for p in selected) for m in MODELS))
        assert observed == expected
        print("Edits", op or "all", "joint / Chem-R flags / Chem-RF flags", observed)


def check_provenance():
    frozen = json.loads((A / "blind/input_freeze.json").read_text())
    seal = json.loads((A / "blind/label_seal.json").read_text())
    for name in ["protocol.txt", "schema.json", "analysis_plan.md"]:
        sha = hashlib.sha256((A / "blind" / name).read_bytes()).hexdigest()
        assert sha == frozen["sha256"][name] == seal[Path(name).stem + "_sha256"]
    assert frozen["sha256"]["blind.jsonl"] == seal["blind_sha256"]
    assert frozen["samples"] == seal["records"] == 160
    assert len(rows("blind/paired_counts.csv")) == 80
    print("Blinding protocol, schema and analysis plan match the recorded digests.")
    wb = load_workbook(BASE / "Source_Data/Supplementary_Table_2.xlsx", read_only=True, data_only=True)
    table = [r for r in wb["Element rules"].values if r]
    wb.close()
    rules = rows("scoring/Element_rules.csv")
    lookup = {r["Category"]:(int(r["Requires O"]), int(r["Requires N"])) for r in rules}
    assert len(lookup) == 99
    matched = {x[0]:tuple(x[1:3]) for x in table if x[0] in lookup}
    assert lookup == matched
    assert lookup["sulfoxide"][0] == lookup["triazole"][1] == 1
    print("All 99 element rules agree between the workbook and the analysis.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are active.")
    paired_forward()
    chemiq()
    edits()
    check_provenance()
