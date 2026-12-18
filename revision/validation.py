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
    chemiq()
    edits()
    check_provenance()
