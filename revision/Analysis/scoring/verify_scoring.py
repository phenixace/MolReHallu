"""Check Supplementary Table 2 and the post hoc filters against the saved rows."""
import argparse
import csv
import json
import math
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / "protocol"
R, F = "Chem-R", "Chem-R-Faithful"


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(value, cell):
    if cell is None:
        return value == ""
    if isinstance(cell, (int, float)):
        return math.isclose(float(value), cell, abs_tol=1e-13, rel_tol=1e-12)
    return value == cell


def workbook(path):
    book = load_workbook(path, read_only=True, data_only=True)
    files = {
        "Response counts": HERE / "Response_counts.csv",
        "Element absence": HERE / "Elements.csv",
        "Intermediates": HERE / "Intermediate.csv",
        "Caption scope": PROTOCOL / "Caption_summary.csv",
        "Boron": PROTOCOL / "Boron_summary.csv",
        "Entropy by task": PROTOCOL / "Entropy_by_task.csv",
        "Entropy sensitivity": PROTOCOL / "Entropy_sensitivity.csv",
        "Entropy by model": PROTOCOL / "Entropy_model_means.csv",
        "Conditional entropy": PROTOCOL / "Conditional_entropy.csv",
        "Element rules": HERE / "Element_rules.csv",
    }
    for name, file in files.items():
        with file.open(encoding="utf-8", newline="") as f:
            csv_rows = list(csv.reader(f))[1:]
        rows = list(book[name].values)[2:]
        assert len(rows) == len(csv_rows)
        if name == "Entropy by model":
            index = {row[0]: row for row in csv_rows}
            csv_rows = [index[row[0]] for row in rows]
        for i, (source, cells) in enumerate(zip(csv_rows, rows), 3):
            assert len(source) == len(cells), (name, i)
            for j, (s, c) in enumerate(zip(source, cells), 1):
                assert close(s, c), (name, i, j, s, c)
    book.close()
    print("Checked", len(files), "worksheets against CSV values.")


def key(row):
    return row["model"], row["task"], row["source_id"]


def context():
    rows = read("Response_counts.csv")
    assert len(rows) == 84 and sum(int(r["N"]) for r in rows) == 112392
    scores = json.loads((HERE / "context_results.json").read_text())
    cases = read("context_candidates.csv")
    assert len(cases) == len(set(map(key, cases)))
    assert {r["model"] for r in cases} == set(scores) == {R, F}
    for model, stats in scores.items():
        base = [r for r in rows if r["Model"] == model]
        subset = [r for r in cases if r["model"] == model]
        assert sum(int(r["N"]) for r in base) == stats["N"] == 16056
        assert sum(int(r["Zero_ER"]) for r in base) == stats["original_zero"]
        assert sum(int(r["Specific"]) for r in base) == stats["original_has_group"]
        for k in ["negation", "reconsidered", "joint", "broad", "broad_joint"]:
            assert stats[k+"_ER_changed"] == sum(float(r[k]) != float(r["original"]) for r in subset)
            change = sum((float(r[k]) == 0) - (float(r["original"]) == 0) for r in subset)
            assert stats[k+"_zero"] == stats["original_zero"] + change
    for k in ["original", "negation", "reconsidered", "joint", "broad", "broad_joint"]:
        zero = [scores[m][k+"_zero"] for m in [R, F]]
        specific = [scores[m][k+"_zero_nonempty"] for m in [R, F]]
        gap = zero[1] - zero[0]
        print(k, *zero, gap, specific[1] - specific[0], f"{100*gap/16056:.2f} pp")
    regenerated = read("Negation_regeneration.csv")
    eligible = {key(r) for r in cases if int(r["broad_mentions"]) and r["task"] != "mol2cap"}
    assert eligible == set(map(key, regenerated)) and len(eligible) == len(regenerated) == 1108
    counts = [sum(float(r[k]) for r in regenerated) for k in ("score_before", "score_after", "same_answer")]
    assert counts == [684, 686, 1063]
    print("Regeneration, before / after / unchanged across 1108 traces:", *map(int, counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, default=HERE.parents[1] / "Source_Data/Supplementary_Table_2.xlsx")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O.")
    workbook(args.book)
    context()
