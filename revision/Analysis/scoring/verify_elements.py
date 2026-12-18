"""From the repository root, check the two recursive SMARTS and the four-stage
ChEBI-20 absence summary. Does not write or modify files.
"""
import csv
import gzip
import json
from pathlib import Path

from rdkit import Chem

HERE = Path(__file__).resolve().parent
DATA = Path("data")
STAGES = ("base-a", "SFT", "Chem-R", "Chem-R-Faithful")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def main():
    queries = read_csv(HERE.parent / "protocol/Verifier_categories.csv")
    patterns = {row["category"]: Chem.MolFromSmarts(row["SMARTS"]) for row in queries}
    generic = {row["category"] for row in queries if row["status"] == "generic"}
    rules = read_csv(HERE / "Element_rules.csv")
    assert len(patterns) == len(rules) == 99
    assert set(patterns) == {row["Category"] for row in rules}
    required = {
        atom: {row["Category"] for row in rules if int(row["Requires " + atom])}
        for atom in ("O", "N")
    }
    for atom, group, hit, miss in (
        ("O", "sulfoxide", "CS(=O)C", "CSC"),
        ("N", "triazole", "c1nc[nH]n1", "C1CCCC1"),
    ):
        assert group in required[atom]
        assert Chem.MolFromSmiles(hit).HasSubstructMatch(patterns[group])
        assert not Chem.MolFromSmiles(miss).HasSubstructMatch(patterns[group])

    with gzip.open(DATA / "responses/Chem-R/cap2mol/output.json.gz", "rt") as f:
        targets = {str(row["id"]): row["gt"] for row in json.load(f)}
    assert len(targets) == 3300
    elements = {
        key: {a.GetSymbol() for a in Chem.MolFromSmiles(smi).GetAtoms()}
        for key, smi in targets.items()
    }
    records = {}
    for stage in STAGES:
        (path,) = (DATA / "results" / stage / "cap2mol").glob("*details*.gz")
        with gzip.open(path, "rt") as source:
            records[stage] = {str(r["id"]): r for r in map(json.loads, source)}
        assert records[stage].keys() == targets.keys()

    def groups(stage, key, label):
        return set(records[stage][key]["details"].get("ER", {}).get(label) or ())

    def n_specific(stage, key):
        return len(groups(stage, key, "claimed_fgs") - generic)

    checks = read_csv(HERE / "Elements.csv")
    assert len(checks) == 8
    for atom, group in (("O", "sulfoxide"), ("N", "triazole")):
        eligible = {k for k in targets if atom not in elements[k]}
        short = {k for k in eligible if records["Chem-R"][k]["reasoning_length"] < 2000}
        matched = {
            k for k in eligible if n_specific("Chem-R", k) == n_specific("Chem-R-Faithful", k)
        }
        strata = {
            "All": eligible, "Same specific count": matched,
            "R length < 2000": short, "R length >= 2000": eligible - short,
        }
        for stage in STAGES:
            flagged = {k: groups(stage, k, "fabricated_fgs") for k in eligible}
            old = {k for k, names in flagged.items() if names & (required[atom] - {group})}
            current = {k for k, names in flagged.items() if names & required[atom]}
            print(atom, stage, len(eligible), "targets,", len(current), "positive,",
                  sum(group in names for names in flagged.values()), group, "flags,",
                  len(current - old), "new positives")
            assert current == old
            for name, subset in strata.items():
                (tabulated,) = (
                    row for row in checks if row["Absent"] == atom and row["Subset"] == name
                )
                assert len(subset) == int(tabulated["Targets"])
                assert len(subset & current) == int(tabulated[stage])
    print("Confirmed 8 subsets across 4 training stages.")


if __name__ == "__main__":
    main()
