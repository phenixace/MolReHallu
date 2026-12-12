"""Compute per-arm and paired draft counts and account for archived probe samples."""

import json
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
ARMS = ("all_wrong_cot", "corrupt_draft", "mask_draft", "swap_cot")


def flip_counts(rows):
    """Count an originally correct response once if its regenerated answer is wrong."""
    eligible = [r for r in rows if r["base_correct"] == 1 and r.get("n_draft", 0) > 0]
    keys = [arm + "_dperf" for arm in ARMS]
    common = [r for r in eligible if all(r.get(k) is not None for k in keys)]

    def count(sample, key):
        changes = [r[key] for r in sample if r.get(key) is not None]
        assert set(changes) <= {-1, 0}
        return {"flips": changes.count(-1), "n": len(changes)}

    return {
        arm: {"available": count(eligible, k), "paired": count(common, k)}
        for arm, k in zip(ARMS, keys)
    }


def tally():
    counts = {}
    flips = {}
    for path in sorted(RAW.glob("condsent_*.json")):
        checkpoint = path.stem.removeprefix("condsent_")
        entropy = json.loads(path.read_text())
        drift = json.loads((RAW / f"drift_{checkpoint}.json").read_text())["per_example"]
        records = entropy["per_example"]
        assert len({r["uid"] for r in drift}) == len(drift)
        assert len({r["uid"] for r in records}) == len(records)
        prefixes = sum(
            k.startswith("H_") and value is not None
            for record in records for k, value in record.items()
        )
        # The drift flag and correctness change are two metrics of the same edit.
        edits = sum(
            k.endswith("_drift") and value is not None
            for record in drift for k, value in record.items()
        )
        counts[checkpoint] = {
            "conditional_examples": len(records),
            "conditional_prefixes": prefixes,
            "conditional_answer_samples": prefixes * entropy["n_samples"],
            "original_prefixes_for_drift": len(drift),
            "edited_prefixes_for_drift": edits,
        }
        if checkpoint in {"Chem-R", "Chem-R-Faithful", "ChemDFM-R"}:
            flips[checkpoint] = flip_counts(drift)

    totals = {k: sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))}
    return {"draft_substitutions": flips, "probe_records": counts, "totals": totals}


if __name__ == "__main__":
    print(json.dumps(tally(), indent=2))
