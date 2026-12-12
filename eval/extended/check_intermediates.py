"""Check sensitivity to explicit intermediate mentions and the boronic-acid category."""

from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from diagnose_hallucination import extract_think, extract_answer_region
from diagnose_multitask import diagnose_retrosynthesis

WORD = re.compile(r"\bintermediates?\b", re.I)
SENTENCE = re.compile(r"(?<=[.?!])\s+|\n+")


def flags(record, text):
    """Keep both endpoint structures fixed and change only the trace text."""
    answer = extract_answer_region(record["answer"])
    assert answer
    result = diagnose_retrosynthesis(
        record["question"], f"<think>{text}</think>\n<answer>{answer}</answer>",
        record["gt"], verbose=True,
    )
    assert result["pred_reactants_block"] == answer.strip()[:400]
    return set(result["details"]["ER"]["fabricated_fgs"])


def count(model):
    data = ROOT / "data"
    with gzip.open(data / "responses" / model / "retrosynthesis/output.json.gz") as stream:
        rows = {r["id"]: r for r in json.load(stream)}
    source = data / "results" / model / "retrosynthesis"
    with gzip.open(source / f"{model}_retrosynthesis_hallucination_details.jsonl.gz") as stream:
        diagnoses = {r["id"]: r for r in map(json.loads, stream)}
    assert len(rows) == 5007 and rows.keys() == diagnoses.keys()
    totals = Counter()
    for key, row in rows.items():
        trace = extract_think(row["answer"])
        unsupported = set(diagnoses[key]["details"]["ER"]["fabricated_fgs"])
        mentions = bool(WORD.search(trace))
        remaining = unsupported
        if mentions:
            assert flags(row, trace) == unsupported
            kept = "\n".join(s for s in SENTENCE.split(trace) if not WORD.search(s))
            remaining = flags(row, kept)
            assert remaining <= unsupported
        totals.update(
            n=1,
            zero_ER=int(not unsupported),
            sole_boronic_acid_flag=int(unsupported == {"boronic_acid"}),
            explicit_intermediate=int(mentions),
            zero_ER_after_sentence_exclusion=int(not remaining),
        )
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps({m: count(m) for m in ("Chem-R", "Chem-R-Faithful")}, indent=2))
