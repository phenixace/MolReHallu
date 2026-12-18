"""Fig. 5d coverage check. Run with Python 3 and RDKit 2026.03.1.

    python -B early_5d.py /path/to/MolReHallu

Uses revision/cohort.csv, data/responses/{model}/{task}/output.json.gz and the repository's
revision/Analysis/eval/attribution_spans.py. Writes early_5d.csv beside this file. No model,
intervention, attribution output or previously computed table is used.

Each unit is one response with complete trace and answer delimiters. For
these two checkpoints this reproduces the Fig. 5d cohorts. An unparseable
answer stays in the denominator and cannot match. A match requires a single
trace span with the same stereo-aware canonical graph as the entire archived
answer, irrespective of whether the answer is correct. Matching can occur
anywhere in the trace. It does not establish copying or the time of a decision.

The first two rows per model are overlapping summaries. All "with_" measures
count responses, once per measure. A different whole graph can be a repeated
input or a separate component of a multicomponent answer. The progressively
stricter component checks split on dots and discard whole components of the
archived answer, then the molecular input, then the reference, where present.
An extra component need not be chemically relevant or a proper substructure.
Fig. 5d's span detector differs from the intervention detector and Fig. 5e's
coverage check. The output describes text only. It contains no flip rates.
"""

import argparse
import csv
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

MODELS = ("Chem-R", "Chem-R-Faithful")
TEXT = "mol2cap"


def components(graph):
    return set(graph.split(".")) if graph else set()


def molecular_input_and_reference(task, row, canonical):
    if task == "retrosynthesis":
        return canonical(row["question"]), canonical(row["gt"])
    if task == "cap2mol":
        return None, canonical(row["gt"])
    if task.startswith(("s2_MolEdit_", "s2_MolOpt_")):
        # For these tasks, gt stores the input molecule.
        return canonical(row["gt"]), None
    if task.startswith("s2_MolCustom_"):
        return None, None
    if task == TEXT:
        return canonical(row["question"]), None
    raise ValueError(f"Unrecognized task {task}")


def summarize_model(root, model):
    from eval.attribution_spans import canonical, response_bounds, smiles_spans

    with (root / "revision/cohort.csv").open() as f:
        take = {r["id"] for r in csv.DictReader(f) if int(r["keep"])}
    assert len(take) == 4956
    buckets = {"all": Counter(), "molecular_output": Counter()}
    files = sorted((root / "data" / "responses" / model).glob("*/output.json.gz"))
    if len(files) != 12:
        raise ValueError(f"Expected 12 tasks for {model}, found {len(files)}")
    for path in files:
        task = path.parent.name
        buckets[task] = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = json.load(stream)
        if len({str(row["id"]) for row in rows}) != len(rows):
            raise ValueError(f"Duplicate response ID in {path}")
        for row in rows:
            if task == "retrosynthesis" and row["id"] not in take:
                continue
            text = row["answer"]
            bounds = response_bounds(text)
            counts = Counter(n_archived=1)
            if bounds:
                lo, hi, a, b = bounds
                answer = canonical(re.sub(r"\s*\.\s*", ".", text[a:b].strip()))
                graphs = [canonical(s) for _, _, s in smiles_spans(text, lo, hi)]
                hit = bool(answer and answer in graphs)
                counts.update(n_analyzed=1, n_parseable_answer=int(bool(answer)),
                              n_single_match=int(hit), n_no_single_match=int(not hit),
                              n_no_match_with_span=int(not hit and bool(graphs)))
                if hit:
                    source, reference = molecular_input_and_reference(task, row, canonical)
                    others = set(graphs) - {answer}
                    extra = set().union(*(components(g) for g in others)) - components(answer)
                    noninput = extra - components(source)
                    counts.update(
                        with_different_graph=int(bool(others)),
                        with_different_graph_before_first_match=int(graphs[0] != answer),
                        with_nonanswer_component=int(bool(extra)),
                        with_nonanswer_noninput_component=int(bool(noninput)),
                        with_component_outside_answer_input_reference=int(
                            bool(noninput - components(reference))),
                    )
            buckets["all"].update(counts)
            buckets[task].update(counts)
            if task != TEXT:
                buckets["molecular_output"].update(counts)
    return buckets


def percent(k, n):
    return f"{100 * k / n:.4f}" if n else ""


def summary(model, scope, c):
    n, hit = c["n_analyzed"], c["n_single_match"]
    assert n == hit + c["n_no_single_match"]
    assert 0 <= c["with_component_outside_answer_input_reference"] <= (
        c["with_nonanswer_noninput_component"]) <= c["with_nonanswer_component"] <= (
        c["with_different_graph"]) <= hit <= c["n_parseable_answer"] <= n
    assert c["with_different_graph_before_first_match"] <= c["with_different_graph"]
    assert c["n_no_match_with_span"] <= c["n_no_single_match"]
    return {
        "model": model, "scope": scope, "n_archived": c["n_archived"],
        "n_excluded_format": c["n_archived"] - n, "n_analyzed": n,
        "n_parseable_answer": c["n_parseable_answer"],
        "n_single_match": hit, "single_match_pct_of_analyzed": percent(hit, n),
        "n_no_single_match": c["n_no_single_match"],
        "n_no_match_with_span": c["n_no_match_with_span"],
        "with_different_graph": c["with_different_graph"],
        "different_graph_pct_of_matches": percent(c["with_different_graph"], hit),
        "with_different_graph_before_first_match": c["with_different_graph_before_first_match"],
        "with_nonanswer_component": c["with_nonanswer_component"],
        "with_nonanswer_noninput_component": c["with_nonanswer_noninput_component"],
        "with_component_outside_answer_input_reference": c["with_component_outside_answer_input_reference"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=Path.cwd())
    root = parser.parse_args().repo.resolve()
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root)]
    import rdkit
    print("RDKit", rdkit.__version__)
    rows = []
    for model in MODELS:
        for scope, counts in summarize_model(root, model).items():
            row = summary(model, scope, counts)
            if scope in ("all", "molecular_output"):
                print(row)
            rows.append(row)
    output = Path(__file__).with_suffix(".csv")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows written to", output)


if __name__ == "__main__":
    main()
