"""Reconstruct Fig. 5e from recorded outcomes. No model or network calls.

Run from the repository root. Pass --audit to check both December 15 audit
tables as well. Writes only CSVs alongside this script.
"""
import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np
import rdkit
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
MODELS = {"Chem-R": "chemr", "Chem-R-Faithful": "faithful"}
RETRO, CAP, TEXT = "retrosynthesis", "cap2mol", "mol2cap"
# eval/attention_attribution.py::_smiles_tok_in + _answer_smiles
# eval/cot_drift.py::find_draft_smiles adds the structural and atom filters.
SPAN = re.compile(r"[A-Za-z0-9@+\-\[\]()=#/\\%.]{6,}")
STRUCTURE = re.compile(r"[0-9\[\]()=#]")
Z = NormalDist().inv_cdf(0.975)
SEED, REPS = 20261216, 10000


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(name, len(records))


@lru_cache(50000)
def mol(s):
    return Chem.MolFromSmiles(s) if s else None


@lru_cache(50000)
def canon(s):
    m = mol(s)
    return Chem.MolToSmiles(m, isomericSmiles=True) if m else ""


def components(s):
    return set(s.split(".")) if s else set()


def candidate(s):
    return len(s) >= 6 and STRUCTURE.search(s) and mol(s) and mol(s).GetNumAtoms() >= 4


def expanded(s):
    # Used for sensitivity flags only, never to change the intervention.
    if candidate(s):
        return canon(s)
    t = s.rstrip(".")
    if candidate(t):
        return canon(t)
    if t.startswith("(") and t.endswith(")") and candidate(t[1:-1]):
        return canon(t[1:-1])
    return ""


def typed_subgraph(fragment, target):
    """Dec 15 typed_cap criterion. Require a proper embedding in one component."""
    q, h = mol(fragment), mol(target)
    if q.GetNumAtoms() >= h.GetNumAtoms() and q.GetNumBonds() >= h.GetNumBonds():
        return False
    if not h.HasSubstructMatch(q):
        return False

    def attrs(a):
        return a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsAromatic(), a.GetIsotope()

    for match in h.GetSubstructMatches(q, uniquify=False, maxMatches=100000, useChirality=True):
        if all(attrs(q.GetAtomWithIdx(i)) == attrs(h.GetAtomWithIdx(j)) for i, j in enumerate(match)):
            return True
    return False


def analyze(model, outcome, trace, uspto):
    task = outcome["task"]
    reply = trace["answer"]
    thought = re.search(r"<think>(.*?)</think>", reply, re.S).group(1)
    answer = re.search(r"<answer>(.*?)</answer>", reply, re.S).group(1).strip()
    first = canon(answer.split()[0]) if answer else ""
    strings = set(SPAN.findall(thought))
    valid = {canon(s) for s in strings} - {""}
    match = bool(first and first in valid)
    drafts = {s: canon(s) for s in strings if candidate(s)}
    assert len(drafts) == outcome["n_draft"] > 0
    assert outcome["corrupt_draft_dperf"] in (-1, 0) and outcome["all_wrong_cot_dperf"] in (-1, 0)
    r = dict(model=model, task=task, uid=outcome["uid"], n_draft=len(drafts),
             draft_flip=int(outcome["corrupt_draft_dperf"] == -1),
             fg_flip=int(outcome["all_wrong_cot_dperf"] == -1),
             legacy_single_span=int(match), original_stratum="", plot_stratum="")
    if task not in (RETRO, CAP):
        return r
    ref = canon(trace["gt"])
    product = canon(trace["question"]) if task == RETRO else ""
    assert ref and (product or task == CAP)
    # Correctness of the complete archived answer allows whitespace around dots.
    full = canon(".".join(s.strip() for s in answer.split(".")))
    archive_correct = full == ref
    if task == RETRO:
        data = uspto[str(trace["id"])]
        assert archive_correct == bool(int(data["retro_" + MODELS[model] + "_exact"]))
        r["patent_group"] = int(data["patent_group"])
    ref_parts = components(ref)
    raw_graphs = set(drafts.values())
    raw = set().union(*(components(s) for s in raw_graphs))
    reread_graphs = {expanded(s) for s in strings} - {""}
    reread = set().union(*(components(s) for s in reread_graphs))
    assert raw and raw <= reread
    joint = components(product) | ref_parts | components(first) | components(full)
    no_echo = archive_correct and not match and reread.isdisjoint(joint)
    whole = ref in raw_graphs
    complete = ref_parts <= raw
    r.update(archive_correct=int(archive_correct), archive_first_matches_ref=int(first == ref),
             n_ref_components=len(ref_parts), n_ref_found=len(ref_parts & raw),
             reference_in_one_candidate=int(whole), all_ref_detected=int(complete),
             each_ref_as_own_candidate=int(ref_parts <= raw_graphs),
             input_echo=int(bool(components(product) & raw)) if task == RETRO else "",
             additional_candidate_component=int(bool(raw - (ref_parts | components(product)))),
             additional_after_exclusions=int(bool(raw - joint)),
             reread_single_span=int(ref in reread_graphs),
             reread_all_ref=int(ref_parts <= reread), reread_n_ref_found=len(ref_parts & reread),
             reread_input_echo=int(bool(components(product) & reread)) if task == RETRO else "",
             reread_additional_component=int(bool(reread - (ref_parts | components(product)))),
             no_echo=int(no_echo))
    if task == RETRO and archive_correct:
        # These equivalences hold in the double-correct subset only.
        assert match == whole
        r["original_stratum"] = "single_span" if match else "distributed" if complete else "incomplete"
        r["plot_stratum"] = ("single_span" if ref in reread_graphs else
                             "distributed" if ref_parts <= reread else "incomplete")
    if task == CAP:
        typed = all(any(typed_subgraph(g, h) for h in ref_parts) for g in raw)
        r["typed_cap"] = int(typed)
        r["strict_cap"] = int(no_echo and typed)
    return r


def build():
    uspto = {"uspto_test_" + r["record"]: r for r in read("eval/extended/forward/uspto.csv")}
    assert len(uspto) == 5007
    rows, flow = [], []
    for model in MODELS:
        with Path(f"data/raw/drift_{model}.json").open() as f:
            raw = json.load(f)["per_example"]
        assert len(raw) == len({r["uid"] for r in raw})
        tasks = sorted({r["task"] for r in raw})
        for task in tasks:
            outcomes = [r for r in raw if r["task"] == task]
            replay = [r for r in outcomes if r["base_correct"] == 1]
            drafted = [r for r in replay if r["n_draft"] > 0]
            paired = [r for r in drafted if r.get("corrupt_draft_dperf") is not None
                      and r.get("all_wrong_cot_dperf") is not None]
            with gzip.open(f"data/responses/{model}/{task}/output.json.gz") as f:
                data = json.load(f)
            traces = {task + "|" + str(t["id"]): t for t in data}
            assert len(traces) == len(data)
            sample = [analyze(model, r, traces[r["uid"]], uspto) for r in paired]
            rows.extend(sample)
            flow.append(dict(model=model, task=task, drift_records=len(outcomes),
                             replay_correct=len(replay), replay_correct_with_draft=len(drafted),
                             missing_draft_outcome=sum(r.get("corrupt_draft_dperf") is None for r in drafted),
                             missing_fg_outcome=sum(r.get("all_wrong_cot_dperf") is None for r in drafted),
                             both_edits=len(paired), both_edits_archive_correct=(
                                 sum(r["archive_correct"] for r in sample) if task in (RETRO, CAP) else "")))
    return rows, flow


def audit(rows):
    root = Path("paper/rebuttal_2026-11/audit")
    uid = {(r["model"], r["uid"]): r for r in
           read(root / "round2_2026-12-15/checks/fig5_uid_reconstructed.csv")}
    extra = {(r["model"], r["task"] + "|" + r["id"]): r for r in
             read(root / "fig5e_2026-12-15/all_traces.csv")}
    assert len(rows) == len(uid) == len(extra) == 8853
    for row in rows:
        key = row["model"], row["uid"]
        a, b = uid[key], extra[key]
        assert (row["n_draft"], row["draft_flip"], row["fg_flip"], row["legacy_single_span"]) == (
            int(a["n_draft"]), int(a["draft_flip"]), int(a["group_flip"]), int(a["aligned_region_draft_copy"]))
        assert row["legacy_single_span"] == int(b["early"]) and row["draft_flip"] == int(b["flip"])
        if row["task"] in (RETRO, CAP):
            assert row["all_ref_detected"] == int(b["reference_complete"])
            assert row["reread_all_ref"] == int(b["expanded_ref_full"])
            assert row["additional_candidate_component"] == int(b["additional_vs_reference"])
            assert row["reread_additional_component"] == int(b["expanded_extra"])
            assert row["no_echo"] == int(row["archive_correct"] and not int(b["early"])
                                        and int(b["expanded_strict_only"]))
        if row["task"] == RETRO:
            assert row["archive_correct"] == int(a["archive_correct_table"])
            assert row["input_echo"] == int(a["product_echo"])
            assert row["n_ref_found"] == int(a["n_components_found"])
            assert row["reread_single_span"] == int(b["expanded_contains_whole"])
        if row["task"] == CAP:
            assert row["typed_cap"] == int(b["typed_cap"])
            assert row["archive_correct"] == int(b["archive_equals_ref"])
    print("Both earlier audits agree on all 8,853 paired records.")


def wilson(k, n):
    if not n:
        return "", "", ""
    p, z2 = k / n, Z**2
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n) / (1 + z2 / n)
    return round(100 * p, 6), round(100 * max(0, mid - half), 6), round(100 * min(1, mid + half), 6)


def summary(model, task, stratum, rows, classification):
    n = len(rows)
    pairs = Counter((r["draft_flip"], r["fg_flip"]) for r in rows)
    draft, fg = pairs[1, 0] + pairs[1, 1], pairs[0, 1] + pairs[1, 1]
    result = dict(model=model, task=task, stratum=stratum, n=n, draft_flips=draft, fg_flips=fg)
    for name, k in [("draft", draft), ("fg", fg)]:
        for tag, v in zip(("pct", "lo", "hi"), wilson(k, n)):
            result[name + "_" + tag] = v
    result.update(both_flip=pairs[1, 1], draft_only_flip=pairs[1, 0], fg_only_flip=pairs[0, 1],
                  neither_flip=pairs[0, 0], draft_minus_fg_pp=round(100 * (draft - fg) / n, 6) if n else "")
    if task == RETRO:
        result.update(input_echo_n=sum(r["input_echo"] for r in rows),
                      reread_input_echo_n=sum(r["reread_input_echo"] for r in rows),
                      reread_all_ref_n=sum(r["reread_all_ref"] for r in rows),
                      single_reactant_n=sum(r["n_ref_components"] == 1 for r in rows))
    result["classification"] = classification
    return result


def bootstrap(summary_row, rows):
    """Draw patents with replacement, retaining paired outcomes together."""
    groups = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        entry = groups[r["patent_group"]]
        entry[0] += 1
        entry[1] += r["draft_flip"]
        entry[2] += r["fg_flip"]
    x = np.array([groups[g] for g in sorted(groups)])
    n = len(x)
    rng = np.random.default_rng(SEED)
    stats = []
    for _ in range(REPS // 100):
        draws = rng.integers(n, size=(100, n), dtype=np.int32)
        denom, draft, fg = (x[:, i][draws].sum(axis=1) for i in range(3))
        stats.append(100 * np.column_stack((draft, fg, draft - fg)) / denom[:, None])
    bounds = np.percentile(np.vstack(stats), [2.5, 97.5], axis=0).T
    result = {k: summary_row[k] for k in ("model", "task", "stratum", "classification", "n",
                                         "draft_pct", "fg_pct", "draft_minus_fg_pp")}
    result["patent_groups"] = n
    for name, (lo, hi) in zip(("draft_pct", "fg_pct", "draft_minus_fg_pp"), bounds):
        result[name + "_cluster_lo"] = round(lo, 6)
        result[name + "_cluster_hi"] = round(hi, 6)
    return result


def summarize(records):
    rates, plot, original, cluster, controls = [], [], [], [], []
    for model in MODELS:
        rows = [r for r in records if r["model"] == model]

        def add(task, stratum, sample, figure=False, boot=False, classification="paired"):
            current = summary(model, task, stratum, sample, classification)
            rates.append(current)
            if figure:
                (plot if classification == "reread" else original).append(current)
            if figure or boot:
                cluster.append(bootstrap(current, sample))

        add("all_tasks", "paired", rows)
        for flag, tag in [(1, "legacy_match"), (0, "legacy_unmatched")]:
            add("all_tasks", tag, [r for r in rows if r["legacy_single_span"] == flag])
        for task in sorted({r["task"] for r in rows}):
            full = [r for r in rows if r["task"] == task]
            add(task, "paired", full)
            if task == TEXT:
                continue
            matched = [r for r in full if r["legacy_single_span"]]
            unmatch = [r for r in full if not r["legacy_single_span"]]
            add(task, "legacy_match", matched)
            add(task, "legacy_unmatched", unmatch)
            if task not in (RETRO, CAP):
                continue
            both = [r for r in full if r["archive_correct"]]
            add(task, "archive_and_replay_correct", both, boot=task == RETRO)
            clean = [r for r in both if r["no_echo"]]
            add(task, "no_echo", clean)
            if task == CAP:
                add(task, "strict_cap", [r for r in clean if r["typed_cap"]])
                controls.append(summary(model, task, "strict_cap_one_candidate",
                                        [r for r in clean if r["typed_cap"] and r["n_draft"] == 1],
                                        "paired"))
                continue
            covered = [r for r in unmatch if r["all_ref_detected"]]
            add(task, "legacy_unmatched_all_ref", covered)
            add(task, "legacy_unmatched_all_ref_extra", [r for r in covered if r["additional_candidate_component"]])
            add(task, "legacy_unmatched_all_ref_reread_extra", [r for r in covered if r["reread_additional_component"]])
            add(task, "legacy_unmatched_incomplete", [r for r in unmatch if not r["all_ref_detected"]])
            for method, field, found in [("original", "original_stratum", "n_ref_found"),
                                         ("reread", "plot_stratum", "reread_n_ref_found")]:
                for label in ("single_span", "distributed", "incomplete"):
                    part = [r for r in both if r[field] == label]
                    add(task, label, part, figure=True, classification=method)
                    for flag, tag in [(1, "_input_echo"), (0, "_no_input_echo")]:
                        add(task, label + tag, [r for r in part if r["input_echo"] == flag],
                            classification=method)
                    add(task, label + "_multi_reactant", [r for r in part if r["n_ref_components"] > 1],
                        classification=method)
                    if label == "incomplete":
                        add(task, "incomplete_some", [r for r in part if r[found] > 0], classification=method)
                        add(task, "incomplete_none", [r for r in part if r[found] == 0], classification=method)
            for table in (plot, original):
                assert sum(t["n"] for t in table if t["model"] == model) == len(both)
            # Original intervention included only product components vs extra structures.
            # Re-reading changes the grouping label, never the set of edited candidates.
            remaining = [r for r in both if r["plot_stratum"] == "incomplete"]
            for flag, tag in [(0, "input_only"), (1, "input_and_extra")]:
                sub = [r for r in remaining if r["input_echo"] and not r["n_ref_found"]
                       and r["additional_candidate_component"] == flag]
                controls.append(summary(model, task, "incomplete_original_" + tag, sub, "reread"))
            # Combine original match with expanded coverage for a separate sensitivity analysis.
            for label, case in [("original_unmatched_reread_complete", 1),
                                ("original_unmatched_reread_incomplete", 0)]:
                add(task, label, [r for r in both if not r["legacy_single_span"] and r["reread_all_ref"] == case],
                    classification="hybrid")
    return plot, original, rates + controls, cluster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print("RDKit", rdkit.__version__, "NumPy", np.__version__)
    records, flow = build()
    if args.audit:
        audit(records)
    plot, original, rates, cluster = summarize(records)
    expected = [(4577, 520, 262), (4276, 1366, 78)]
    assert [(r["n"], r["draft_flips"], r["fg_flips"]) for r in rates
            if r["task"] == "all_tasks" and r["stratum"] == "paired"] == expected
    assert len(plot) == 6
    write("plot.csv", plot)
    write("plot_original.csv", original)
    write("rates.csv", rates)
    write("paired.csv", records)
    write("eligibility.csv", flow)
    write("patent_bootstrap.csv", cluster)


if __name__ == "__main__":
    main()
