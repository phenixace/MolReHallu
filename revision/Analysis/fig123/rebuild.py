"""Verify or reconstruct Figs. 1–3 and Supplementary Fig. 1 from the repository root."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

REV = Path("revision")
ORIGINAL = REV / "baseline"
PROTOCOL = ORIGINAL / "Analysis/protocol"
RETRO = "retrosynthesis"
MODELS = ["Chem-R", "Chem-R-Faithful", "ChemDFM-R", "ether-0", "DeepSeek-R1-Distill"]
STAGES = ["base-a", "SFT", *MODELS[:2]]
NAMES = ("Figure_1", "Figure_2", "Figure_3", "Supplementary_Figure_1")
COMPONENTS = ("IR", "IO", "ER", "EO")


def read_cohort():
    with (REV / "cohort.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 5007
    assert Counter(r["reason"] for r in rows) == {"keep": 4956, "duplicate": 6, "continuation": 23, "upstream_train": 22}
    assert all(bool(int(r["keep"])) == (r["reason"] == "keep") for r in rows)
    return {r["id"]: bool(int(r["keep"])) for r in rows}


def records(model, task):
    path, = Path("data/results", model, task).glob("*details*.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def counts(row, generic):
    er = row["details"].get("ER", {})
    return tuple(sum(x not in generic for x in (er.get(key) or []))
                 for key in ("verified_fgs", "fabricated_fgs"))


def sum_other_task_rates(model, generic):
    rates = []
    for path in sorted(Path("data/results", model).iterdir()):
        if not path.is_dir() or path.name == RETRO:
            continue
        vf = np.array([counts(r, generic) for r in records(model, path.name)])
        supported, unsupported = vf.sum(axis=0)
        rates.append(unsupported / (supported + unsupported))
    assert len(rates) == 11
    return sum(rates)


def entropy(frame):
    """Each saved prompt entropy is rounded before averaging over a task."""
    observed = frame["entropy_nats"]
    for clusters, h, k in zip(frame.cluster_sizes, observed, frame.extracted):
        sizes = [int(x) for x in str(clusters).split("|") if x]
        assert k == sum(sizes) and round(-sum(x/k*math.log(x/k) for x in sizes), 4) == h
    return round(float(observed.mean()), 4)


def recompute(cohort):
    cats = pd.read_csv(PROTOCOL / "Verifier_categories.csv")
    generic = set(cats.loc[cats.status == "generic", "category"])
    assert len(generic) == 6
    draws = pd.concat([pd.read_csv(PROTOCOL / name, keep_default_na=False)
                       for name in ("Archive_clusters.csv", "Faithful_draws.csv")])
    draws = draws.loc[draws.task == RETRO].set_index(["model", "id"])
    assert draws.index.is_unique and len(draws) == 5007 * 5
    out = []
    for model in ["base-a", "SFT", *MODELS]:
        values = []
        for rec in records(model, RETRO):
            v, f = counts(rec, generic)
            components = {k.split("_")[0]: x for k, x in rec["hallucination_scores"].items()}
            values.append(dict(id=rec["id"], exact=int(bool(rec["exact_match"])), supported=v,
                               unsupported=f, length=rec["reasoning_length"],
                               aggregate=rec["overall_hallucination_score"], **components))
        frame = pd.DataFrame(values).set_index("id")
        assert frame.index.is_unique and set(frame.index) == set(cohort)
        if model in MODELS:
            frame = frame.join(draws.loc[model][["entropy_nats", "extracted", "cluster_sizes"]])
            assert frame.entropy_nats.notna().all()
        if model in STAGES:
            others = sum_other_task_rates(model, generic)
        for name, d in [("baseline", frame), ("retained", frame.loc[frame.index.map(cohort)])]:
            n = len(d)
            zero = d.ER == 0
            v, f = int(d.supported.sum()), int(d.unsupported.sum())
            rate = f / (v + f)
            x = dict(model=model, cohort=name, n=n, correct=int(d.exact.sum()),
                     performance=100*d.exact.mean(), n_zero=int(zero.sum()),
                     perf_zero=100*d.exact[zero].mean(), perf_positive=100*d.exact[~zero].mean(),
                     zero_pct=100*zero.mean(), supported=v, unsupported=f, precision=100*(1-rate),
                     mean_length=d.length.mean(), overall=d["aggregate"].mean(),
                     **{c: d[c].mean() for c in COMPONENTS})
            if model in MODELS:
                x["entropy_nats"] = entropy(d)
                x["n_k_ge_2"] = int((d.extracted >= 2).sum())
            if model in STAGES:
                x["stage_pct"] = 100*(others+rate)/12
            out.append(x)
    return pd.DataFrame(out).set_index(["model", "cohort"])


def put(ws, index, start, values):
    for j, v in enumerate(values, start=start):
        ws.cell(index, j).value = v.item() if isinstance(v, np.generic) else v


def read(ws):
    rows = list(ws.values)[1:]
    return pd.DataFrame(rows[1:], columns=rows[0]).set_index(rows[0][0])


def same(x, y):
    np.testing.assert_allclose(np.asarray(x, dtype=float), np.asarray(y, dtype=float), rtol=0, atol=1e-8)


def build(stats):
    books = {name: load_workbook(ORIGINAL / "Source_Data" / ("Source_Data_"+name+".xlsx"))
             for name in NAMES}
    a, b, c, supp = books.values()
    for book in books.values():
        guide = book["Figure guide"]
        for row in guide:
            for cell in row:
                text = cell.value
                if not isinstance(text, str):
                    continue
                if text.startswith("Source    "):
                    text = "Source    MolReHallu    /    revision/cohort.csv and revision/Analysis/fig123/rebuild.py"
                cell.value = text.replace("16,107", "16,056").replace("5,007", "4,956")
    supp["Task data"]["A1"] = "Supplementary Figure 1a,b    /    Task scores and mean ER on the retained records"
    task_rows = [(a["Task scores"], 1, 2, 3, "f1"), (b["Task measurements"], 1, 3, 4, "f2"),
                 (c["Task families"], 1, 2, 3, "f3"), (supp["Task data"], 3, 2, 5, "s1")]
    for ws, mcol, tcol, start, label in task_rows:
        updated = 0
        for i in range(3, ws.max_row+1):
            if ws.cell(i, tcol).value != RETRO:
                continue
            model = ws.cell(i, mcol).value
            for cohort in ("baseline", "retained"):
                r = stats.loc[model, cohort]
                n, zero = int(r.n), int(r.n_zero)
                row = {
                    "f1": [n, round(r.performance, 4), *(round(r[x], 4) for x in COMPONENTS)],
                    "f2": [n, round(r.ER, 4), r.entropy_nats, round(r.overall, 4), round(r.precision, 4),
                           round(r.mean_length, 4), int(r.supported), int(r.unsupported)],
                    "f3": [n, zero, n-zero, round(r.perf_zero, 4), round(r.perf_positive, 4), round(r.zero_pct, 4)],
                    "s1": [n, round(r.performance, 4), round(r.ER, 4)]
                }[label]
                if cohort == "baseline":
                    same(row, [ws.cell(i, j).value for j in range(start, start+len(row))])
                else:
                    put(ws, i, start, row)
            updated += 1
        assert updated == 5
    # Fig. 1 has fixed component weights. Fig. 2 averages the active-weight
    # score from each response. Use the precision recorded on the task sheets.
    f1 = read(a["Task scores"])
    weights = read(a["Component weights"]).iloc[:, -1].to_numpy()
    same(weights, [.15, .25, .25, .35])
    for sheet in ("Model scores", "Score composition"):
        ws = a[sheet]
        for i, m in enumerate(read(ws).index, 3):
            block = f1.loc[m]
            assert len(block) == 12
            terms = weights * block[list(COMPONENTS)].mean().to_numpy()
            total = terms.sum()
            row = [total, block.Performance.mean(), *terms] if sheet == "Model scores" else 100*terms/total
            put(ws, i, 2, row)
    f2 = read(b["Task measurements"])
    ws = b["Model means"]
    for i, m in enumerate(read(ws).index, 3):
        group = f2.loc[m]
        assert len(group) == 12
        put(ws, i, 2, [group["Semantic entropy (nats)"].mean(), group["Error score (active weights)"].mean(),
                       group["Mean ER"].mean(), 100-group["Specific category precision (%)"].mean(),
                       group["Trace length (characters)"].mean()])
    means = read(ws)
    b["Model correlation"].cell(3, 2).value = float(means.iloc[:, 0].corr(means.iloc[:, 1]))
    ws = b["Training stages"]
    assert [ws.cell(i, 2).value for i in range(3, 7)] == [
        "Llama-3.1-8B-Instruct-base", "Chem-R-SFT", *MODELS[:2]]
    for i, m in enumerate(STAGES, 3):
        old, new = stats.loc[m, "baseline"], stats.loc[m, "retained"]
        n = ws.cell(i, 3).value
        same([n, ws.cell(i, 4).value], [16107, old.stage_pct])
        # Only retrosynthesis changes. Retain the exact weighted contribution
        # from the other eleven tasks, including the sentence-level BLEU score.
        kept = int(n-old.n+new.n)
        perf = (ws.cell(i, 5).value*n-100*(old.correct-new.correct))/kept
        put(ws, i, 3, [kept, new.stage_pct, perf])
    print("Fig. 2b Pearson r", b["Model correlation"].cell(3, 2).value)
    return books


def compare(calc, reference):
    assert calc.sheetnames == reference.sheetnames
    for sa, sb in zip(calc, reference):
        target = list(sb.values)
        source = list(sa.values)
        assert len(target) == len(source)
        for i, (x, y) in enumerate(zip(source, target), 1):
            assert len(x) == len(y)
            for j, (xx, yy) in enumerate(zip(x,y), 1):
                if isinstance(xx, (float, int)):
                    assert math.isclose(xx, yy, rel_tol=1e-12, abs_tol=1e-12), (sa.title,i,j,xx,yy)
                else:
                    assert xx == yy, (sa.title,i,j,xx,yy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Write a fresh Source_Data and Analysis/fig123 tree here. By default check the released files.")
    args = p.parse_args()
    stats = recompute(read_cohort())
    books = build(stats)
    if args.out:
        (args.out/"Analysis/fig123").mkdir(exist_ok=True, parents=True)
        (args.out/"Source_Data").mkdir(exist_ok=True, parents=True)
        stats.to_csv(args.out/"Analysis/fig123/retrosynthesis.csv", float_format="%.12g")
    else:
        table = pd.read_csv(REV/"Analysis/fig123/retrosynthesis.csv", index_col=[0,1])
        pd.testing.assert_frame_equal(table, stats, check_dtype=False, rtol=1e-10, atol=1e-10)
    for key, wb in books.items():
        path = (args.out or REV) / "Source_Data" / ("Source_Data_"+key+".xlsx")
        if args.out:
            wb.save(path)
        compare(wb, load_workbook(path, data_only=True))
        print("Verified", path.name)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
