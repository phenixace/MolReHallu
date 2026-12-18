"""Recalculate entropy and trace summaries for the retained reaction records.

Run from the project root. Uses the original cluster sizes, with the task
weighting and four-decimal rounding conventions of the underlying study.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics as st

import pandas as pd
import numpy as np

RETRO = "retrosynthesis"
FAITHFUL = "Chem-R-Faithful"


def update(root, baseline, cohort, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with cohort.open(newline="") as stream:
        keep = {r["id"] for r in csv.DictReader(stream) if r["keep"] == "1"}
    assert len(keep) == 4956

    def table(name):
        return pd.read_csv(baseline / (name + ".csv"), dtype={"id": str},
                           float_precision="round_trip")

    def save(d, name):
        d.to_csv(dest / (name + ".csv"), index=False)

    def retained(name):
        d = table(name)
        out = d[(d.task != RETRO) | d.id.isin(keep)].copy()
        assert (out.groupby("model").size() == 16056).all()
        for _, model in out[out.task == RETRO].groupby("model"):
            assert len(model) == len(keep) and set(model.id) == keep
        save(out, name)
        return out

    den = retained("Entropy_by_prompt")
    draws = retained("Faithful_draws")
    old = retained("Archive_clusters")
    all_draws = pd.concat([draws, old], ignore_index=True)
    original = table("Entropy_by_task")
    history = table("Archive_recheck")
    lengths = table("Trace_lengths")
    conditional = table("Conditional_entropy")
    sensitivity = table("Entropy_sensitivity")
    for n, row in original[original.task == RETRO].iterrows():
        model = row.model

        def mask(t):
            return (t.model == model) & (t.task == RETRO)

        x = den.loc[mask(den)]
        replay = all_draws.loc[mask(all_draws)]
        assert len(replay) == len(x) == len(keep)
        mu = round(float(replay.entropy_nats.mean()), 4)
        strict_mu = float(x.strict_reactant_entropy.mean())
        extracted = x.extracted
        n2 = int((extracted >= 2).sum())
        variables = dict(n_prompts=len(x), attempts=10 * len(x),
                         extracted=extracted.sum(), fewer_than_two=len(x)-n2,
                         mean_nats=mu, strict_reactant_nats=strict_mu)
        for i in range(11):
            variables["k"+str(i)] = (extracted == i).sum()
        for k, v in variables.items():
            original.loc[n, k] = v

        src = root / "data/results" / model / RETRO
        with gzip.open(next(src.glob("*details*.gz")), "rt") as handle:
            records = [q for q in map(json.loads, handle) if str(q["id"]) in keep]
        assert len(records) == len(keep)
        chars = [q["reasoning_length"] for q in records]
        lengths.loc[mask(lengths), ["n", "empty", "mean_characters", "published_task_mean"]] = [
            len(chars), chars.count(0), st.mean(chars), round(st.mean(chars), 4)]
        overall = round(st.mean(q["overall_hallucination_score"] for q in records), 4)
        sensitivity.loc[mask(sensitivity), ["n_prompts", "n_k_ge_2", "mean_nats",
                                          "approx_mean_k_ge_2", "strict_mean", "overall"]] = [
            len(x), n2, mu, mu*len(x)/n2, strict_mu, overall]
        if model != FAITHFUL:
            # The four original models had exact task-mean agreement on
            # retrosynthesis. Apply the same subset to the saved clusters.
            assert history.loc[mask(history), "delta_nats"].item() == 0
            history.loc[mask(history), ["recheck_nats", "archived_nats"]] = mu
        if mask(conditional).any():
            raw = json.loads((root / "data/raw" / f"condsent_{model}.json").read_text())
            values = [r for r in raw["per_example"] if r["task"] == RETRO and
                      r["uid"].split("|")[-1] in keep and r.get("ig_swap") is not None]
            assert len({r["uid"] for r in values}) == len(values)
            conditional.loc[mask(conditional), ["eligible_pairs", "swap_minus_real_nats"]] = [
                len(values), st.mean(r["ig_swap"] for r in values)]
    save(original, "Entropy_by_task")
    save(history, "Archive_recheck")
    save(lengths, "Trace_lengths")
    save(conditional, "Conditional_entropy")
    save(sensitivity, "Entropy_sensitivity")
    means = sensitivity.groupby("model")[["mean_nats", "approx_mean_k_ge_2", "strict_mean", "overall"]].mean()
    means.to_csv(dest / "Entropy_model_means.csv")
    info = json.loads((baseline / "Faithful_sampling.json").read_text())
    info.update(draws=len(draws) * 10, extracted=int(draws.extracted.sum()),
                fewer_than_two=int((draws.extracted < 2).sum()),
                token_limit=int(draws.length_limit.sum()),
                completion_tokens=int(draws.completion_tokens.sum()),
                correlation=means.corr().overall.iloc[:3].to_dict(),
                means=means.to_dict(orient="index"),
                cohort="Worker counts and batch digests describe the original full runs. "
                       "Summary values and released draw rows use the retained prompts in cohort.csv. "
                       "Order is the original decoding order, so omitted records leave gaps.")
    (dest / "Faithful_sampling.json").write_text(json.dumps(info, indent=2) + "\n")
    print(original.groupby("model")[["n_prompts", "attempts", "extracted", "fewer_than_two"]].sum())
    print(means)
    print(info["correlation"])


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    root = Path.cwd()
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--root", type=Path, default=root)
    options.add_argument("--baseline", type=Path, default=root/"revision/baseline/Analysis/protocol")
    options.add_argument("--cohort", type=Path, default=root/"revision/cohort.csv")
    options.add_argument("--out", type=Path, default=here)
    args = options.parse_args()
    update(args.root, args.baseline, args.cohort, args.out)
