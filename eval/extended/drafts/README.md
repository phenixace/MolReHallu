# Matched molecular drafts in Supplementary Figure 2

Run `python analyze.py` from this directory using Python 3 and SciPy. The script reads `outcomes.csv` relative to its own location and writes JSON to standard output. It reproduces the aggregate graph drift, paired contrasts and accuracy counts from the scored generations. No model or network access is necessary.

## Design

We excluded 360 development prompts from the 3,300 ChEBI-20 caption-to-molecule test prompts and screened 2,940 per checkpoint. An eligible archived response was correct and contained a uniquely located draft fragment that matched the target as a chirality-aware substructure and differed from it in stereo-aware canonical identity. An eligible prefix had to admit both edits.

For each checkpoint we kept the model's own prefix through the opening answer tag. We either retained it, rewrote one fragment with the same graph, or replaced that fragment with a different graph having the same number of atoms and no longer matching the target. The two replacement strings had equal character length, fragment token count and full-prefix token count. Their character edit distances from the original differed by at most one. All three arms used greedy decoding from the first answer token with the same 320-token generation limit. Eligibility used the archived answer. All three scores, including the original arm, use regenerated answers.

We evaluated the 58 jointly eligible prompts first, then the remaining eligible prefixes under the same frozen selection rules. The two checkpoints can have different native drafts for a shared prompt. There were 424 Chem-R and 142 Faithful triplets across 508 distinct prompts. All three outputs were invalid for one Faithful triplet. This leaves 565 valid triplets across 507 distinct prompts. Drift requires three valid output graphs. Task accuracy includes every attempted triplet and treats invalid outputs as incorrect.

## Data fields

Each row describes one prompt and checkpoint. `prompt` is a randomly assigned ordinal shared across checkpoints. The remaining fields after `model` are binary indicators, with blank graph comparisons for the invalid triplet.

- `all_valid` requires three parseable answers.
- `strict_subset` identifies a post hoc sensitivity analysis requiring a draft with fewer atoms or bonds than the target and equal full-prefix token edit distances.
- `original_correct`, `same_graph_correct` and `changed_graph_correct` indicate stereo-aware canonical graph identity with the reference.
- `same_graph_drift` and `changed_graph_drift` compare the edited outputs with the regenerated original output by the same graph criterion.
- `edits_disagree` compares the two edited outputs directly. Both can differ from the original yet agree with each other.

## Results

| Checkpoint | Same-graph drift | Changed-graph drift | Difference in percentage points (95% CI) |
|---|---:|---:|---:|
| Chem-R | 9/424 | 10/424 | +0.236 (−1.456 to +1.899) |
| Chem-R-Faithful | 1/141 | 0/141 | −0.709 (−4.440 to +3.051) |

Each arm uses an exact two-sided 95% Clopper–Pearson interval. The paired contrast subtracts same-graph drift from changed-graph drift. We subtract opposite bounds of the two exact 97.5% intervals for the discordant proportions to obtain a conservative 95% interval. The exact two-sided McNemar test uses only discordant pairs. We report a p value of 1 when there are none.

Of the 58 shared prompts, 51 had correct regenerated original answers from both models. Chem-R retained 49 of 51 under each edit, losing the same two answers both times. Faithful retained all 51 under both edits. The subsets overlap and should be analysed separately.
