# Figure 5e | Draft replacement by reactant coverage

This post hoc analysis groups existing intervention outcomes. No prefix was changed or decoded again. The archived records identify the outcome of each joint intervention, without identifying which individual span caused a flip.

## Reproduction

Run from the repository root with Python 3, RDKit 2026.03.1 and NumPy 2.4.4.

```sh
python3 -B revision/Analysis/fig5e/rebuild.py
```

The script reads the two checkpoints’ `data/raw/drift_*.json`, `data/responses/<model>/<task>/output.json.gz` and `eval/extended/forward/uspto.csv`. It regenerates six CSVs beside the script. All 8,853 paired records passed the additional internal alignment audit. The optional audit inputs are not required for the default analysis. The historical per-UID Figure 5e worksheet was unavailable.

## Eligibility and outcome

Each model and task has its own denominator. Start from archived drift records where the unedited prefix replay was correct, the original detector found at least one draft and both edits had scored outcomes. A flip means that the edited replay was incorrect. The two edits are paired by model and UID. The draft operation attempted a molecular substitution for each distinct detected string and applied successful substitutions with global string replacement. The functional-group operation attempted to replace the first matched synonym of each detected specific group. The stored outcomes are `corrupt_draft_dperf` and `all_wrong_cot_dperf`, respectively. A value of −1 denotes a flip.

The revised panel additionally requires a correct archived retrosynthesis answer. After stripping spaces around component delimiters, the canonical complete answer must match the reference with stereochemistry retained. This agrees with the released reaction labels. The denominators fall from 2,383 to 2,189 for Chem-R and from 2,499 to 2,464 for Faithful. These are within-checkpoint comparisons. The two checkpoints have different eligible records.

## Coverage and sensitivity analyses

The original draft detector requires a parseable SMILES-like span with at least six characters, a structural marker and at least four atoms. For the revised panel, an additional reading tries stripping trailing periods and one pair of enclosing parentheses if needed, retaining the same thresholds. This changes only the coverage labels. Count distinct, stereo-aware canonical reference components, ignoring order and multiplicity.

| Stratum | Rule, applied in order | Chem-R, draft / FG flips out of n | Faithful, draft / FG flips out of n |
|---|---|---:|---:|
| `single_span` | One span matches the complete reference | 56 / 15 of 427 | 279 / 11 of 697 |
| `distributed` | All reference components detected without a single full match | 172 / 41 of 1,074 | 775 / 7 of 1,495 |
| `incomplete` | At least one reference component remains undetected | 94 / 60 of 688 | 99 / 5 of 272 |

In the last group, original draft candidates included the input product in 677/688 and 269/272 records. After excluding every detected product, reference and archived-answer component, only five and zero records remained. The figure measures sensitivity to the joint edit. It cannot isolate a local fragment or establish chemical relevance. The single-span group also contains many single-reactant references (388/427 and 629/697).

For text-to-molecule generation, `strict_cap` requires correct archived and replayed answers, no single-span match, no complete reference or archived component even after punctuation cleanup, and every original candidate component to be a proper subgraph of a target component. Each embedding must have fewer atoms or bonds, respect chirality and match element, charge, aromaticity and isotope. Draft and functional-group flips were 11 and 13 of 286 for Chem-R, and 1 and 7 of 137 for Faithful. Free-text `mol2cap` uses the recorded token Jaccard threshold of 0.5 and is reported separately.

## Data tables

| File | Contents |
|---|---|
| [plot.csv](plot.csv) | Six rows for the revised panel after punctuation cleanup. |
| [plot_original.csv](plot_original.csv) | Same paired outcomes and double-correct filter, grouped using only the original detector. |
| [patent_bootstrap.csv](patent_bootstrap.csv) | Within each model and stratum, resample the observed patent groups with replacement, retaining all their paired rows. Percentile 95% intervals for both rates and the paired difference use 10,000 draws and NumPy seed 20261216. Select `classification=reread` for the revised panel. |
| [rates.csv](rates.csv) | All tasks and overlapping sensitivity subsets. Select by model, task, classification and stratum. `incomplete_none` permits product echoes but excludes all reference components under the stated detector. `no_echo` also excludes the product after rereading. |
| [eligibility.csv](eligibility.csv) | Sequential denominators and missing edit counts for each task. |
| [paired.csv](paired.csv) | Model, UID, paired binary outcomes, coverage flags and anonymous patent groups. Empty fields indicate inapplicable or unassessed values. `input_echo` always uses the original detector. |

Rates and bounds are percentages. Columns ending in `_lo` and `_hi` in the two plot tables and rates table are two-sided 95% Wilson intervals treating rows as independent. The separate bootstrap table accounts for patent clustering. Differences are draft minus functional-group rate in percentage points. Empty rates indicate zero eligible records.

The pooled `legacy_match` and `legacy_unmatched` rows reproduce the old aggregation for reconciliation only. That flag compared the first whitespace-delimited archived answer token against any parseable span of at least six characters. A negative flag does not establish absence of the answer. The revised panel uses full reference coverage on the double-correct retrosynthesis subset.
