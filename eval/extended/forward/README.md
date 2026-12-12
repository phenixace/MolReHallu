# Paired reaction evaluation

Run `python eval/extended/forward/analyze.py` from the repository root, or run
`python analyze.py` in this directory. Python and NumPy suffice. It prints JSON
summaries from the two numeric CSV files. No network, model weights or original
text are needed.

## USPTO-50k

The last 5,007 records of the USPTO-50k source file (Liu et al., 2017, see
[data loaders](../../../data_loaders.py)) were evaluated in both directions.
Chem-R had prior exposure to forward prediction. All 20,000 reaction examples in
Chem-R-Faithful's continuation training were retrosynthetic. The holdout applies
to the direction of prediction during that stage. It does not imply that every
reaction graph was unseen.

Each row of `uspto.csv` links outputs for the same reaction. `record` is a
zero-based row index and `patent_group` an anonymous integer for resampling.
Columns combine direction (`forward`, `retro`), model (`chemr`, `faithful`) and
one of these outcomes.

- `exact` indicates a stereo-aware product match or an exact reactant-set match.
- `er` is the detector score. A positive value flags at least one unsupported
  category. Forward verification checks the input reactants and predicted product.
- `specific` and `unsupported` count distinct specific categories and their
  unsupported subset. The ER check also covers generic categories.
- `trace` records whether a reasoning span was extracted. All-record rates retain
  missing traces.

The analysis pairs checkpoints within each direction. It computes the all-record
and jointly correct cohorts separately. Intervals use 10,000 paired bootstrap
draws over patent groups with replacement, retaining all rows in a sampled group.
Differences are Faithful minus Chem-R in percentage points. Among 3,565 jointly
correct forward predictions, 2,044 Chem-R and 299 Faithful traces were flagged
(difference −48.95 points, 95% interval −50.77 to −47.18).

## ChemIQ

ChemIQ (`oxpig/ChemIQ@63826f64990802e87f1b11b9192606a20838d522`)
provided 45 reaction events. One per class was reserved for format development.
Each row of `chemiq.csv` represents one of the 36 remaining events (`event`).
Each model received canonical and randomized reactant SMILES. `same_prompt`
marks identical strings. Each model and representation has three indicators,
`valid` for a parseable product, `exact` for stereo-agnostic graph equality and
`stereo` for stereo-aware equality. Both checkpoints recovered 17 of 72 products
under the primary stereo-agnostic criterion. The 72 predictions pair two input
representations per event.

## Scoring additional outputs

With RDKit and the repository's detector dependencies installed, run
`python eval/extended/forward/score.py < predictions.jsonl` from the repository
root. Each line is a JSON object with `task` (`forward`, `retro` or `chemiq`),
`raw` (complete generated response) and `reference` (target SMILES). For USPTO,
include `given` (the input side of the reaction). The script emits one numeric
result per line. It does not generate answers. The CSV files contain derived
outcomes only.
