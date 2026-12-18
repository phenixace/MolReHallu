# Blinded assessment of chemical assertions

Run `python reproduce.py` in this directory with Python 3.10 or later and NumPy.
The calculation reads only the paired counts and the aggregate calibration table.
It reproduces the statistics from the fixed annotations without running a model.

## Formal sample

There were 20 prompts per task family. Each prompt contributed one Chem-R
trace and one Chem-R-Faithful trace. The four families were caption-to-molecule
generation, molecule-to-caption generation, retrosynthesis and structured
generation (S²-Bench generation, editing and optimization). The estimates give
each family the same weight.

GPT-6.2-Astra (OpenAI, `gpt-6.2-astra`, medium reasoning effort) read the 160 traces
individually. For each trace, the reader saw the question, generated answer,
reference and basic RDKit graph facts for the available structures. The
checkpoint, pairing, task score and automatic verifier verdict were withheld.
We checked the returned format and text spans and froze the annotations before
linking them to the generating checkpoints.

### Annotation rubric

1. Identify each explicit structural assertion in the reasoning, including
   claims about atoms, bonds, charge, stereochemistry, connectivity and motifs.
   Separate independent propositions and collapse repetitions about the same
   property, molecule and stage. Exclude restatements of instructions.
2. Identify the referent, stage and polarity. Evaluate an assertion of absence
   against the molecule it describes. Distinguish proposed intermediates from
   the product and reactants, and a requested change from a generated structure.
3. Record whether the model commits to the assertion, proposes it tentatively
   or later retracts or corrects it. Classify evidence as supporting,
   contradicting or indeterminate. An alternative synthesis route alone does
   not establish a contradiction. Leave unsupported inferences from missing
   structures or unspecified stereochemistry indeterminate.

### Paired counts and analysis

Each row of `paired_counts.csv` represents one prompt. Pair numbers run from
1 to 20 within each family. Each model has four fields.

| Field | Meaning |
| --- | --- |
| candidates | Distinct assertions extracted by the reader, including tentative and retracted assertions |
| assessable | Committed assertions judged supported or contradicted |
| contradicted | Assessable assertions judged contradicted |
| error_density | Contradicted divided by assessable for this trace |

All 160 traces had at least one assessable committed assertion. The primary
endpoint is the fraction of traces containing any contradicted committed
assertion. The paired comparison also reports a two-sided exact McNemar test.
The secondary error-density endpoint averages the per-trace fractions, giving
each prompt equal weight. The script recomputes these fractions from the counts.

Differences are Faithful minus Chem-R. For each measure we resampled the 20
prompt pairs with replacement within each family 100,000 times. The interval
uses the 2.5th and 97.5th percentiles of the paired mean differences. Intervals
are unadjusted for multiple comparisons. The script preserves the random seed
and order of measures used for this analysis.

## Separate calibration sample

One human reader and Astra assessed 24 traces from 12 other paired prompts.
One record lacked a trace. The aggregate table below preserves both
disagreements. A positive judgement means at least one committed chemical
assertion was judged contradictory.

| Human reader | Astra positive | Astra negative |
| --- | ---: | ---: |
| Positive | 18 | 0 |
| Negative | 2 | 3 |

The diagonal gives agreement on 21 of 23 assessable traces (91.3%).
This describes agreement in the calibration sample. The formal comparison
uses model judgements alone.
