# Fig. 5e | Retrosynthesis draft candidates and coverage

This audit links each of the 4,653 plotted model responses to the exact character ranges of its original SMILES candidates. The cohort contains 2,189 Chem-R and 2,464 Faithful responses. Each has correct archived and unedited replay answers, at least one original candidate and recorded outcomes for both edits. The same prompt can occur for both checkpoints. Join on `model` and `uid`.

## What the archive establishes

The original procedure identified distinct strings with `find_draft_smiles` in `eval/cot_drift.py`. It attempted a graph mutation for each eligible string and used literal string replacement when a mutation succeeded. A recorded outcome means the routine returned at least one proposed mutation for that response. The archive contains the number of distinct candidates and the response-level outcome. It does not preserve which individual mutations succeeded, the replacement strings or a verified edit at a particular offset. No model generation or mutation sampling was performed in this audit.

## Tables

| File | Unit and interpretation |
|---|---|
| `Fig5e_candidates.csv` | 12,523 original occurrences representing 12,258 distinct strings counted within responses. Repeated appearances keep the same one-based `candidate_index`, assigned by order of first appearance. |
| `Fig5e_recovered.csv` | 4,735 additional occurrences recovered for the post hoc coverage analysis by trimming terminal periods or removing one enclosing pair of parentheses after any terminal periods. The original scanner did not select these occurrences as standalone candidates. |
| `Fig5e_embedded_literals.csv` | 1,286 additional literal matches within 895 responses. An original candidate can also appear inside a longer string, including a span recovered in the post hoc scan. These are possible sites of literal replacement in the unedited text. They do not enter the original candidate counts or the coverage calculation. |
| `Fig5e_responses.csv` | One row per checkpoint and prompt. Includes both strata, the archived count of distinct candidate strings, occurrence counts, coverage indicators, paired flip outcomes and the SHA-256 digest of the untrimmed reasoning text in UTF-8. |
| `Fig5e_summary.csv` | Six plotted groups. Counts sum the corresponding response columns. A flip is a change from a correct unedited replay to an incorrect answer. |
| `Fig5e_sources.json` | Input and code hashes and the audit RDKit version. |

Within each span table, `occurrence` is a one-based record number per response. All character offsets are zero-based, end-exclusive Python string indices. In span tables `trace_start:trace_end` slices the exact text between the first pair of reasoning delimiters, including any surrounding whitespace. `response_start:response_end` slices the entire saved `answer` field, including its markup. Both slices equal `smiles`. In the response table the two trace offsets locate the full reasoning span within the saved response.

## Graph comparisons

Canonical isomeric SMILES define graph identity. For a dot-separated span, `input_component` records any component matching a component of the input product. `precursor_component` records any component matching a reference reactant. `other_component` records any component matching neither. These three flags can overlap. They describe identity alone and give no mechanistic interpretation. `whole_input` and `whole_precursor_set` require an exact match of the complete graph or complete multicomponent string after canonicalization.

`original_stratum` uses the original candidates. `plot_stratum` adds the recovered occurrences. A single exact reference match takes precedence. Otherwise coverage is distributed if all distinct reference reactants appear across spans, or incomplete if any remains undetected. The second scan changes 263 group assignments without changing either intervention outcome. `input_echo` and `additional_candidate_component` indicate the presence of an input or other component anywhere in the original candidates. Columns prefixed `reread_` add the recovered spans.

## Reproduction

Run `python extract_spans.py --root PATH_TO_RELEASE` using the [MolReHallu code and data](https://github.com/phenixace/MolReHallu/tree/60b858a4818c1297bf613517515592c976df564e) with RDKit and the repository dependencies. The script rebuilds the cohort from the released response and drift files, checks each UID, candidate count and text range, and verifies the six group sizes and paired flip counts. An optional `--paired PATH_TO_PAIRED_CSV` compares every shared field against the independent Figure 5e table. All 4,653 rows passed this additional check. Use `--out DIRECTORY` to choose a separate output directory.
