# Additional analyses for Chemical Chain-of-Thought Functions as a Hallucination-Prone Molecular Scratchpad

The [revision index](../README.md) lists inputs and automated checks for v1.1.2. The archived benchmark and original detector are at [MolReHallu, 60b858a](https://github.com/phenixace/MolReHallu/tree/60b858a4818c1297bf613517515592c976df564e). The revised article and its Source Data workbooks give the figure values for this revision. The original plotting inputs use earlier conventions, including a repeated-sampling series from a different checkpoint for Faithful. Fig. 2b now reports all five checkpoints. We drew ten new responses per prompt from the evaluated Chem-RF checkpoint (step 936). Its hallucination scores are unchanged.

## Table checks without model weights

Run the commands below inside the extracted analysis folder. The first command takes the path to the folder containing Supplementary Tables 1 and 2. The checks use Python, openpyxl, NumPy and pandas.

    python verify_comparisons.py ../Source_Data
    python protocol/verify_tables.py
    python protocol/validate_entropy.py
    python blind/reproduce.py
    python fig4a/summarize.py

The protocol directory contains the frozen vocabulary, alias patterns, structural queries, class rules, input digests, caption and boron checks, training file fingerprint, sample denominators and entropy sensitivities. The scoring directory contains the intermediate sentence exclusions, absence checks and response flow counts used in Supplementary Table 2. The blind directory includes the exact instructions and response schema, the analysis plan, the paired counts and the calibration matrix in the accompanying documentation. The formal study used model judgments. Only aggregate agreement is supplied for the separate human calibration. Input and label hashes record the freeze order. No API credentials, private reasoning or reviewer correspondence are required to use the files.

## Checks against the release

The [cohort](../cohort.csv) selects 4,956 reactions for all reported comparisons. See the [figure instructions](FIGURES.md) and [training-stage checks](fig123/) for the updated panels. Set ANALYSIS to the absolute path of this folder and switch to the root of the release. Use the repository's analysis dependencies, including RDKit. Work on a copy as the following scripts regenerate their CSV outputs.

    python "$ANALYSIS/scoring/score_checks.py"
    python "$ANALYSIS/fig5e/rebuild.py"
    python "$ANALYSIS/spans/extract_spans.py" --root . --paired "$ANALYSIS/fig5e/paired.csv"

For Fig. 5e the original draft candidates are reconstructed from archived traces. A candidate range is not evidence that the random mutation at that range succeeded. The coverage analysis includes a separate second pass for punctuation. It leaves the response-level edit outcomes unchanged.

## Attribution

The fig4a directory contains matched records and answer log probabilities for the input and trace substitutions. The fig6 directory contains response-level score summaries for all four models, with token-level data for the displayed examples. These are sufficient to reconstruct the updated summaries in Figs. 4c, 5d and 6. To regenerate the tables from the release root, set ANALYSIS as above and run

    PYTHONPATH="$ANALYSIS:$PWD" python "$ANALYSIS/fig6/summarize_replay.py"

The eval directory supplies the span definitions and replay code. The archived summaries can be checked without rerunning the models. Recomputing the gradients requires the corresponding checkpoints, tokenizers and GPU resources. The prompt templates were reconstructed. The original fully rendered prompts were not archived for every response.

All scripts assume trusted local files. No generation, network access or training is needed for the checks listed above.

## Checks of early answers and matched edits

Chem-RF denotes Chem-R-Faithful. Archive identifiers are unchanged. Fig. 5d describes the archived molecular output. Fig. 5e uses correct archived and replayed retrosynthesis answers with both edit outcomes.

* Run python fig5e/early_5d.py /path/to/MolReHallu with the archived responses and RDKit to reproduce the counts of other structures in Supplementary Note 4. The rows labelled all and molecular_output are overlapping totals. A different graph may be an input molecule or an individual reactant.
* Run python fig5e/paired_coverage_check.py to check the six groups in Fig. 5e against the span and replay tables. Percentages use each model's own eligible traces. The additional complete and no_component rows are overlapping summaries. The recorded outcome is for the joint intervention.
* ChemIQ_ER_check contains model-level flags by reaction and representation, with the hash of the frozen archive in summary.json. The 72 predictions per model cover 36 reactions. MolEdit_check contains 1,500 edits per model and the subset comparison on 772 prompts where both models met the group-count and scaffold criteria. Its script runs from the repository root.
* equivalent_smiles.csv records both fragment SMILES and the sets returned by the graph verifier for each eligible model and prompt in Supplementary Fig. 2. Fragment pairs may recur. This check uses the fragments before generation. Output validity is reported separately in the figure.
