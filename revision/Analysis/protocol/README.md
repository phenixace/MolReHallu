# MolReHallu measurement protocol

The tables document the verifier at [release 60b858a](https://github.com/phenixace/MolReHallu/tree/60b858a4818c1297bf613517515592c976df564e). The sensitivity analyses reuse saved outputs. They leave the training reward, model weights and primary scores unchanged. Prompt-level tables join on `model`, `task` and `id`. Pair the two checkpoints by task and ID.

The analyses use 4,956 retained reaction records and 16,056 prompts per checkpoint. The 5,007 original reaction records remain in the generation archives. The file [cohort.csv](../../cohort.csv) gives the decision for each reaction ID. The [earlier protocol data](../../baseline/Analysis/protocol/) retain the unfiltered counts.

## Verifier

- `Verifier_categories.csv` gives all 99 RDKit SMARTS queries. The 93 specific and six generic categories enter ER. Only specific categories enter the reward for verified detail.
- `Verifier_aliases.csv` lists all 231 entries with their exact regular expressions. The code lowercases text, trims it and collapses whitespace. It counts distinct categories once per response. A mention can match several categories.
- `Verifier_classes.csv` gives nine additional molecular-class hints for cap2mol. A hint already present in the structural prompt passes. Otherwise the verifier tests the minimum ring count and nitrogen requirement, when specified, on the prediction or, if unavailable, the reference. Other stored hints are inactive. A missing graph yields no class penalty.
- `Verifier_rules.json` gives evidence sources, scoring formulas, release hashes and the RDKit version used for these checks. In cap2mol a mention is ignored when a derivation cue occurs within the matched span or 60 characters on either side. A second occurrence outside such windows still counts. The other tasks use the original lexical rule without this exclusion.
- `Verifier_examples.csv` gives ten worked text and graph checks. A positive match establishes category support at the query's resolution. It may miss a finer chemical distinction. A zero score includes responses without a recognized claim.

## Sensitivity analyses

**Boron.** `Boron_by_prompt.csv` covers both checkpoints on 4,956 retrosynthesis prompts. `Boron_summary.csv` reports counts in each subset. `Boron_rules.json` gives each additional structural query and the broad word screen. The original alias screen uses “boronic” and “boronate” with the released plural and boundary rules. The broad screen includes those aliases. Each structural column records whether any parseable component matched. Structural indicators can overlap. “Other” means that boron was present and none of the four diagnostic environments matched. Use `valid_prediction` for sets in which all predicted components parsed. The reference subset is common to both checkpoints. Prediction and mention subsets depend on each response. Omitting the category tests the change in the binary flag. These counts do not estimate the chemical false-positive rate.

**Captioning.** `Caption_by_prompt.csv` and `Caption_summary.csv` compare the original joint score with separate scans of the reasoning and the complete caption against the same archived input categories. “Both” requires at least one flag in each region. “Shared category” requires the same unsupported category in both. The binary caption endpoint uses token-set Jaccard ≥0.85. Sentence BLEU-4 uses the archived caption field (up to 500 characters), NLTK word-punctuation tokenization and smoothing method 1.

**Sample diversity.** `Entropy_by_prompt.csv` and `Entropy_by_task.csv` give the number of non-null extractions among ten completions. The original entropy uses the extracted count as denominator and sets the result to zero below two extractions. Four checkpoints each have ten archived samples per prompt. For Chem-R-Faithful we sampled ten new responses per prompt from the evaluated step 936 checkpoint, separately from the archived response used to measure hallucinations. Its separate eight-answer prefix analysis remains available in `Conditional_entropy.csv`.

`Entropy_sensitivity.csv` and `Entropy_model_means.csv` compare two separate changes. The first excludes prompts with fewer than two extractions. Since their original entropy was zero, the new mean equals the four-decimal task mean times the original number of prompts divided by the retained number. This estimate inherits the original rounding. The second changes only retrosynthesis clustering to exact equality of sorted multisets of canonical isomeric component SMILES, retaining unparseable strings verbatim and preserving multiplicity. The model estimates give each task equal weight. These tables contain extracted counts and strict reaction entropies, without the raw ten completions.

**Training and diagnostics.** `Continuation_training.json` records the source sizes, ordered merge check, seeds and checkpoint. `Checkpoint_verification.csv` pairs the archive and release hashes of Faithful's perturbation, conditional-entropy and gradient files. `Conditional_entropy.csv` uses eight completions per prefix and seven equally weighted task differences. `Trace_lengths.csv` gives mean recorded reasoning length in characters across all responses within each task.

## Reproduction

Run `python verify_tables.py` with pandas and NumPy to check counts, means and associations from the included tables. For the original text scans, run `export_verifier.py`, `boron_check.py` and `caption_check.py` with the release root as the working directory or set `MOLREHALLU_ROOT`. These scripts require the released data and code, Python, RDKit, pandas and NLTK. They write their tables beside the scripts. The original training inputs and ten-sample archives are needed to independently reconstruct the ordered merge and the extraction counts.

## Figure 2b

Each model contributes one point. The x coordinate is the unweighted mean of 12 task entropies. The y coordinate is the unweighted mean of the per-task aggregate hallucination scores from the original responses. Marker area encodes ER. Conditional entropy in the prefix experiments uses a separate set of eight answers.

For Chem-R-Faithful we sampled the original 16,107 prompt IDs and questions from all twelve tasks and applied the common filter to retain 16,056. For each prompt we sampled ten responses from the step 936 coupled checkpoint with temperature 0.8, top-p 0.95 and a 4,096-token context limit. Two NVIDIA B200 workers handled alternating prompts. The reported responses used to compute the aggregate score were kept separate. The earlier checkpoint supplied no draws for this estimate.

Faithful_sampling.json records configuration, batch digests, output counts and software versions. Faithful_draws.csv lists the returned cluster sizes, token totals and number of generations reaching the length limit per prompt. A generation reaching the length limit went through the same extraction rule as any other generation. The task-level means use the original rounding to four decimals first at prompt and then at task level. Archive_clusters.csv contains a local replay of the four other models and Archive_recheck.csv compares that replay with their archived task means. The replay used the project scorer and RDKit 2026.03.2. For the four earlier checkpoints, we retained archived task means outside retrosynthesis. The archived retrosynthesis means matched the replay to four decimals before filtering. After filtering, both columns of Archive_recheck.csv for this task give the recomputed mean from retained cluster sizes. In 45 of 48 cells, the task means match to four decimal places. The three other cells differ by at most 0.0007 nats. The plotted correlation is -0.423845 and the corresponding value using the replay of all four archives is -0.423791.

Run 'python validate_entropy.py' here to reconstruct the results from sizes. The check needs pandas and NumPy. Raw responses and model weights are separate. To recalculate the retained summaries from saved clusters in a checkout, run the following from the repository root with a new output directory.

    python revision/Analysis/protocol/filter_entropy.py --out "$OUTPUT"

This also updates the conditional entropy and trace lengths for retained reaction IDs. The eight-answer swap analysis retains each original prefix and its original swapped trace. Filtering uses the reaction ID of the benchmark prompt. The original sampling files and unfiltered number of jobs remain documented in Faithful_sampling.json.

For original batch files, the optional command below reruns the *unfiltered* extraction and clustering from this protocol directory. Use a new output directory, the original data in ../../baseline and the original Figure 2 workbook.

    python score.py "$MOLREHALLU_ROOT" "$DRAWS" "$CACHE" --final --out "$OUTPUT" --baseline ../../baseline/Analysis/protocol --figure ../../baseline/Source_Data/Source_Data_Figure_2.xlsx

The included generate.py is the sampling code used for this analysis. It requires the checkpoint directory in CKPT and the release repository in PROJECT. Each process has one visible GPU whose UUID is specified in ASSIGNED_UUID. With vLLM and the tokenizer versions recorded in Faithful_sampling.json, run 'python generate.py 0' and 'python generate.py 1' on separate devices in the same new working directory. The scripts preserve the order of the ten draws for greedy clustering. A new stochastic run can give different draws.
