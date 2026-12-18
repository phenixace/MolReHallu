# Scoring and wording checks

The same [cohort](../../cohort.csv) applies to all retrosynthesis rows. Each checkpoint contributes 4,956 reaction prompts and 11,100 prompts from the other eleven tasks. The pre-existing detector, reward and stored evaluations have not been modified.

- [Response counts](Response_counts.csv) gives the 84 checkpoint–task combinations in Supplementary Table 2. [Elements](Elements.csv) uses the unchanged ChEBI-20 subset and [element requirements](Element_rules.csv).
- [Intermediate](Intermediate.csv) covers the 4,956 retrospective predictions and the subset explicitly mentioning “intermediate” or “intermediates”. The filter removes those sentences and rescans the remaining text with each final answer fixed.
- [Context candidates](context_candidates.csv) describes responses matching any negation or retraction cue. [Context results](context_results.json) counts all 32,112 responses from the two compared models and includes the unchanged records in every denominator. “Zero nonempty” requires a zero ER and a recognized specific category.
- [Regeneration](Negation_regeneration.csv) covers the separate experiment on 1,108 traces with broad negation cues and a molecular output. We excluded six of the original 1,114 outcomes under the common cohort rule. The two binary scores give task success before and after masking the relevant group names. “Same answer” records agreement after normalization. This table reports saved outcomes, so it does not require access to the models.

From the repository root, run the following commands to check the published summaries and the workbook.

```sh
python revision/Analysis/scoring/verify_scoring.py
python revision/Analysis/scoring/verify_elements.py
```

To reproduce the response counts and intermediate checks, run `python revision/Analysis/scoring/score_checks.py` from the repository root on a copy of the project. This writes CSVs alongside the script. To replay the fixed-answer wording checks, run `python revision/Analysis/scoring/context_check.py --out /tmp/molrehallu_context` and compare the two context files with this directory. The [protocol directory](../protocol/) describes the boron, caption and sample-entropy analyses.
