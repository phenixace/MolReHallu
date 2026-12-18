# MolReHallu v1.1.0

This directory contains the analysis files and source data for the revised *Chemical Chain-of-Thought Functions as a Hallucination-Prone Molecular Scratchpad*. Use [this tag](https://github.com/phenixace/MolReHallu/tree/v1.1.0) to keep the data, code and tables together. Model identifiers in the archives use Chem-R-Faithful for Chem-RF.

## Where to find each result

| Result | Files in this directory |
| --- | --- |
| Six main figures and two supplementary figures | [Source data](Source_Data/) and the [main figure panels](Figures/). Fig. 1 has two PDF components. |
| Fig. 4, teacher-forced substitutions and matched attribution | [Answer log probabilities](Analysis/fig4a/), [matched records](Analysis/fig6/revised/fig4c_matched.csv) and [workbook](Source_Data/Source_Data_Figure_4.xlsx) |
| Fig. 5, draft interventions, early answers and reactant coverage | [Paired records and summaries](Analysis/fig5e/), [candidate spans](Analysis/spans/), [copy analysis](Analysis/fig6/revised/fig5d_copy.csv) and [workbook](Source_Data/Source_Data_Figure_5.xlsx) |
| Fig. 6, all four attribution runs, displayed tokens and colours | [Saved scores and reconstruction](Analysis/fig6/) and [workbook](Source_Data/Source_Data_Figure_6.xlsx) |
| Forward predictions on USPTO-50k | [Supplementary Table 1](Source_Data/Supplementary_Table_1.xlsx), sheets USPTO records, USPTO subsets and USPTO checks. [Graph matching](overlap.py) and [paired patent bootstrap](validation.py). |
| ChemIQ | [Per-prediction claims, unsupported groups, ER and flags](Analysis/ChemIQ_ER_check/per_prompt.csv) for 36 reactions × two encodings × two models |
| Scaffold-preserving edits | [Per-prompt results](Analysis/MolEdit_check/by_prompt.csv) for 1,500 paired prompts. Both models succeeded and kept the scaffold on 772. |
| Blinded assessment | [Protocol](Analysis/blind/protocol.txt), [output schema](Analysis/blind/schema.json), [plan](Analysis/blind/analysis_plan.md), [counts for 80 pairs](Analysis/blind/paired_counts.csv) and [calibration summary](Analysis/blind/) |
| Verifier, entropy, element rules and context checks | [Protocol](Analysis/protocol/), [scoring](Analysis/scoring/) and [Supplementary Table 2](Source_Data/Supplementary_Table_2.xlsx) |

## Run the checks

Run these commands from the root of a checkout of v1.1.0. The first verifies SHA-256 checksums, matches tables and regenerates summaries on a temporary copy. The second also reconstructs results using the original responses, archived drift data and continuation file in the repository. Both work offline on a CPU.

```sh
python revision/verify.py
python revision/verify.py --full
```

The table checks use Python, NumPy, pandas and openpyxl. The full checks also use RDKit, PyArrow, tqdm and PyTorch. For a tested environment see [requirements.txt](requirements.txt). The [Fig. 6 instructions](Analysis/fig6/) include the rendering command. A standalone copy of this directory suffices for the table checks. The full checks need the complete repository.

## Interpretation and scope

The 5,007 USPTO-50k test records include 5,001 distinct stereo-aware reactant–product graph pairs. The main comparison retains the benchmark records. The overlap sensitivity analysis checks whether both sides of a test reaction occur together in the reverse-direction continuation set. This matches 23 test records, including 15 of the 3,565 cases answered correctly by both models. After exclusion, 2,033 of 3,550 Chem-R traces and 299 of 3,550 Chem-RF traces contain a flagged claim.

The oxygen requirement for sulfoxide and nitrogen requirement for triazole concern the element-absence analysis. The four training stages give identical counts after the two corrections. The production detector and training reward are unchanged.

The archived files support reanalysis of saved outcomes. Generating new traces or computing gradients from model weights requires model access. ChemIQ claim sets and verdicts are supplied per prediction. The optional [scorer](Analysis/ChemIQ_ER_check/score.py) accepts the original frozen generation archive identified by its hash in [summary.json](Analysis/ChemIQ_ER_check/summary.json). That raw archive is separate from this distribution. The blinded assessment supplies paired counts and protocol fingerprints. Human calibration is reported in aggregate.
