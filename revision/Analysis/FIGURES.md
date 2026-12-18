# Figures 4–6

Run these commands from the repository root. The drift and attribution archives retain the original model outputs. Each script applies revision/cohort.csv before summarizing retrosynthesis. Other tasks retain their original records. The attribution code checks all archived responses against their hashes before selecting the eligible rows. The 1,500 original ether-0 gradient records include five excluded tests. The figure uses the remaining 1,495 with no resampling.

## Recompute and check

Run on a working copy. The Fig. 5 and 6 analysis commands update their CSVs in place. The final two commands check the source data workbooks.

~~~sh
python -B revision/Analysis/fig5e/rebuild.py
python -B revision/Analysis/fig5e/early_5d.py .
python -B revision/Analysis/spans/extract_spans.py --root . --paired revision/Analysis/fig5e/paired.csv
python -B revision/Analysis/fig5e/paired_coverage_check.py
python -B revision/Analysis/fig6/summarize_replay.py
python -B revision/Analysis/fig6/check_fig6.py
python -B revision/Analysis/check_figure_tables.py
~~~

## Render and export

~~~sh
python -B revision/Analysis/plot_figures45.py --out reconstructed/Figures
python -B revision/Analysis/fig6/plot_fig6.py --out reconstructed/Figures
python -B revision/Analysis/check_figure_tables.py --write reconstructed/Source_Data
~~~

The export command preserves the format of the supplied workbooks. It replaces numerical cells for panels 4b, 4d, 5a–e and 6b–c. Panels 4a and 4c only concern caption-to-molecule translation. The three Fig. 6a examples remain in the eligible set.

Fig. 5a and the text compare all four interventions on the same correct unedited replays within each model. Each replay must contain a detected SMILES draft and a scored outcome for every edit. This gives 4,556 Chem-R and 4,253 Chem-RF replays. Fig. 5b measures coverage before this outcome filter. Fig. 5c uses the same filter for the replacement rate (422 replays for ChemDFM-R) and the saliency enrichment from Fig. 6b. To avoid double rounding, plotted percentages derive directly from counts. Fig. 5e uses the paired comparisons and patent-cluster intervals detailed in [the coverage analysis](fig5e/README.md).
