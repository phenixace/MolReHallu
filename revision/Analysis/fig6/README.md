# Reproducing Fig. 6 from the saved attribution runs

Run these commands at the repository root with Python, NumPy, pandas, Matplotlib, RDKit, tqdm and openpyxl. The files in `raw/` supply the saved attributions, so these steps run on a CPU without downloading model checkpoints.

```sh
python -B revision/Analysis/fig6/summarize_replay.py --out /tmp/mrh_replay/revised
python -B revision/Analysis/fig6/check_fig6.py --revised /tmp/mrh_replay/revised
python -B revision/Analysis/fig6/plot_fig6.py --revised /tmp/mrh_replay/revised --out /tmp/mrh_replay
```

The first command checks the saved responses against their hashes, verifies token categories for the saved examples and rebuilds the summary CSVs for Figs. 4c, 5d and 6. The second compares the numerical and text fields of the three Fig. 6 worksheets in `revision/Source_Data/Source_Data_Figure_6.xlsx` with those CSVs. The last command checks the plotted windows against the full traces and renders `fig_scratchpad.pdf` and `fig_scratchpad.png`. To plot the distributed summaries directly, run the last command without `--revised /tmp/mrh_replay/revised`.

## Fig. 4c sensitivity check

Run `python revision/Analysis/fig6/bounds4c.py . revision/Analysis` from the repository root to regenerate [bounds4c.csv](bounds4c.csv). The final three rows of the 4c worksheet retain the first match of the selected synonym only if its neighbouring characters in both the caption and the trace are outside A–Z and a–z. The check uses correctly answered ChEBI-20 prompts with zero ER. Fig. 4c uses the original substring matches.

## Panel a

- `fig6a_traces.csv` contains full token sequences for the saved examples. Each token's `sal_norm` is its absolute gradient × input saliency divided by total saliency over all trace tokens. Column G of the workbook gives that value for each displayed token.
- `fig6a_windows.csv` contains the tokens in the three strips. For colour only, column H (`strip_value`) uses `(G − min(G)) / (max(G) − min(G))` within each strip, before rounding. Compare colour intensities within a strip. Panel b uses the full trace shares.
- `fig6a_window_summary.csv` records the boundaries and visible text. For records 1 and 31 the windows start at the integer parts of 70% and 55% of the trace length and continue to the end. For record 76 the 120-token window with the greatest sum of SMILES saliency spans token indices 341–460. Completing the SMILES at both edges adds one token on the left and 24 on the right. The resulting 145-token window (340–484 inclusive) contains two exact copies of the input product, each spanning 35 tokens. The script checks both against the reaction input. These indices count tokens from the start of the model input. Strip positions start at 1.
- The raw per-token scores, token labels and text come from the saved runs. Completing a window changes which tokens are shown. It leaves the scores and all aggregate measures unchanged.

## Panels b and c

`fig6b_gradient.csv` divides each category's mean within-trace saliency share by its fraction of pooled trace tokens. `fig6c_paired.csv` reports attention for traces containing both SMILES and functional-group tokens. Each trace contributes equally. The plotted attention values are multiplied by 1,000 to give the axis units of 10⁻³. The saved records include the full model name Chem-R-Faithful, which the figure abbreviates to Chem-RF.
