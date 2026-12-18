# Retrosynthesis in Figs. 1–3 and Supplementary Fig. 1

Run from the repository root. The first command verifies the numerical data. The remaining commands regenerate the data and PDF panels in a separate directory.

```sh
python -B revision/Analysis/fig123/rebuild.py
python -B revision/Analysis/fig123/rebuild.py --out /tmp/mrh_fig123
python -B revision/Analysis/fig123/render.py --data /tmp/mrh_fig123/Source_Data --out /tmp/mrh_fig123/Figures
```

Use Python, NumPy, pandas and openpyxl for the checks and Matplotlib for rendering. The archived scores and cluster sizes suffice. No generation or training is required.

- In `retrosynthesis.csv`, baseline denotes the original 5,007 observations. Retained denotes the 4,956 observations marked `keep=1` in `revision/cohort.csv`. This selection applies across all seven checkpoints. The five surveyed models also have repeated-sampling data.
- The script checks baseline retrosynthesis values against the archived workbooks. Retained observations keep their own recorded answers, error scores and ten-sample entropy calculations. Every task other than retrosynthesis keeps its published values.
- Fig. 1d,e uses the original fixed component weights. Fig. 2b averages the scores calculated with active weights. The task-level sheets retain four decimal places before the 12-task mean. Each stage in Fig. 2e contributes 16,056 responses. Its category ratio averages the 12 exact task ratios. The performance calculation preserves the response-weighted score from the other 11 tasks and updates both the retrosynthesis numerator and the response count.
- Fig. 3a,b uses ChEBI-20. Fig. 3c,d and Supplementary Fig. 1 use the updated retro scores. Fig. 1a–c is the original framework and worked example, supplied separately. Supplementary Fig. 1 is typeset from the values in its workbook.
