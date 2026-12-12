# Additional analyses

Run these commands from the repository root. The scripts read saved records
and derived outcomes. They do not start model inference or contact an API.
Use the project dependencies in [requirements.txt](../../requirements.txt).
The paired reaction and blinded analyses require NumPy. The matched-draft
analysis also requires SciPy.

| Analysis | Command | Input |
| --- | --- | --- |
| [Forward and reverse reactions, ChemIQ](forward/README.md) | `python eval/extended/forward/analyze.py` | Reaction-level outcomes and anonymous patent groups |
| [Matched draft edits](drafts/README.md) | `python eval/extended/drafts/analyze.py` | Correctness, validity and drift indicators for 566 triplets |
| [Blinded reading](blind/README.md) | `python eval/extended/blind/reproduce.py` | Paired assertion counts for 80 prompts and an aggregate calibration table |
| Main draft interventions and probe counts | `python eval/extended/probe_counts.py` | Archived condition records in `data/raw/` |
| Attribution examples | `python eval/extended/fig6_sites.py` | Three published retrosynthesis outputs, checked with RDKit |
| Intermediate mentions and boron | `python eval/extended/check_intermediates.py` | 5,007 retrosynthesis responses per checkpoint |
| Negation and local self-correction | `python eval/context_er.py --out results/context` | 16,107 prompts per checkpoint, fixed answers |

The additional CSVs support recalculation of reported statistics. They contain
derived outcomes. They omit additional raw generations, individual human records,
annotation keys and API logs. Repeating generation or collecting a new set of
judgements requires the underlying inputs and models.

## Draft substitutions

The main intervention selects originally correct responses containing a
parseable draft. A valid graph-changing replacement can be unavailable.
The plotted rates use the results available for each edit. The paired check
uses the intersection of group substitution, draft replacement, draft masking
and trace swap. Each entry below counts correct answers that became incorrect.

| Checkpoint | Group substitution, available | Group substitution, paired | Draft replacement, available and paired |
| --- | ---: | ---: | ---: |
| Chem-R | 263/4,602 | 262/4,577 | 520/4,577 |
| Chem-R-Faithful | 79/4,298 | 78/4,276 | 1,366/4,276 |

The separate matched-draft control fixes the prefix around a single fragment
and compares two replacements against the original. It measures changes in the
decoded graph, including changes that do not affect task success.

## Detector sensitivity

`context_er.py` masks matched mentions in the reasoning text before running
the existing graph checks. For direct negation it retains mentions in contrasts
such as “the intermediate has no ester, whereas the product does”. For local
corrections it looks for explicit rejection of a repeated name in favour of
another group in the same or next sentence. A broader negation screen also
covers cues such as “not mentioned”. These rules test sensitivity to wording.
They cannot determine the truth of all negative claims or recall of corrections.

The original score is the reference. `joint` combines the direct-negation
and correction filters. With both filters active, 15 of 32,214 responses change
score and three move from positive to zero ER. The output files are
`context_results.json` (all responses) and `context_candidates.csv` (only the
responses matching at least one screen). Neither script updates training
rewards, saved responses or the released score files.

## Counting generated samples

The probe tally counts archived condition results, excluding retries. For
conditional entropy it multiplies the number of available example–condition
pairs by the number of answer samples per prefix. For drift it counts the
unperturbed prefix separately and counts each edited prefix once, even when
both a drift flag and a correctness change are stored. Neither total includes
semantic entropy, the matched-draft control or the additional reaction runs.
