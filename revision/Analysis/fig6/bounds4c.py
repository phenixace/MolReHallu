"""Post hoc Fig. 4c boundary sensitivity, using only the Python standard library.

Use python bounds4c.py REPOSITORY_ROOT ANALYSIS_DIR. Each row already
has a single selected synonym and two attention scores. Keep its original
first case-insensitive occurrence in the caption and the trace only if no
immediate neighbour at either end is an ASCII letter [A-Za-z]. Span edges,
digits, hyphens, punctuation and spaces pass this test. Never substitute a
different synonym or advance to a later occurrence. Compare the two means.
"""
import csv
import gzip
import hashlib
import json
import math
import string
import sys
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
MODELS = ('Chem-R', 'Chem-R-Faithful', 'ChemDFM-R')


def bounded(text, synonym):
    low = text.lower()
    assert synonym and len(low) == len(text)
    start = low.index(synonym.lower())
    stop = start + len(synonym)
    return ((start == 0 or text[start - 1] not in string.ascii_letters) and
            (stop == len(text) or text[stop] not in string.ascii_letters))


def index(rows):
    result = {}
    for row in rows:
        uid = str(row['id'])
        assert uid not in result
        result[uid] = row
    return result


def analyze(model, root, analysis):
    data = root / "data"
    path = analysis / 'fig6' / 'raw' / model
    complete = json.loads((path / 'complete.json').read_text())
    with (path / 'records.jsonl').open() as f:
        rows = [json.loads(s) for s in f]
    assert len(rows) == complete['n']
    records = index(r for r in rows if r['task'] == 'cap2mol')
    details, = (data / 'results' / model / 'cap2mol').glob('*hallucination_details.jsonl.gz')
    with gzip.open(details, 'rt') as f:
        labels = index(map(json.loads, f))
    with gzip.open(data / 'responses' / model / 'cap2mol' / 'output.json.gz', 'rt') as f:
        sources = index(json.load(f))
    assert sources.keys() == labels.keys() and records.keys() <= labels.keys()
    pairs, kept = [], []
    for uid, r in records.items():
        label = labels[uid]
        if ('match' not in r or not label['exact_match'] or
                label['hallucination_scores']['ER_factual_fabrication'] != 0):
            continue
        synonym, x, y = r['match']
        assert math.isfinite(x) and math.isfinite(y) and min(x, y) >= 0
        source = sources[uid]
        text = source['answer']
        assert r['response_hash'] == hashlib.sha256(text.encode()).hexdigest()
        # These three checkpoints all use the standard archived reasoning tags.
        assert '<|think_start|>' not in text
        lo = text.index('<think>') + len('<think>')
        trace = text[lo:text.index('</think>', lo)]
        pairs.append((x, y))
        left = bounded(source['question'], synonym)
        right = bounded(trace, synonym)
        if left and right:
            kept.append((x, y))
    a, b = [fmean(col) for col in zip(*kept)]
    x, y = [fmean(col) for col in zip(*pairs)]
    return dict(model=model, n_clean_correct=len(pairs), n_excluded=len(pairs) - len(kept),
                n_matched=len(kept), matched_attn_input_fg=a, matched_attn_cot_fg=b,
                matched_ratio_input_over_cot=a / b, input_pct=100 * a / (a + b),
                trace_pct=100 * b / (a + b), clean_correct_matched_ratio_input_over_cot=x / y)


if __name__ == '__main__':
    root, analysis = map(Path, sys.argv[1:])
    results = [analyze(m, root, analysis) for m in MODELS]
    with (HERE / 'bounds4c.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(r['model'], r['n_matched'], r['matched_ratio_input_over_cot'])
