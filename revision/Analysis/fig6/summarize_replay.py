"""Read eval/replay_attribution.py exports, verify them and summarize Figs. 4–6.

    python -B revision/Analysis/fig6/summarize_replay.py
    python -B revision/Analysis/fig6/summarize_replay.py --partial
    python -B revision/Analysis/fig6/summarize_replay.py --models Chem-R ChemDFM-R --out revised_subset

Run from the repository root. No network, checkpoints or GPU required. Defaults refer to this file's directory.
Every invocation builds a complete set of tables for the selected inputs.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
DATA = ROOT / 'data'
sys.path[:0] = [str(HERE.parent), str(ROOT)]
from diagnose_hallucination import FUNCTIONAL_GROUP_DB
from eval.attribution_spans import (canonical, char_to_tok, fg_tok_in, response_bounds,
                                    smiles_spans, smiles_tok_in)

SYNONYMS = [s for _, names in FUNCTIONAL_GROUP_DB.values() for s in names]
CASES = {('Chem-R-Faithful', 'uspto_test_1'): 0.70,
         ('ChemDFM-R', 'uspto_test_31'): 0.55,
         ('ether-0', 'uspto_test_76'): None}
MODELS = ('Chem-R', 'Chem-R-Faithful', 'ChemDFM-R', 'ether-0')
CLASSES = ['SMILES_frag', 'FG_word', 'position_digit', 'other_word', 'punct', 'space']
TOKEN_FIELDS = ('model task id token_index region cat text sal sal_norm attn attn_norm '
                'char_start char_end region_text response_start response_end '
                'answer_target_changed sal_display token_id').split()
WINDOW_FIELDS = TOKEN_FIELDS + ['window_index', 'strip_position', 'strip_value']
SUMMARY_FIELDS = ('model task id mode n_trace trace_start trace_end token_first token_last '
                  'response_start response_end n_smiles n_fg answer_target_changed excerpt').split()


def category(i, text, sm, fg):
    # Fallback follows eval/attr_probe.py without importing the model stack.
    if i in sm:
        return 'SMILES_frag'
    if i in fg:
        return 'FG_word'
    if not text.strip():
        return 'space'
    if re.search(r'\d', text):
        return 'position_digit'
    return 'other_word' if re.search(r'[A-Za-z]{3,}', text) else 'punct'


def window(seq, fraction):
    """Choose a trace window, finish edge SMILES, then rescale its colours."""
    is_smiles = np.array([r['cat'] == 'SMILES_frag' for r in seq])
    sal = np.array([r['sal_norm'] for r in seq])
    assert np.isclose(sal.sum(), 1., rtol=0, atol=1e-12)
    if fraction is not None:
        lo, hi = int(fraction * len(seq)), len(seq)
    else:
        # Record 76. Select the original 120-token region before completing
        # either SMILES crossing a window boundary. No scores are recomputed.
        assert len(seq) >= 120 and is_smiles.any()
        scores = np.convolve(sal * is_smiles, np.ones(120), 'valid')
        lo = int(np.argmax(scores))
        hi = lo + 120
    while lo and is_smiles[lo] and is_smiles[lo - 1]:
        lo -= 1
    while hi < len(seq) and is_smiles[hi - 1] and is_smiles[hi]:
        hi += 1
    selected = sal[lo:hi]
    assert np.ptp(selected) > 0
    colours = (selected - selected.min()) / np.ptp(selected)
    rows = [dict(r, window_index=i, strip_position=i+1, strip_value=float(colours[i]))
            for i, r in enumerate(seq[lo:hi])]
    first, last = rows[0], rows[-1]
    info = {k: first[k] for k in ('model', 'task', 'id')}
    info.update(mode='replay', n_trace=len(seq), trace_start=lo, trace_end=hi,
                token_first=first['token_index'], token_last=last['token_index'],
                response_start=first['response_start'], response_end=last['response_end'],
                n_smiles=int(is_smiles[lo:hi].sum()),
                n_fg=sum(r['cat'] == 'FG_word' for r in rows),
                answer_target_changed=first['answer_target_changed'],
                excerpt=''.join(r['region_text'] for r in rows))
    assert len(info['excerpt']) == info['response_end'] - info['response_start']
    return rows, info


def mean(xs):
    return fmean(xs) if xs else None


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def unique(rows):
    lookup = {}
    for r in rows:
        key = r['task'], str(r['id'])
        if key in lookup:
            raise ValueError(f'Duplicate task and record ID {key}')
        lookup[key] = r
    return lookup


def jsonl(path, allow_partial=False):
    if not path.exists() and allow_partial:
        return
    with path.open('rb') as stream:
        for line in stream:
            if allow_partial and not line.endswith(b'\n'):
                break   # a live job may still be writing the final record
            yield json.loads(line)


def source_rows(data, model):
    originals = {}
    for path in sorted((data / 'responses' / model).glob('*/output.json.gz')):
        with gzip.open(path, 'rt') as f:
            rows = json.load(f)
        for x in rows if isinstance(rows, list) else rows['results']:
            key = path.parent.name, str(x['id'])
            assert key not in originals
            originals[key] = dict(question=x['question'], answer=x['answer'])
    return originals


def load_model(path, data, partial):
    model = path.name
    settings = json.loads((path / 'settings.json').read_text())
    assert settings['model'] == model and settings['classes'] == CLASSES
    expected = {tuple(v) for v in settings['examples']}
    originals = source_rows(data, model)
    assert len(originals) == settings['n_input'] and expected <= originals.keys()
    done = path / 'complete.json'
    live = partial and not done.exists()
    records = unique(jsonl(path / 'records.jsonl', live))
    examples = unique(jsonl(path / 'examples.jsonl', live))
    assert examples.keys() <= expected
    for key, r in records.items():
        assert r['response_hash'] == sha(originals[key]['answer']), (model, key, 'archive mismatch')
        assert 0 < r['n_ans'] < r['n'] <= 3500 and 0 < r['n_trace'] < r['n']
        assert len(r['counts']) == 6 and sum(r['counts']) == r['n_trace']
        assert all(isinstance(x, int) and x >= 0 for x in r['counts'])
        assert len(r['attention']) == 2 and isinstance(r['draft_copy'], bool)
        for c, val in zip(r['counts'], r['attention']):
            assert val is None if c == 0 else val is not None and 0 <= val <= 1
        if 'match' in r:
            s, x, y = r['match']
            assert key[0] == 'cap2mol' and s and 0 <= x <= 1 and 0 <= y <= 1
        assert isinstance(r['gradient_sample'], bool)
        assert not r['gradient_sample'] or r['n'] <= 3000
        if model != 'ether-0':
            assert r['gradient_sample'] == (r['n'] <= 3000)
        assert ('mass' in r) == (r['gradient_sample'] or key in expected)
        if 'mass' in r:
            assert len(r['mass']) == 6 and math.isclose(sum(r['mass']), 1., abs_tol=1e-8)
            assert all(0 <= x <= 1 + 1e-10 and (c or x == 0)
                       for x, c in zip(r['mass'], r['counts']))
    rows = list(records.values())
    n_sample = sum(x['gradient_sample'] for x in rows)
    n_mass = sum('mass' in x for x in rows)
    if live:
        skip = None
        # Examples can be flushed one batch ahead of the records table.
        examples = {k: v for k, v in examples.items() if k in records}
    else:
        complete = json.loads(done.read_text())
        skip = complete['skipped']
        assert len(rows) == complete['n'] == len(originals) - sum(skip.values())
        assert n_sample == complete['gradient_sample'] and n_mass == complete['gradients']
        assert set(examples) == expected == {tuple(v) for v in complete['examples']}
        assert examples.keys() <= records.keys()
        if model == 'ether-0':
            assert n_sample == min(1500, sum(x['n'] <= 3000 for x in rows))
    # Validate all frozen records before restricting summary denominators.
    with (ROOT / "revision/cohort.csv").open() as f:
        keep = {r["id"] for r in csv.DictReader(f) if int(r["keep"])}
    assert len(keep) == 4956
    eligible = lambda k: k[0] != "retrosynthesis" or k[1] in keep
    n_input = sum(eligible(k) for k in originals)
    records = {k: v for k, v in records.items() if eligible(k)}
    assert examples.keys() <= records.keys()
    rows = list(records.values())
    n_sample = sum(x['gradient_sample'] for x in rows)
    n_mass = sum('mass' in x for x in rows)
    if not live:
        assert n_input == 16056 and n_input - len(rows) == sum(skip.values())
    meta = dict(model=model, complete=int(not live), n_input=n_input, n_all=len(rows),
                n_gradients=n_mass, n_gradient_sample=n_sample, n_examples=len(examples),
                n_cross_start=sum(x['cross_start'] for x in rows),
                n_cross_end=sum(x['cross_end'] for x in rows),
                n_cross_either=sum(x['cross_start'] or x['cross_end'] for x in rows),
                skipped=json.dumps(skip, sort_keys=True) if skip is not None else '',
                checkpoint=settings['checkpoint'], template=settings['template'],
                torch=settings['torch'], transformers=settings['transformers'])
    return records, examples, originals, meta


def gradient(model, rows):
    grad = [r for r in rows if r['gradient_sample']]
    total = sum(r['n_trace'] for r in grad)
    for i, label in enumerate(CLASSES):
        count = sum(r['counts'][i] for r in grad)
        share = mean([r['mass'][i] for r in grad])
        frac = count / total if total else None
        yield dict(model=model, stratum='all', n=len(grad), token_type=label,
                   saliency_share=share, enrichment=share / frac if frac else None,
                   token_count=count, token_frac=frac, total_tokens=total)


def paired(model, rows):
    pairs = [r['attention'] for r in rows if None not in r['attention']]
    left, right = [[r['attention'][k] for r in rows if r['attention'][k] is not None]
                   for k in (0, 1)]
    return dict(model=model, n_all=len(rows), n_smiles=len(left), n_fg=len(right),
                n_both=len(pairs), attn_smiles=mean([x for x, y in pairs]),
                attn_fg=mean([y for x, y in pairs]),
                unpaired_attn_smiles=mean(left), unpaired_attn_fg=mean(right))


def matched_summary(pairs, prefix=''):
    a = mean([x for x, y in pairs])
    b = mean([y for x, y in pairs])
    ratio = a / b if b else None
    pin = 100 * a / (a + b) if pairs and a + b > 0 else None
    d = dict(n_matched=len(pairs), matched_attn_input_fg=a, matched_attn_cot_fg=b,
             matched_ratio_input_over_cot=ratio, input_pct=pin,
             trace_pct=100 - pin if pin is not None else None)
    return {prefix + k: v for k, v in d.items()}


def matched(model, rows, data):
    details, = (data / 'results' / model / 'cap2mol').glob('*hallucination_details.jsonl.gz')
    with gzip.open(details, 'rt') as f:
        clean = {str(r['id']): r['hallucination_scores']['ER_factual_fabrication'] == 0
                 and bool(r['exact_match']) for r in map(json.loads, f)}
    matches = [r for r in rows if r['task'] == 'cap2mol' and 'match' in r]
    filtered = [r for r in matches if clean[str(r['id'])]]
    old = json.loads((data / 'raw' / f'region_{model}.json').read_text())['matched']
    # eval/export_stats.py uses layer L//2, then a ratio of two arithmetic means.
    archived = [tuple(x[k][len(x[k]) // 2] for k in ('attn_in_fg', 'attn_cot_fg'))
                for x in old if x['task'] == 'cap2mol']
    return dict(model=model, **matched_summary([r['match'][1:] for r in matches]),
                **matched_summary([r['match'][1:] for r in filtered], 'clean_correct_'),
                **matched_summary(archived, 'archive_'))


def copy_summary(model, records, originals):
    """Test the entire trimmed answer against a single accepted trace candidate."""
    counts = Counter()
    differences = []
    for key, r in records.items():
        text = originals[key]['answer']
        lo, hi, a, b = response_bounds(text)
        answer = text[a:b].strip()
        first = answer.split()[0]
        full = re.sub(r'\s*\.\s*', '.', answer)
        target = canonical(full)  # rejects residual internal whitespace
        old = r['draft_copy']
        if first == full:
            # The replay already compared exactly this same canonical string.
            hit = old
        else:
            fragment = canonical(first)
            candidates = {canonical(s) for _, _, s in smiles_spans(text, lo, hi)} if (
                target or fragment) else set()
            assert old == bool(fragment and fragment in candidates), (model, key, 'first-word match')
            hit = bool(target and target in candidates)
        assert not hit or target
        group = 'mol2cap' if key[0] == 'mol2cap' else 'molecule'
        counts['n_' + group] += 1
        counts['n_valid_' + group] += int(bool(target))
        counts['n_copy_' + group] += hit
        counts['n_copy_first_word'] += old
        counts['n_changed_' + group] += old != hit
        if old != hit:
            differences.append(dict(model=model, task=key[0], id=key[1],
                                    first_word_hit=int(old), full_answer_hit=int(hit),
                                    valid_full_answer=int(bool(target))))
    n = len(records)
    copy = counts['n_copy_molecule'] + counts['n_copy_mol2cap']
    valid = counts['n_valid_molecule'] + counts['n_valid_mol2cap']
    result = dict(model=model, n_all=n, n_copy=copy, draft_copy=copy / n if n else None,
                  n_valid=valid, n_changed=len(differences),
                  n_copy_first_word=counts['n_copy_first_word'])
    for group in ('molecule', 'mol2cap'):
        for prefix in ('n_', 'n_valid_', 'n_copy_', 'n_changed_'):
            result[prefix + group] = counts[prefix + group]
    return result, differences


def trace_tokens(model, r, ex, src):
    text, offs, trace, cats = ex['text'], ex['offsets'], ex['trace'], ex['categories']
    assert len(offs) == len(ex['ids']) == len(ex['attention']) == len(ex['saliency']) == r['n']
    assert r['n_trace'] == len(trace) == len(cats) and len(ex['ans']) == r['n_ans']
    response = src['answer']
    plen = len(text) - len(response)
    assert text[plen:] == response and sha(text[:plen]) == r['prompt_hash']
    lo, hi, a, b, d, e = ex['bounds']
    assert text[d:e] == src['question'] and response_bounds(text, plen) == (lo, hi, a, b)
    inp = char_to_tok(offs, d, e, text)
    assert trace == char_to_tok(offs, lo, hi, text) and ex['ans'] == char_to_tok(offs, a, b, text)
    sm, _ = smiles_tok_in(offs, text, lo, hi)
    fg = fg_tok_in(offs, text, lo, hi, SYNONYMS)
    sal, attn = ex['saliency'], ex['attention']
    assert all(math.isfinite(x) and x >= 0 for x in sal + attn)
    assert math.isclose(sum(attn), 1., abs_tol=3e-5)
    trace_total = math.fsum(sal[i] for i in trace)
    amax = max(attn[i] for i in inp + trace)
    assert trace_total > 0 and amax > 0
    changed = int(r['cross_start'] or r['cross_end'])
    out = []
    for i, code in zip(trace, cats):
        start, end = offs[i]
        l, h = max(lo, start), min(hi, end)
        label = CLASSES[code]
        token = text[start:end]
        assert category(i, token, sm, fg) == label
        normalized = sal[i] / trace_total
        out.append(dict(model=model, task=r['task'], id=r['id'], token_index=i,
                        region='trace', cat=label, text=token, sal=sal[i], sal_norm=normalized,
                        attn=attn[i], attn_norm=round(attn[i] / amax, 4), char_start=start,
                        char_end=end, region_text=text[l:h], response_start=l - plen,
                        response_end=h - plen, answer_target_changed=changed,
                        sal_display=normalized, token_id=ex['ids'][i]))
    assert np.bincount(cats, minlength=6).tolist() == r['counts']
    masses = np.bincount(cats, weights=np.array(sal)[trace], minlength=6)
    np.testing.assert_allclose(masses / masses.sum(), r['mass'], rtol=1e-10, atol=1e-12)
    for c in (0, 1):
        if r['counts'][c]:
            avg = fmean(attn[i] for i, z in zip(trace, cats) if z == c)
            assert math.isclose(avg, r['attention'][c], rel_tol=1e-5, abs_tol=1e-12)
    return out


def save(out, name, rows, fields=None):
    tmp = out / (name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / name)


def summarize(raw, out, data, models=None, partial=False):
    if out.resolve() in (HERE, raw.resolve()):
        raise ValueError('Choose a separate output directory.')
    selection = models or MODELS
    reports, traces, windows, summaries, grads, pairs, matches, copies, changes = ([] for _ in range(9))
    for model in MODELS:
        if model not in selection:
            continue
        path = raw / model
        if partial and not (path / 'settings.json').is_file():
            continue
        records, examples, originals, meta = load_model(path, data, partial)
        rows = list(records.values())
        reports.append(meta)
        grads.extend(gradient(model, rows))
        pairs.append(paired(model, rows))
        matches.append(matched(model, rows, data))
        copy, changed = copy_summary(model, records, originals)
        copies.append(copy)
        changes.extend(changed)
        for key, ex in sorted(examples.items()):
            tokens = trace_tokens(model, records[key], ex, originals[key])
            traces.extend(tokens)
            if key[0] != 'retrosynthesis' or (model, key[1]) not in CASES:
                continue
            selected, summary = window(tokens, CASES[model, key[1]])
            excerpt = originals[key]['answer'][summary['response_start']:summary['response_end']]
            assert excerpt == summary['excerpt']
            summaries.append(summary)
            windows.extend(selected)
    if not reports:
        raise ValueError('No matching model exports found.')
    if not partial:
        expected = {(m, u) for m, u in CASES if m in selection}
        assert expected == {(r['model'], r['id']) for r in summaries}
    out.mkdir(parents=True, exist_ok=True)
    save(out, 'fig6a_windows.csv', windows, WINDOW_FIELDS)
    save(out, 'fig6a_traces.csv', traces, TOKEN_FIELDS)
    save(out, 'fig6a_window_summary.csv', summaries, SUMMARY_FIELDS)
    save(out, 'fig5d_changed.csv', changes,
         ['model', 'task', 'id', 'first_word_hit', 'full_answer_hit', 'valid_full_answer'])
    for name, rows in [('fig6b_gradient', grads), ('fig6c_paired', pairs), ('fig4c_matched', matches),
                       ('fig5d_copy', copies), ('run_summary', reports)]:
        save(out, name + '.csv', rows)
    full = len(reports) == len(MODELS) and all(r['complete'] for r in reports)
    status = 'Complete four-model replay' if full else 'Partial replay. Do not use for final figures.'
    (out / 'README.md').write_text(
        '# ' + status + '\n\n' +
        '\n'.join(f"- {r['model']} has {r['n_all']:,} records, {r['n_gradient_sample']:,} gradient "
                  f"records, {r['n_examples']} saved examples and completion flag {r['complete']}."
                  for r in reports) + '\n\n' +
        'We retained the archived gradient sample after filtering on revision/cohort.csv. Five excluded reactions belonged to the ether-0 sample of 1,500.\n\n'
        'In panel 6a, sal_norm divides by total trace saliency. strip_value is the within-window min–max scale.\n')
    print(status, out)
    for r in reports:
        print(r['model'], r['n_all'], r['n_gradient_sample'], r['n_examples'], r['complete'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=HERE / 'raw')
    parser.add_argument('--out', type=Path, default=HERE / 'revised')
    parser.add_argument('--models', nargs='+', choices=MODELS)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    summarize(args.raw, args.out, DATA, args.models, args.partial)
