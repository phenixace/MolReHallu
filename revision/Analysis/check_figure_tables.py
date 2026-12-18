"""Validate Figures 4–6 against the response archive and reaction cohort.

Run from the repository root. With --write, regenerate the three workbooks
under a new output directory using the original workbook formatting.
"""
import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'figures'))
from fig4_data import MODELS, load_records, eligible_records, flip_summary, paired_summary

R, F, C = MODELS
E = 'ether-0'
DRAFT = ('all_wrong_cot', 'mask_draft', 'corrupt_draft', 'swap_cot')
STRATA = ('single_span', 'distributed', 'incomplete')


def read(path):
    with (HERE / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def cohort():
    rows = read(ROOT / 'revision/cohort.csv')
    assert len(rows) == len({x['id'] for x in rows}) == 5007
    kept = {x['id'] for x in rows if int(x['keep'])}
    assert len(kept) == 4956
    return kept


def records():
    keep = cohort()
    data = {}
    for m in MODELS:
        data[m] = [r for r in load_records(ROOT / 'data/raw', m)
                   if r['task'] != 'retrosynthesis' or r['uid'].split('|')[1] in keep]
    return data


def fig4(data):
    panel_b, panel_d = [], []
    for model in (R, C):
        for cond in ('syn_cot', 'all_wrong_cot', 'swap_cot'):
            rows = eligible_records(data[model], 'translate', (cond,))
            panel_b.append(dict(model=model, condition=cond, **flip_summary(rows, cond)))
    for group in ('translate', 's2'):
        for model in MODELS:
            panel_d.append(dict(model=model, **paired_summary(data[model], group)))
    return dict(panel_b=panel_b, panel_d=panel_d)


def draft_statistics(data):
    for model in MODELS:
        correct = [r for r in data[model] if r['base_correct'] == 1]
        drafts = [r for r in correct if r.get('n_draft', 0) > 0]
        # The four interventions share one set of correct replays per model.
        # Coverage (5b) counts drafts before intervention outcomes are required.
        paired = [r for r in drafts if all(r.get(c + '_dperf') is not None for c in DRAFT)]
        edits = {c: flip_summary(paired, c) for c in DRAFT}
        both = [edits[c] for c in ('all_wrong_cot', 'corrupt_draft')]
        yield model, len(correct), len(drafts), edits, both


def changes(data):
    tables = {i: defaultdict(dict) for i in [4, 5, 6]}

    def setrow(book, sheet, row, col, values):
        for i, value in enumerate(values, col):
            if value not in (None, ''):
                key = f'{get_column_letter(i)}{row}'
                tables[book][sheet][key] = float(value) if isinstance(value, str) else value

    def subset(book, name, row, model, start, values):
        tables[book][name]['A' + str(row)] = model
        setrow(book, name, row, start, values)

    s = fig4(data)
    for i, r in enumerate(s['panel_b'], 3):
        subset(4, '4b Answer changes', i, r['model'], 3,
               (r['n'], r['flips'], r['pct'], *r['ci95_pct']))
    for i, r in enumerate(s['panel_d'], 3):
        for j, cond in enumerate(('trace', 'input')):
            v = r[cond]
            subset(4, '4d Paired rates', 2*i - 3 + j, r['model'], 4,
                   (v['n'], v['flips'], v['pct'], *v['ci95_pct']))
        subset(4, '4d Paired tests', i, r['model'], 3,
               (r['n_paired'], r['input_only_flips'], r['trace_only_flips'],
                r['paired_gap_pp'], r['mcnemar_p_two_sided']))
    v = 'fig6/revised/'
    grad = {(r['model'], r['token_type']): r for r in read(v+'fig6b_gradient.csv')}
    for i, m in enumerate((R, F, C, E)):
        for j, token in enumerate(('SMILES_frag', 'FG_word', 'position_digit')):
            r = grad[m, token]
            subset(6, '6b Saliency enrichment', 3+i+4*j, m, 3,
                   [r[k] for k in ['n', 'token_count', 'saliency_share', 'enrichment',
                                   'total_tokens', 'token_frac']])
    for i, r in enumerate(read(v+'fig6c_paired.csv'), 3):
        a, b = float(r['attn_smiles']), float(r['attn_fg'])
        subset(6, '6c Trace attention', i, r['model'], 2,
               [r['n_both'], a, b, 1000*a, 1000*b, r['n_all'], r['n_smiles'], r['n_fg']])
    for i, (m, n, drafted, edits, both) in enumerate(draft_statistics(data)):
        if m != C:
            for j, cond in enumerate(DRAFT):
                r = edits[cond]
                subset(5, '5a Draft edits', 3+4*i+j, m, 3,
                       [r['n'], r['flips'], r['pct']])
            for j, r in enumerate(both):
                subset(5, '5a Common outcomes', 3+2*i+j, m, 3, [r['n'], r['flips'], r['pct']])
        subset(5, '5b Draft coverage', 3+i, m, 2, [n, drafted, 100*drafted/n])
        r = edits['corrupt_draft']
        subset(5, '5c Saliency and flips', 3+i, m, 2,
               [grad[m, 'SMILES_frag']['enrichment'], r['n'], r['flips'], r['pct']])
    copy = {r['model']: r for r in read(v+'fig5d_copy.csv')}
    for i, m in enumerate(MODELS, 3):
        r = copy[m]
        subset(5, '5d Complete answers', i, m, 2,
               [r[k] for k in ['n_all', 'n_copy', 'draft_copy', 'n_valid', 'n_molecule',
                                'n_valid_molecule', 'n_copy_molecule', 'n_mol2cap',
                                'n_valid_mol2cap', 'n_copy_mol2cap']])
    boot = {(r['model'], r['stratum'], r['classification']): r
            for r in read('fig5e/patent_bootstrap.csv')}
    for fname in ('plot.csv', 'plot_original.csv'):
        for i, r in enumerate(read('fig5e/'+fname), 3):
            m = r['model']
            assert r['stratum'] == STRATA[(i-3) % 3] and m == (R if i <= 5 else F)
            x = boot[m, r['stratum'], r['classification']]
            assert x['n'] == r['n']
            d = [r['draft_minus_fg_pp'], x['draft_minus_fg_pp_cluster_lo'],
                 x['draft_minus_fg_pp_cluster_hi']]
            if fname == 'plot.csv':
                subset(5, '5e Draft type', i, m, 3,
                       [r['n'], r['draft_flips'], r['draft_pct'], x['draft_pct_cluster_lo'],
                        x['draft_pct_cluster_hi'], r['fg_flips'], r['fg_pct'],
                        x['fg_pct_cluster_lo'], x['fg_pct_cluster_hi'], r['input_echo_n']])
                subset(5, '5e Paired outcomes', i, m, 3,
                       [r['n'], x['patent_groups'], r['both_flip'], r['draft_only_flip'],
                        r['fg_only_flip'], r['neither_flip'], *d])
            else:
                subset(5, '5e Original candidates', i, m, 3,
                       [r['n'], r['draft_flips'], r['draft_pct'], r['fg_flips'], r['fg_pct'],
                        r['input_echo_n'], *d])
    rates = {(r['model'],r['task'],r['stratum'],r['classification']): r for r in read('fig5e/rates.csv')}
    for i, key in enumerate([('retrosynthesis','incomplete_none','original'),
                             ('retrosynthesis','incomplete_none','reread'),
                             ('retrosynthesis','no_echo','paired'),
                             ('cap2mol','strict_cap','paired'), ('mol2cap','paired','paired')]):
        for j,m in enumerate((R,F)):
            r = rates[(m,)+key]
            subset(5, '5e Sensitivity', 3+2*i+j, m, 4,
                   [r['n'],r['draft_flips'],r['draft_pct'],r['fg_flips'],r['fg_pct']])
    return tables


def write_book(source, dest, updates):
    # Modify numerical cells in place in a copy to preserve the original layout.
    original = load_workbook(source, read_only=True)
    names = original.sheetnames
    original.close()
    index = {f'xl/worksheets/sheet{names.index(name)+1}.xml': patch for name,patch in updates.items()}
    with ZipFile(source) as src, ZipFile(dest, 'w') as out:
        for info in src.infolist():
            raw = src.read(info)
            if info.filename in index:
                patch = index[info.filename]
                xml = raw.decode()
                for key,val in patch.items():
                    if isinstance(val,str):
                        continue
                    pattern = rf'(<x:c r="{key}"[^>]*><x:v>)[^<]*(</x:v>)'
                    xml, n = re.subn(pattern, lambda m: m[1]+format(val,'.16g')+m[2], xml)
                    assert n == 1, (info.filename, key)
                raw = xml.encode()
            if source.name.endswith('5.xlsx') and info.filename=='xl/worksheets/sheet1.xml':
                raw = raw.replace(b'Plotted rates are percentages rounded to two decimals.',
                                   b'The plot labels give percentages to one decimal place.')
            out.writestr(info, raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--books', type=Path, default=ROOT / 'revision/Source_Data')
    p.add_argument('--write', type=Path, help='Write into a separate directory, using --books as templates')
    args = p.parse_args()
    if args.write:
        assert args.write.resolve() != args.books.resolve()
        args.write.mkdir(parents=True,exist_ok=True)
    for num, tabs in changes(records()).items():
        path = args.books / f'Source_Data_Figure_{num}.xlsx'
        if args.write:
            write_book(path, args.write / path.name, tabs)
            path = args.write / path.name
        wb = load_workbook(path)
        for name, values in tabs.items():
            for key, expected in values.items():
                actual = wb[name][key].value
                assert expected==actual or (isinstance(expected, (int,float)) and
                    math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-110)), (
                    name,key,actual,expected)
        wb.close()
        print(path.name, sum(len(v) for v in tabs.values()), "values verified")


if __name__ == '__main__':
    main()
