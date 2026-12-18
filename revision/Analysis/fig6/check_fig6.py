"""Check the three Fig. 6 data sheets against recomputed CSVs. Read only."""
import argparse
import csv
import json
import math
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent


def tables(path):
    def read(name):
        with (path / name).open(newline='', encoding='utf-8') as f:
            yield from csv.DictReader(f)

    def quoted(value):
        return json.dumps(value, ensure_ascii=False)

    a = [(r['model'], r['id'], int(r['token_index']), int(r['strip_position']),
          quoted(r['text']), r['cat'], float(r['sal_norm']), float(r['strip_value']),
          quoted(r['region_text']), int(r['response_start']), int(r['response_end']),
          int(r['answer_target_changed'])) for r in read('fig6a_windows.csv')]
    yield '6a Trace windows', a

    b = [(r['model'], r['token_type'], int(r['n']), int(r['token_count']),
          float(r['saliency_share']), float(r['enrichment']), int(r['total_tokens']),
          float(r['token_frac'])) for r in read('fig6b_gradient.csv')
         if r['stratum'] == 'all' and r['token_type'] in ('SMILES_frag', 'FG_word', 'position_digit')]
    yield '6b Saliency enrichment', sorted(b)

    c = [(r['model'], int(r['n_both']), float(r['attn_smiles']), float(r['attn_fg']),
          1000 * float(r['attn_smiles']), 1000 * float(r['attn_fg']), int(r['n_all']),
          int(r['n_smiles']), int(r['n_fg'])) for r in read('fig6c_paired.csv')]
    yield '6c Trace attention', c


def check(args):
    book = load_workbook(args.book, read_only=True, data_only=True)
    for name, expected in tables(args.revised):
        values = list(book[name].iter_rows(min_row=3, values_only=True))
        if name.startswith('6b'):
            values.sort()
        assert len(expected) == len(values), name
        for row, given in zip(expected, values):
            assert len(row) == len(given), name
            for x, y in zip(row, given):
                if isinstance(x, float):
                    assert math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-15), (name, row, given)
                else:
                    assert x == y, (name, row, given)
        print(name, len(values), 'rows verified')
    book.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revised', type=Path, default=HERE/'revised')
    parser.add_argument('--book', type=Path,
                        default=HERE.parents[1]/'Source_Data'/'Source_Data_Figure_6.xlsx')
    check(parser.parse_args())
