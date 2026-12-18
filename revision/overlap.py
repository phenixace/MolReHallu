"""Check test IDs and graph pairs. Optionally verify the full upstream split from its source CSV."""
import argparse
import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent


@lru_cache(maxsize=None)
def graph(text):
    mol = Chem.MolFromSmiles(text.strip())
    if not mol or not mol.GetNumAtoms():
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def main(source):
    RDLogger.DisableLog("rdApp.*")
    path=ROOT/'training/dataset/train.parquet'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a6804d3c280877ceac277c06945d23e0b352011df8eac9510f07e5248fc7d3bf'
    train=pq.read_table(path,columns=['problem','answer'],filters=[('task','=','retrosynthesis')])
    continued={(graph(x['problem'].split('Product: ')[-1]),graph(x['answer'])) for x in train.to_pylist()}
    assert train.num_rows==20000 and len(continued)==19961
    with (BASE/'cohort.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==5007
    def read(model):
        with gzip.open(ROOT/'data/responses'/model/'retrosynthesis/output.json.gz','rt') as f:
            return {r['id']:(graph(r['question']),graph(r['gt'])) for r in json.load(f)}
    tests=read('Chem-R')
    assert tests==read('Chem-R-Faithful') and len(tests)==5007
    with (BASE/'baseline/upstream_matches.csv').open() as f:
        matched={r['id'] for r in csv.DictReader(f)}
    assert len(matched)==45
    if source:
        assert hashlib.sha256(source.read_bytes()).hexdigest()=='1d69b90a299bd255b00342ccd15c3bc11d6c3047a3fecefaec539c3d04168dc9'
        with source.open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==50016
        def decode(x):
            a,p=x['reactions'].split('>>')
            return graph(p),graph(a)
        assert all(tests[f'uspto_test_{i}']==decode(row) for i,row in enumerate(rows[-5007:]))
        pairs={decode(r) for r in rows[:40002] if r['reactions'].count('>>')==1}
        assert matched=={i for i,t in tests.items() if t in pairs}
        print("Full source file verified against the archived graph matches.")
    else:
        print("Using archived upstream matches. Supply --source USPTO_50K.csv to recompute them.")
    seen={}
    selected=set()
    for i,r in enumerate(audit):
        key=f'uspto_test_{i}'
        assert r['id']==key and int(r['record'])==i
        pair=tests[key]
        assert all(pair)
        if pair in continued:
            assert key in matched
        reason=('duplicate' if pair in seen else 'continuation' if pair in continued
                else 'upstream_train' if key in matched else 'keep')
        assert r['reason']==reason and r['duplicate_of']==seen.get(pair,'')
        assert int(r['keep'])==(reason=='keep')
        if reason=='keep':
            selected.add(pair)
        seen.setdefault(pair,key)
    assert len(seen)==5001 and len(selected)==4956 and not selected & continued
    assert sum(pair in continued for pair in tests.values())==23
    print("Verified 4,956 unique graph pairs. The 45 upstream matches include 23 continuation matches.")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    if not __debug__:
        parser.error('Run without -O.')
    main(parser.parse_args().source)
