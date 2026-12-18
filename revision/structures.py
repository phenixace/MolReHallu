"""Recompute the filtered retrosynthesis coverage in Supplementary Table 1.
Run from the MolReHallu repository root. No access to model weights is needed.
"""
from pathlib import Path
import csv, gzip, json, sys
from collections import Counter
from functools import lru_cache
import pyarrow.parquet as pq
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
from diagnose_hallucination import _get_mol_fgs
RDLogger.DisableLog('rdApp.*')


@lru_cache(maxsize=200000)
def canon(raw):
    if not raw or not raw.strip():
        return ''
    mol = Chem.MolFromSmiles(raw.strip())
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol and mol.GetNumAtoms() else ''


@lru_cache(maxsize=80000)
def describe(graph):
    m = Chem.MolFromSmiles(graph)
    scaffold = MurckoScaffold.GetScaffoldForMol(m)
    Chem.RemoveStereochemistry(scaffold)
    return (m.GetNumHeavyAtoms(), m.GetRingInfo().NumRings(), Chem.MolToSmiles(scaffold,isomericSmiles=False),
            {a.GetSymbol() for a in m.GetAtoms()}, set(_get_mol_fgs(m)), len(Chem.GetMolFrags(m)))


def train_graphs():
    graphs = set()
    for row in pq.read_table('training/dataset/train.parquet',columns=['task','problem','answer']).to_pylist():
        t, q, a = row['task'], row['problem'], row['answer']
        if t == 'cap2mol':
            graphs.add(canon(a))
        elif t == 'mol2cap':
            graphs.add(canon(q.rsplit('SMILES:',1)[1]))
        elif t == 'retrosynthesis':
            graphs.update([canon(q.rsplit('Product:',1)[1]),canon(a)])
        else:
            graphs.add(canon(json.loads(a)['metadata'].get('source_molecule','')))
    graphs.discard('')
    return graphs


def survey(raws, train):
    present = list(filter(bool, map(canon,raws)))
    heavy, rings, scaffolds = [], [], set()
    elements, groups, components = Counter(), Counter(), Counter()
    acyclic = 0
    for g in present:
        h, r, s, e, f, c = describe(g)
        heavy.append(h)
        rings.append(r)
        elements.update(e)
        groups.update(f)
        components[c] += 1
        if s:
            scaffolds.add(s)
        else:
            acyclic += 1
    metrics = [len(raws), len(present),len(raws)-len(present),len(set(present)),acyclic,len(scaffolds),
               *np.percentile(heavy,[25,50,75]).tolist(),*np.percentile(rings,[25,50,75]).tolist(),
               sum(n for c,n in components.items() if c>1),sum(g in train for g in present)]
    return metrics, {'Element':elements, 'Verifier category':groups, 'Component count':components}


def calculate():
    old=load_workbook(BASE/'baseline/Source_Data/Supplementary_Table_1.xlsx',read_only=True,data_only=True)
    keep={x['id'] for x in csv.DictReader((BASE/'cohort.csv').open()) if x['keep']=='1'}
    with gzip.open('data/responses/Chem-R/retrosynthesis/output.json.gz','rt') as f:
        src=json.load(f)
    train=train_graphs()
    result={}
    for r in list(old['Structures'].values)[1:]:
        if r[0]!='retrosynthesis':
            continue
        role,m=r[1:3]
        if m=='Shared':
            fields={x['id']:x['question' if role=='Input' else 'gt'] for x in src}
        else:
            with gzip.open(f'data/results/{m}/retrosynthesis/{m}_retrosynthesis_hallucination_details.jsonl.gz','rt') as f:
                fields={x['id']:('.'.join(x['pred_reactants_canonical']) if x['pred_valid'] else '') for x in map(json.loads,f)}
        assert len(fields)==5007 and keep<=fields.keys()
        oldmetrics, _ = survey(list(fields.values()),train)
        assert tuple(oldmetrics)==tuple(r[3:]), (m,r,oldmetrics)
        metrics, counts=survey([v for k,v in fields.items() if k in keep],train)
        result[role+'|'+m]=[metrics,counts]
        print(role,m,metrics,flush=True)
    old.close()
    return result


if __name__=='__main__':
    s=calculate()
    if '--export' in sys.argv:
        Path(sys.argv[sys.argv.index('--export')+1]).write_text(json.dumps(s,sort_keys=True))
    else:
        book=load_workbook(BASE/'Source_Data/Supplementary_Table_1.xlsx',read_only=True,data_only=True)
        for name in ['Structures','Features']:
            for r in book[name].values:
                if r[0]=='retrosynthesis':
                    metrics,counts=s[r[1]+'|'+r[2]]
                    if name=='Structures':
                        assert list(r[3:])==metrics
                    else:
                        key=int(r[4]) if r[3]=='Component count' else r[4]
                        assert r[5]==counts[r[3]][key] and r[6]==metrics[1],r
        print('Structure and feature counts match.')
