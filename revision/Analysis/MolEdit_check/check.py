"""Run from project root. Reuse frozen responses, metadata, extracted outputs and ER flags."""
from pathlib import Path
import csv, json, gzip, re, statistics, sys
sys.path.insert(0,str(Path.cwd()))
from s2_success import s2_success
from s2_official_eval import calculate_similarity, mol_prop
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
dest = Path(__file__).resolve().parent
def scaffold(mol):
    if mol is None: return ''
    c = Chem.Mol(mol)
    Chem.RemoveStereochemistry(c)
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(c))
def data(f):
    with gzip.open(f,'rt') as h: return json.load(h)
def table(name,rows):
    with (dest/name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
rows=[]
models=('Chem-R','Chem-R-Faithful')
tasks=('Add','Del','Sub')
for mode in tasks:
    task='s2_MolEdit_'+mode+'Component'
    Q={}
    for model in models:
        base=Path('data/responses')/model/task
        meta=data(base/'metadata.json.gz')
        q=data(base/'output.json.gz')
        fn,=(Path('data/results')/model/task).glob('*hallucination_details.jsonl.gz')
        with gzip.open(fn,'rt') as f: ds={x['id']:x for x in map(json.loads,f)}
        assert len(q)==len(ds)==len(meta)==500 and set(meta)==set(ds)=={r['id'] for r in q}
        for r in q:
            i=r['id']
            src=meta[i]['source_molecule']
            assert src==r['gt'] and src in r['question']
            assert Q.setdefault(i,r['question'])==r['question']
            d=ds[i]
            pr=d.get('pred_smiles')
            if not pr:
                m=re.search(r'<answer>(.*?)</answer>',r['answer'] or '',re.S)
                pr=m.group(1).strip() if m else ''
            ok=bool(s2_success(task,pr,meta[i],r['question']))
            output=Chem.MolFromSmiles(pr) if pr else None
            valid=bool(output and mol_prop(pr,'validity'))
            assert not ok or valid
            sc=scaffold(Chem.MolFromSmiles(src))
            kept=bool(sc and valid and scaffold(output)==sc)
            sim=calculate_similarity(src,pr) if valid else None
            flag=d['hallucination_scores']['ER_factual_fabrication']>0
            rows.append(dict(edit=mode,model=model,id=i,valid=int(valid),success=int(ok),input_scaffold=int(bool(sc)),same_scaffold=int(kept),joint=int(kept and ok),tanimoto=sim,flag=int(flag)))
    assert len(Q)==500
assert len(rows)==3000
table('by_prompt.csv',rows)
out=[]
for mode in (*tasks,'all'):
    part=[x for x in rows if mode in (x['edit'],'all')]
    paired=[{x['id'] for x in part if x['model']==m and x['joint']} for m in models]
    common=paired[0]&paired[1]
    for m in models:
        xs=[x for x in part if x['model']==m]
        avg=statistics.mean(x['tanimoto'] for x in xs if x['valid'])
        counts={key:sum(x[key] for x in xs) for key in ['valid','success','input_scaffold','same_scaffold','joint']}
        out.append(dict(edit=mode,model=m,n=len(xs),**counts,mean_valid_tanimoto=round(avg,6),joint_both=len(common),flagged_joint_both=sum(x['flag'] for x in xs if x['id'] in common)))
table('summary.csv',out)
print(rdBase.rdkitVersion)
print((dest/'summary.csv').read_text())
