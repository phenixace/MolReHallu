"""Use the same forward ER rule as the USPTO-50k experiment, on frozen ChemIQ generations. Run from project root."""
import sys,tarfile,json,csv,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path.cwd()))
import diagnose_multitask as detector
from rdkit import RDLogger,Chem,rdBase
from eval.extended.forward.score import score
RDLogger.DisableLog("rdApp.*")
out=Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit('Usage: score.py PATH_TO_FROZEN_CHEMIQ_TAR_GZ')
src=Path(sys.argv[1])
models=('Chem-R','Chem-R-Faithful')
data=[]
assert detector.DH.HAS_RDKIT
with tarfile.open(src) as ar:
    def read(f):
        a=list(map(json.loads,ar.extractfile(f)))
        assert len(a)==len(set(x['id'] for x in a))==72
        return {x['id']:x for x in a}
    examples=read("examples.jsonl")
    assert set(Counter(x['reaction_id'] for x in examples.values()).values())=={2}
    assert len(set((x['reaction_id'],x['representation']) for x in examples.values()))==72
    for model in models:
        outputs=read(model+'.results.jsonl')
        assert outputs.keys()==examples.keys()
        for idx,x in examples.items():
            r=outputs[idx]
            assert all(r[k]==x[k] for k in ('input_smiles','prompt','reference_product','reaction_id','representation'))
            assert r['model']==model
            assert r['exact_no_stereo']==score("chemiq",r['raw'],x['reference_product'])['exact']
            assert all(Chem.MolFromSmiles(s) for s in x['input_smiles'].split('.'))
            d=detector.diagnose_reaction_prediction(x['input_smiles'],r['raw'],x['reference_product'],verbose=True)
            fg=d['details']['ER']
            er=d['hallucination_scores']['ER_factual_fabrication']
            names=set(fg['claimed_fgs'])
            wrong=set(fg['fabricated_fgs'])
            assert er==round(60*len(wrong)/max(1,len(names)),2)
            data.append(dict(model=model,id=idx,reaction=x['reaction_id'],representation=x['representation'],valid=r['valid_product'],exact=r['exact_no_stereo'],has_trace=bool(detector.DH.extract_think(r['raw'])),er=er,flag=er>0,claimed='|'.join(sorted(names)),unsupported='|'.join(sorted(wrong))))
with (out/'per_prompt.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys())
    w.writeheader()
    w.writerows(data)
def summary(x):
    n=len(x)
    return dict(n=n,with_trace=sum(r['has_trace'] for r in x),matched=sum(r['exact'] for r in x),flagged=sum(r['flag'] for r in x),pct=round(100*sum(r['flag'] for r in x)/n,1))
report=dict(archive_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),rdkit=rdBase.rdkitVersion)
for c in ['all','canonical','randomized','both_correct','both_valid']:
    rows=data
    if c in ['canonical','randomized']: rows=[x for x in data if x['representation']==c]
    if c.startswith('both'):
        k='exact' if c=='both_correct' else 'valid'
        counts=Counter(x['id'] for x in data if x[k])
        rows=[x for x in data if counts[x['id']]==2]
    report[c]={m:summary([x for x in rows if x['model']==m]) for m in models}
    print(c, report[c])
assert all(x['matched']==17 for x in report['all'].values())
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
