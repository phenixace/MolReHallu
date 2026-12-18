"""Reproduce the USPTO-50k boron screen on the released, frozen diagnostics."""
from pathlib import Path
import sys,re,csv,gzip,json
from functools import lru_cache
from collections import Counter
out=Path(__file__).resolve().parent
import os
root=Path(os.environ.get('MOLREHALLU_ROOT',Path.cwd())).resolve()
if not (root/'diagnose_hallucination.py').is_file():
    raise SystemExit('Run from the MolReHallu release root or set MOLREHALLU_ROOT.')
sys.path.insert(0,str(root))
from rdkit import Chem,RDLogger
import diagnose_hallucination as dh
import diagnose_multitask as dm
RDLogger.DisableLog('rdApp.*')
cat='boronic_acid'
patterns={
 'B':'[#5]',
 'original':dh.FUNCTIONAL_GROUP_DB[cat][0],
 'acid_like':'[#6]~[BX3]([OX2H,OX1-])[OX2H,OX1-]',
 'ester_like':'[#6]~[BX3]([OX2]~[#6])[OX2]~[#6]',
 'N_neighbor':'[#5]~[#7]',
 'four_coordinate':'[#5X4]'
}
qs={k:Chem.MolFromSmarts(v) for k,v in patterns.items()}
# The broad lexical screen is descriptive. It is never used to change a score.
mention=r'\b(?:boron[a-z]*|boran[a-z]*|borox[a-z]*|bpin|bcat|bodipy)\b'
def write_csv(name,rows):
    with open(out/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@lru_cache(maxsize=65536)
def hits(s):
    if 'B' not in s and 'b' not in s:return set()
    m=dh.parse_mol(s)
    if m is None:return set()
    return {k for k,p in qs.items() if m.HasSubstructMatch(p)}
def aggregate(s):
    return set().union(*(hits(x) for x in dm._split_reactants(s)))
C=Path(__file__).resolve().parents[2]/'cohort.csv'
if not C.exists(): C=root/'revision'/'cohort.csv'
with C.open(newline='') as f:
    keep={row['id'] for row in csv.DictReader(f) if row['keep']=='1'}
assert len(keep)==4956
rows=[]
for model in ['Chem-R','Chem-R-Faithful']:
    dia=next((root/'data/results'/model/'retrosynthesis').glob('*.jsonl.gz'))
    resp=root/'data/responses'/model/'retrosynthesis/output.json.gz'
    ans={str(x['id']):x for x in json.load(gzip.open(resp,'rt'))}
    for s in gzip.open(dia,'rt'):
        r=json.loads(s)
        if str(r["id"]) not in keep:continue
        q=ans[str(r['id'])]
        er=r['details']['ER']
        trace=dh.extract_think(q['answer']) or q['answer']
        pred=aggregate(dm._extract_answer(q['answer']))
        prod=aggregate(q['question'])
        ref=aggregate(q['gt'])
        claim=cat in er['claimed_fgs']
        flags=set(er['fabricated_fgs'])
        assert (cat in flags)==(claim and 'original' not in (prod|pred))
        row=dict(model=model,task='retrosynthesis',id=r['id'],valid_prediction=int(r['pred_valid']),
                 broad_mention=int(bool(re.search(mention,trace,re.I)) or claim),
                 claimed=int(claim),flagged_category=int(cat in flags),only_flag=int(flags=={cat}),
                 any_flag=int(bool(flags)),any_flag_after_omission=int(bool(flags-{cat})))
        for name,scope in [('reference',ref),('product',prod),('prediction',pred)]:
            for k in qs:row[name+'_'+k]=int(k in scope)
            row[name+'_other']=int('B' in scope and not (scope & {'acid_like','ester_like','N_neighbor','four_coordinate'}))
        rows.append(row)
assert len(rows)==9912
write_csv('Boron_by_prompt.csv',rows)
g=[]
for m in ['Chem-R','Chem-R-Faithful']:
    z=[r for r in rows if r['model']==m]
    for ss in ['all','reference_B','valid_prediction','valid_prediction_B','broad_mention','claimed','flagged_category','only_flag']:
        def keep(r):
            if ss=='all':return True
            if ss=='valid_prediction_B':return r['valid_prediction'] and r['prediction_B']
            return r[ss]
        sub=[r for r in z if keep(r)]
        d=dict(model=m,subset=ss,n=len(sub),**{k:sum(r[k] for r in sub) for k in list(z[0])[3:]})
        g.append(d)
        print(m,ss,len(sub),'claimed/flags/sole',d['claimed'],d['flagged_category'],d['only_flag'],'ref/pred',[[v for k,v in d.items() if k.startswith(prefix)] for prefix in ['reference_','prediction_']])
write_csv('Boron_summary.csv',g)
(out/'Boron_rules.json').write_text(json.dumps(dict(structural_patterns=patterns,broad_mention_or_original_alias=mention),indent=2)+'\n')
