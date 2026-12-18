"""From repository root, regenerate per-task denominators and matched absence checks."""
import json, gzip,csv,sys, collections, statistics as st, re, datetime
from pathlib import Path
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
P=Path(__file__).parent.resolve()
root=Path.cwd()
sys.path.insert(0,str(root))
from eval.extended.check_intermediates import WORD,SENTENCE,extract_think,diagnose_retrosynthesis,extract_answer_region
def table(f,rows):
    with (P/(f+'.csv')).open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cats=list(csv.DictReader(open(P.parent/'protocol/Verifier_categories.csv')))
generic={a['category'] for a in cats if a['status']=='generic'}
req={e:{a['category'] for a in cats if any(x.GetAtomicNum()==z for x in Chem.MolFromSmarts(a['SMARTS']).GetAtoms())} for e,z in [('O',8),('N',7)]}
# GetAtoms() omits atoms inside recursive SMARTS. Include required elements
# shared by the alternatives in each of these nested or disjunctive queries.
req["O"].update({"nitro","boronic_acid","sulfoxide"})
req["N"].update({"amino","azide","nitro","triazole"})
print(req,flush=True)
C=Path(__file__).resolve().parents[2]/'cohort.csv'
if not C.exists(): C=root/'revision'/'cohort.csv'
with C.open(newline='') as f:
    keep={row['id'] for row in csv.DictReader(f) if row['keep']=='1'}
assert len(keep)==4956
def load(m,t):
    with gzip.open(next((root/'data/results'/m/t).glob('*details*.gz'))) as f:return {str(a['id']):a for a in map(json.loads,f) if t!='retrosynthesis' or str(a['id']) in keep}
def resp(m,t):
    with gzip.open(root/'data/responses'/m/t/'output.json.gz') as f:return {str(a['id']):a for a in json.load(f)}
R,F='Chem-R','Chem-R-Faithful'
stages=['base-a','SFT',R,F]
models=stages+['ChemDFM-R','ether-0','DeepSeek-R1-Distill']
def struct(x):return x['details'].get('ER',{})
def claimed(x):return set(struct(x).get('claimed_fgs',[]) or [])
def flagged(x):return set(struct(x).get('fabricated_fgs',[]) or [])
def er(x):return x['hallucination_scores']['ER_factual_fabrication']
def ag(x):return x['overall_hallucination_score']
def pr(x):return bool(x.get('pred_valid'))
def mean(vals):return round(st.mean(vals),6)
if True:
    gt=resp(R,'cap2mol')
    els={k:{a.GetSymbol() for a in Chem.MolFromSmiles(x['gt']).GetAtoms()} for k,x in gt.items()}
    co={m:load(m,'cap2mol') for m in stages}
    strata=[]
    for e in req:
        keys=[k for k in gt if e not in els[k]]
        for group,ids in [('All',keys),('Same specific count',[k for k in keys if len(claimed(co[R][k])-generic)==len(claimed(co[F][k])-generic)]),('R length < 2000',[k for k in keys if co[R][k]['reasoning_length']<2000]),('R length >= 2000',[k for k in keys if co[R][k]['reasoning_length']>=2000])]:
            a={'Absent':e,'Subset':group,'Targets':len(ids)}
            for m in stages:
                a[m]=sum(bool(flagged(co[m][k])&req[e]) for k in ids)
            print(a,flush=True);strata.append(a)
    table('Elements',strata)
    table('Element_rules',[{'Category':a['category'],'Requires O':int(a['category'] in req['O']),'Requires N':int(a['category'] in req['N'])} for a in cats])
out=[]
for m in models:
    for t in sorted((root/'data/results'/m).iterdir()):
        if not t.is_dir() or not (t.name.startswith('s2_') or t.name in ('cap2mol','mol2cap','retrosynthesis')):continue
        v=list(load(m,t.name).values())
        r=dict(Model=m,Task=t.name,N=len(v),Valid=sum(map(pr,v)),Nonempty_trace=sum(x.get('reasoning_length',0)>0 for x in v),Any_category=sum(bool(claimed(x)) for x in v),Specific=sum(bool(claimed(x)-generic) for x in v),Zero_ER=sum(er(x)==0 for x in v),Zero_without_category=sum(er(x)==0 and not claimed(x) for x in v),Valid_with_category=sum(pr(x) and bool(claimed(x)) for x in v),ER_mean=mean(er(x) for x in v),ER_valid_recognized=mean([er(x) for x in v if pr(x) and claimed(x)] or [0]),Aggregate=mean(ag(x) for x in v))
        if t.name=='cap2mol':
            r['Aggregate_invalid_IO100']=mean(ag(x) if pr(x) else (.15*x['hallucination_scores']['IR_self_contradiction']+.25*er(x)+25)/.65 for x in v)
            print(r,flush=True)
        else:r['Aggregate_invalid_IO100']=''
        out.append(r)
assert len(out)==84
table('Response_counts',out)
details=[]
for m in [R,F]:
    d=load(m,'retrosynthesis')
    assert set(d)==keep
    rows=resp(m,'retrosynthesis')
    a=[]
    for i,x in d.items():
        row=rows[i]; trace=extract_think(row['answer']) or ''
        hit=bool(WORD.search(trace)); y=x
        if hit:
            ans=extract_answer_region(row['answer'])
            mod='\n'.join(s for s in SENTENCE.split(trace) if not WORD.search(s))
            y=diagnose_retrosynthesis(row['question'],f'<think>{mod}</think>\n<answer>{ans}</answer>',row['gt'],verbose=True)
            assert flagged(y)<=flagged(x)
        a.append([hit,len(flagged(x)),len(flagged(y)),er(x),er(y)])
    for ix in [False,True]:
        v=[r for r in a if not ix or r[0]]
        r=dict(Model=m,Subset='Explicit' if ix else 'All',N=len(v),Original_flags=sum(x[1]>0 for x in v),Residual_flags=sum(x[2]>0 for x in v),Categories_before=sum(x[1] for x in v),Categories_after=sum(x[2] for x in v),ER_before=mean(x[3] for x in v),ER_after=mean(x[4] for x in v))
        print(r,flush=True);details.append(r)
table('Intermediate',details)
