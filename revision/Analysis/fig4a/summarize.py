"""Check the counterfactuals against archived UID alignment and compute panel 4a."""
from pathlib import Path
import json,csv,statistics,math
from collections import Counter
here=Path(__file__).resolve().parent
allrows=list(csv.DictReader(open(here/'archive_alignment.csv')))
ops=['d_wrong_cot','d_syn_cot','d_wrong_input']
summary=[]; detail=[]; sensitivity=[]
def add_csv(name,rows):
    with (here/name).open('w') as f:
        w=csv.DictWriter(f,list(rows[0])); w.writeheader();w.writerows(rows)
def avg(z): return statistics.fmean(z)
for m in ['Chem-R','ChemDFM-R']:
    src=[r for r in allrows if r['model']==m]
    scores=[json.loads(x) for x in (here/(m+'.scores.jsonl')).read_text().splitlines()]
    byid={(s['id'],s['arm']):s for s in scores}
    assert len(byid)==len(scores)
    assert set(byid)=={(r['id'],op) for r in src for op in ['base']+ops if op=='base' or r[op]}
    for op in ops:
        values=[]
        for r in src:
            if r[op]=='':continue
            b=byid[r['id'],'base']
            z=byid[r['id'],op]
            assert b['n_answer']==z['n_answer']
            a=z['answer_logp']-b['answer_logp']
            suffix=z['suffix_logp']-b['suffix_logp']
            assert math.isfinite(a) and math.isfinite(suffix)
            rec=dict(model=m,operation=op,uid=r['id'],shared=bool(r['input_term']),archived=float(r[op]),
                     suffix=suffix,answer=a,first_skipped=b['first_skipped'],n_trailing=b['n_trailing'])
            values.append(rec);detail.append(rec)
        for sub in ('all','shared','derived'):
            v=[r for r in values if sub=='all' or r['shared']==(sub=='shared')]
            if not v:continue
            avg_values={k:avg([r[k] for r in v]) for k in ['archived','suffix','answer']}
            sensitivity.append(dict(model=m,operation=op,subset=sub,n=len(v),
                n_first_skip=sum(r['first_skipped'] for r in v),**avg_values))
            if sub=='all':
                value=avg_values['answer']
                summary.append(dict(model=m,operation=op,n=len(v),mean=value,plotted=round(value,5)))
    print(m,'rows',len(src),'rescores',len(scores))
add_csv('revised.csv',summary)
add_csv('sensitivity.csv',sensitivity)
add_csv('paired_deltas.csv',detail)
