"""Verify Fig. 2b from cluster sizes and the published task-level scores. No model needed."""
import pandas as pd,numpy as np,math,json
from pathlib import Path
d=Path(__file__).resolve().parent
def read(k):return pd.read_csv(d/(k+'.csv'),dtype={'id':str},keep_default_na=False)
a=read('Entropy_by_task')
den=read('Entropy_by_prompt')
v=read('Faithful_draws')
hist=read('Archive_clusters')
j=json.loads((d/'Faithful_sampling.json').read_text())
key=['model','task']
m='Chem-R-Faithful'
assert len(a)==60 and a.model.nunique()==5 and a.task.nunique()==12 and not a.duplicated(key).any()
assert len(den)==80280 and den.samples.eq(10).all() and len(v)==16056 and len(hist)==64224
assert v.order.is_monotonic_increasing and v.order.is_unique and v.order.between(0,16106).all()
assert v.model.eq(m).all() and not hist.model.eq(m).any()
assert v.samples.sum()==j['draws']==160560
keep=set(v.loc[v.task=='retrosynthesis', 'id'])
assert len(keep)==4956
for _,df in den.loc[den.task=='retrosynthesis'].groupby('model'):
    assert set(df.id)==keep
cohort=d.parents[1]/'cohort.csv'
if not cohort.exists():
    cohort=Path.cwd()/'revision/cohort.csv'
if cohort.exists():
    assert keep==set(pd.read_csv(cohort).query('keep==1').id)
assert v.extracted.sum()==j['extracted'] and (v.extracted<2).sum()==j['fewer_than_two']
assert v.length_limit.sum()==j['token_limit'] and v.completion_tokens.sum()==j['completion_tokens']
def stats(c):
    sizes=[int(i) for i in str(c).split('|') if i]
    n=sum(sizes)
    h=-sum(x/n*math.log(x/n) for x in sizes) if n>1 else 0.
    return n,h
allrows=pd.concat([v,hist],ignore_index=True)
assert not allrows.duplicated(key+['id']).any()
for count,h,c in zip(allrows.extracted,allrows.entropy_nats,allrows.cluster_sizes):
    n,e=stats(c)
    assert n==count and round(e,4)==h
for count,h,c in zip(v.extracted,v.strict_reactant_entropy,v.exact_reactant_sizes):
    if h!='':
        n,e=stats(c)
        assert n==count and abs(e-float(h))<1e-12
merge=allrows.merge(den,on=key+['id','extracted'],validate='one_to_one')
assert len(merge)==len(den)
report=read('Archive_recheck').set_index(key)
for _,r in a.iterrows():
    x=allrows[(allrows.model==r.model)&(allrows.task==r.task)]
    assert len(x)==r.n_prompts==r.attempts/10
    assert x.extracted.sum()==r.extracted and (x.extracted<2).sum()==r.fewer_than_two
    assert all((x.extracted==i).sum()==r['k'+str(i)] for i in range(11))
    mu=round(float(x.entropy_nats.mean()),4)
    if r.model==m:assert mu==r.mean_nats
    else:
        row=report.loc[(r.model,r.task)]
        assert row.recheck_nats==mu and r.mean_nats==row.archived_nats
main=read('Entropy_model_means').set_index('model')
saved=main.mean_nats.corr(main.overall)
check=allrows.groupby(key).entropy_nats.apply(lambda x:round(float(x.mean()),4)).groupby(level=0).mean()
sensitivity=allrows[allrows.extracted>=2].groupby(key).entropy_nats.mean().groupby(level=0).mean()
assert np.isclose(saved,j['correlation']['mean_nats'])
print('Original four and freshly sampled Faithful:',saved)
print('All five reclustered from ordered draws:',check.corr(main.overall))
print('All five reclustered, k >= 2:',sensitivity.corr(main.overall))
print('Prompt-level cluster counts and means verified.')
