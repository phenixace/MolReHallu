"""Check published tables without the original model outputs."""
from pathlib import Path
import hashlib,json,pandas as pd,numpy as np
here=Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(here/(name+'.csv'))
def prompt(name):
    x=read(name+'_by_prompt')
    assert not x.duplicated(['model','task','id']).any()
    return x
v=read('Verifier_categories')
a=read('Verifier_aliases')
assert len(v)==v.category.nunique()==99 and len(a)==231
assert set(a.category)==set(v.category) and (v.status=='specific').sum()==93
b=prompt('Boron')
c=prompt('Caption')
assert b.groupby('model').size().eq(4956).all()
assert b.id.nunique()==4956
for data,name in [(b,'Boron'),(c,'Caption')]:
    print(name, data.groupby('model').size().to_dict())
for _,r in read('Boron_summary').iterrows():
    x=b[b.model==r.model]
    if r.subset=='valid_prediction_B':x=x[(x.prediction_B==1)&(x.valid_prediction==1)]
    elif r.subset!='all':x=x[x[r.subset]==1]
    assert len(x)==r.n
    for col in x.columns[3:]:assert x[col].sum()==r[col]
for _,r in read('Caption_summary').iterrows():
    x=c[c.model==r.model]
    for k in ['trace','caption','joint']:
        assert (x[k]>0).sum()==r[k+'_flagged']
        assert np.isclose(x[k].mean(),r['mean_ER_'+k])
    assert ((x.trace>0)&(x.caption>0)).sum()==r.both
    assert ((x.trace==0)&(x.caption>0)).sum()==r.caption_alone
    assert ((x.trace>0)&(x.caption==0)).sum()==r.trace_alone
ent=prompt('Entropy')
assert set(ent.loc[ent.task=='retrosynthesis','id'])==set(b.id)
checks=read('Entropy_sensitivity')
for _,r in checks.iterrows():
    x=ent[(ent.model==r.model)&(ent.task==r.task)]
    assert len(x)==r.n_prompts and (x.extracted>=2).sum()==r.n_k_ge_2
    assert np.isclose(r.mean_nats*r.n_prompts/r.n_k_ge_2,r.approx_mean_k_ge_2)
    if r.task=='retrosynthesis':assert np.isclose(x.strict_reactant_entropy.mean(),r.strict_mean)
g=checks.groupby('model')[['mean_nats','approx_mean_k_ge_2','strict_mean','overall']].mean()
assert np.allclose(g,read('Entropy_model_means').set_index('model').loc[g.index])
print('Five-model correlations with overall score')
print(g.corr().overall)
assert read("Trace_lengths").groupby("model").n.sum().eq(16056).all()
assert dict(read("Conditional_entropy").query("task=='retrosynthesis'").set_index("model").eligible_pairs)=={
    'Chem-R':4956,'Chem-R-Faithful':4956,'ChemDFM-R':4951}
print('Seven-task average entropy differences')
print(read('Conditional_entropy').groupby('model').swap_minus_real_nats.mean())
assert (read('Checkpoint_verification').original_sha256==read('Checkpoint_verification').release_sha256).all()
print('All checks passed.')
