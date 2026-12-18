"""Compute entropy from ordered fresh draws with the repository's reference scorer.

python score.py PATH_TO_MOLREHALLU PATH_TO_DRAWS WORKDIR
With --final, also supply --baseline and --figure for the four historical rows and scores.
Use --out to specify the directory for the complete tables.
"""
import argparse,hashlib,csv,gzip,json,math,os,sys
from pathlib import Path
from collections import Counter
from functools import lru_cache
import multiprocessing as mp
M="Chem-R-Faithful"
A='9320d7f75e7636d09cbf5118ef2b8df8436c79cc3aab22af9e2ac4d5f8d4950b'
def sha(s):return hashlib.sha256(s).hexdigest()
def read(p):return json.loads(p.read_text())
def loadcsv(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,v):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=v[0].keys());w.writeheader();w.writerows(v)
def H(sizes):
    n=sum(sizes)
    return -sum(c/n*math.log(c/n) for c in sizes) if n>1 else 0.
def load_scorer(root):
    global se
    sys.path.insert(0,str(root))
    import semantic_entropy as se
    assert se.HAS_RDKIT
    # Cache pure repeated calls only within each worker. Do not reorder the draws.
    for fn in ('_canonical','_parse_mol','tanimoto_similarity'):
        setattr(se,fn,lru_cache(2048)(getattr(se,fn)))
    se.TASK_SIM_FNS['cap2mol']=se.tanimoto_similarity
def strict(s):
    return tuple(sorted(se._canonical(x.strip()) or x.strip() for x in s.split('.') if x.strip()))
def run(item):
    path,cache,expected,code=item
    digest=sha(path.read_bytes())
    worker=int(path.parent.name);offset=int(path.name[:5])
    out=cache/f'{worker}.{offset:05}.{digest}.{code}.csv'
    if out.exists(): return out
    results=[]
    with gzip.open(path,'rt') as fh:
        for j,line in enumerate(fh):
            x=json.loads(line)
            a,b=x['task'],x['id']
            assert (a,b,x['question_sha256'])==expected[j]
            kind='cap2mol' if a.startswith('s2_') else a
            assert kind in ('cap2mol','mol2cap','retrosynthesis')
            samples=x['completions']
            assert len(samples)==len(x['finish'])==len(x['tokens'])==10
            assert set(x['finish']) <= {'stop','length'} and min(x['tokens'])>0 and max(x['tokens'])<=4096
            v=se.compute_semantic_entropy(samples,task=kind)
            values=[s for s in map(se.TASK_EXTRACTORS[kind],samples) if s is not None]
            assert v['n_valid']==len(values)==sum(v['cluster_sizes'])
            assert round(H(v['cluster_sizes']),4)==v['semantic_entropy']
            st=list(Counter(strict(s) for s in values).values()) if kind=='retrosynthesis' else None
            results.append(dict(model=M,task=a,id=b,samples=10,extracted=len(values),
                strict_reactant_entropy=H(st) if st is not None else '',kind=kind,order=(j+offset)*2+worker,
                entropy_nats=v['semantic_entropy'],cluster_sizes='|'.join(map(str,v['cluster_sizes'])),
                exact_reactant_sizes='|'.join(map(str,st or [])),length_limit=x['finish'].count('length'),
                completion_tokens=sum(x['tokens']),question_sha256=x['question_sha256'],prompt_sha256=x['prompt_sha256']))
    assert len(results)==len(expected)
    tmp=out.with_suffix('.tmp')
    writecsv(tmp,results);tmp.replace(out)
    return out
def final(args,records,expected,paths,meta):
    import pandas as pd, numpy as np, rdkit
    dest=args.out;dest.mkdir(exist_ok=True,parents=True)
    assert len(records)==len(expected)==16107 and len(paths)==64
    assert [(r['task'],r['id'],r['question_sha256']) for r in records]==expected
    assert len({(r['task'],r['id']) for r in records})==16107
    for rank in (0,1):
        f=read(args.draws/str(rank)/'finished.json')
        n=len(expected[rank::2]);assert f=={'n':n,'attempts':10*n}
    stats=[]
    for t in sorted({r['task'] for r in records}):
        rows=[r for r in records if r['task']==t]
        k=Counter(int(r['extracted']) for r in rows)
        mean=round(float(np.mean([float(r['entropy_nats']) for r in rows])),4)
        st=np.mean([float(r['strict_reactant_entropy']) for r in rows]) if t=='retrosynthesis' else ''
        stats.append(dict(model=M,task=t,kind=rows[0]['kind'],n_prompts=len(rows),attempts=len(rows)*10,
            extracted=sum(i*n for i,n in k.items()),fewer_than_two=k[0]+k[1],**{f'k{i}':k[i] for i in range(11)},
            mean_nats=mean,strict_reactant_nats=st))
        print(t,len(rows),mean,'k<2:',k[0]+k[1],'truncated',sum(int(r['length_limit']) for r in rows))
    assert len(stats)==12
    oldtasks=[x for x in loadcsv(args.baseline/'Entropy_by_task.csv') if x['model']!=M]
    oldrows=[x for x in loadcsv(args.baseline/'Entropy_by_prompt.csv') if x['model']!=M]
    assert len(oldtasks)==48 and len(oldrows)==64428
    assert {(a,b) for a,b,c in expected}=={(v['task'],v['id']) for v in oldrows if v['model']=='Chem-R'}
    writecsv(dest/'Faithful_draws.csv',records)
    writecsv(dest/'Entropy_by_prompt.csv',oldrows+[{k:r[k] for k in oldrows[0]} for r in records])
    writecsv(dest/'Entropy_by_task.csv',oldtasks+stats)
    a=pd.read_csv(dest/'Entropy_by_task.csv')
    overall=pd.read_excel(args.figure,sheet_name='Task measurements',header=1,usecols=[0,2,6])
    overall.columns=['model','task','overall']
    d=a.merge(overall,on=['model','task'],how='left',validate='one_to_one')
    assert len(d)==60 and d.overall.notna().all() and d.attempts.sum()==805350
    d['n_k_ge_2']=d.n_prompts-d.fewer_than_two
    d['approx_mean_k_ge_2']=d.n_prompts*d.mean_nats/d.n_k_ge_2
    d['strict_mean']=d.strict_reactant_nats.fillna(d.mean_nats)
    d[['model','task','n_prompts','n_k_ge_2','mean_nats','approx_mean_k_ge_2','strict_mean','overall']].to_csv(dest/'Entropy_sensitivity.csv',index=False)
    g=d.groupby('model')[['mean_nats','approx_mean_k_ge_2','strict_mean','overall']].mean()
    before=pd.read_csv(args.baseline/'Entropy_model_means.csv').set_index('model').drop(index=M,errors='ignore')
    np.testing.assert_allclose(g.loc[before.index],before,atol=1e-12,rtol=0)
    g.to_csv(dest/'Entropy_model_means.csv')
    report=dict(protocol=meta,scoring=dict(rdkit=rdkit.__version__,numpy=np.__version__,scorer_sha256=sha((args.root/'semantic_entropy.py').read_bytes())),
        files={str(p.relative_to(args.draws)):sha(p.read_bytes()) for p in paths},draws=10*len(records),
        extracted=sum(s['extracted'] for s in stats),fewer_than_two=sum(s['fewer_than_two'] for s in stats),
        token_limit=sum(int(x['length_limit']) for x in records),completion_tokens=sum(int(x['completion_tokens']) for x in records),
        correlation=g.corr().overall.iloc[:3].to_dict(),means=g.to_dict(orient='index'))
    (dest/'Faithful_sampling.json').write_text(json.dumps(report,indent=2)+'\n')
    print(g.to_string(),g.corr().overall,sep='\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for v in ('root','draws','cache'):p.add_argument(v,type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--final',action='store_true')
    for v in ('out','baseline','figure'):p.add_argument('--'+v,type=Path)
    args=p.parse_args()
    files=sorted((args.root/'data/responses'/M).glob('*/output.json.gz'))
    assert len(files)==12 and sha(b''.join(x.read_bytes() for x in files))==A
    expected=[(x.parent.name,str(e['id']),sha(e['question'].encode())) for x in files for e in json.load(gzip.open(x,'rt'))]
    assert len(expected)==16107
    args.cache.mkdir(exist_ok=True,parents=True)
    import rdkit;code=sha(rdkit.__version__.encode()+Path(__file__).read_bytes()+(args.root/'semantic_entropy.py').read_bytes())[:12]
    paths=[];meta=[];items=[]
    for rank in (0,1):
        d=args.draws/str(rank);u=read(d/'protocol.json');meta.append(u)
        assert u['rank']==u['seed']==rank and u['n']==10 and u['top_p']==.95 and u['temperature']==.8
        assert u['archive_sha256']==A and u['batch']==256 and u['checkpoint']=='easyr1_merged_v8_coupled/global_step_936'
        chunk=expected[rank::2]
        for f in sorted(d.glob('*.jsonl.gz')):
            off=int(f.name[:5]);assert off%256==0
            paths.append(f);items.append((f,args.cache,chunk[off:off+256],code))
    assert all(meta[0][k]==meta[1][k] for k in meta[0] if k not in ('rank','seed','prompts'))
    with mp.get_context('spawn').Pool(args.workers,initializer=load_scorer,initargs=(args.root.resolve(),)) as pool:
        outputs=pool.map(run,items,chunksize=1)
    rec=sorted([r for f in outputs for r in loadcsv(f)],key=lambda r:int(r['order']))
    print('Verified batches',len(paths),'prompts',len(rec),'extractions',sum(int(r['extracted']) for r in rec),'draws',10*len(rec),'length cuts',sum(int(r['length_limit']) for r in rec),flush=True)
    if args.final:final(args,rec,expected,paths,meta)
if __name__=='__main__':main()
