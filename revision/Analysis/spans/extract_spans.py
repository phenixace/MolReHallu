"""Audit original draft candidates and the separate coverage readout in Fig. 5e."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,re,sys
from collections import Counter
from functools import lru_cache
from rdkit import Chem,rdBase,RDLogger

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path.cwd(),help='MolReHallu release root')
parser.add_argument('--paired',type=Path,help='Optional independent check against the full paired.csv')
parser.add_argument('--out',type=Path,default=HERE)
args=parser.parse_args()
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
repo=args.root.resolve()
sys.path.insert(0,str(repo))
from eval import cot_drift as drift
RDLogger.DisableLog('rdApp.*')
task='retrosynthesis'
models=['Chem-R','Chem-R-Faithful']

def sha(s):
    return hashlib.sha256(s).hexdigest()
def save(name,rows):
    if not rows:raise ValueError('No rows in '+name)
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
@lru_cache(maxsize=50000)
def graph(s):
    m=Chem.MolFromSmiles(s)
    if m is None:return ''
    return Chem.MolToSmiles(m,isomericSmiles=True)
def parts(s):
    return set(s.split('.')) if s else set()
def group(ref,graphs):
    if ref in graphs:return 'single_span'
    return 'distributed' if parts(ref)<=set().union(*(parts(g) for g in graphs)) else 'incomplete'
@lru_cache(maxsize=30000)
def extra(s):
    t=s.rstrip('.')
    if t!=s and t in drift.find_draft_smiles(t):return t,0,'trim_period'
    if t.startswith('(') and t.endswith(')') and t[1:-1] in drift.find_draft_smiles(t[1:-1]):
        return t[1:-1],1,'trim_parentheses_and_optional_period'
    return '',0,''
def flags(g,product,ref):
    z=parts(g)
    return dict(input_component=int(bool(z & parts(product))),precursor_component=int(bool(z & parts(ref))),
                other_component=int(bool(z - parts(product) - parts(ref))),
                whole_input=int(g==product),whole_precursor_set=int(g==ref))
def candidate_span(model,uid,t,k,s,e,key,index,product,ref,source):
    assert t.group(1)[s:e]==key
    g=graph(key)
    assert g
    return dict(model=model,uid=uid,occurrence=k,source=source,candidate_index=index,
                trace_start=s,trace_end=e,response_start=t.start(1)+s,response_end=t.start(1)+e,
                smiles=key,canonical_isomeric_smiles=g,**flags(g,product,ref))

paired=None
if args.paired:
    with args.paired.open(encoding='utf-8-sig',newline='') as f:
        old=[r for r in csv.DictReader(f) if r['task']==task and r['plot_stratum']]
    paired={(r['model'],r['uid']):r for r in old}
    assert len(old)==len(paired)==4610
spans=[];supp=[];literals=[];records=[];hashes={}
sourcefile=repo/'eval/cot_drift.py'
hashes['eval/cot_drift.py']=sha(sourcefile.read_bytes())
with (repo / "revision/cohort.csv").open() as f:
    take = {r["id"] for r in csv.DictReader(f) if int(r["keep"])}
assert len(take) == 4956
for model in models:
    response_file=repo/'data/responses'/model/task/'output.json.gz'
    archive_file=repo/'data/raw'/('drift_'+model+'.json')
    for p in [response_file,archive_file]:hashes[str(p.relative_to(repo))]=sha(p.read_bytes())
    with gzip.open(response_file,'rt') as f:raw=json.load(f)
    answers={task+'|'+str(q['id']):q for q in raw}
    rows=[r for r in json.loads(archive_file.read_text())['per_example'] if r['task']==task]
    assert len({r['uid'] for r in rows})==len(rows)==len(answers)==len(raw)==5007
    for r in rows:
        if r["uid"].split("|")[1] not in take: continue
        if not (r['base_correct']==1 and r['n_draft']>0 and r.get('corrupt_draft_dperf') is not None
                and r.get('all_wrong_cot_dperf') is not None):continue
        uid=r['uid']
        q=answers[uid]
        reply=q['answer']
        ans=re.search(r'<answer>(.*?)</answer>',reply,re.S).group(1).strip()
        ref=graph(q['gt']); product=graph(q['question'])
        assert ref and product
        if graph('.'.join(s.strip() for s in ans.split('.')))!=ref:continue
        match=re.search(r'<think>(.*?)</think>',reply,re.S)
        text=match.group(1)
        assert text==drift.extract_cot(reply,drift.markup_for(model))
        cand=drift.find_draft_smiles(text)
        assert len(cand)==len(set(cand))==r['n_draft']
        orig=[];recovered=[];boundaries=set()
        for hit in drift._SMILES_RE.finditer(text):
            s=hit.group()
            if s in cand:
                u=candidate_span(model,uid,match,len(orig)+1,*hit.span(),s,cand.index(s)+1,product,ref,'original')
                orig.append(u)
                boundaries.add(hit.span())
            else:
                a,offset,method=extra(s)
                if a:
                    i=hit.start()+offset
                    recovered.append(candidate_span(model,uid,match,len(recovered)+1,i,i+len(a),
                                                    a,'',product,ref,method))
        assert list(dict.fromkeys(u['smiles'] for u in orig))==cand
        # Literal replacement can also reach embedded occurrences in the original text.
        # The archived data carry no replacement outcomes at individual offsets.
        other=[]
        for idx,key in enumerate(cand,1):
            for hit in re.finditer(re.escape(key),text):
                if hit.span() in boundaries:continue
                other.append(candidate_span(model,uid,match,len(other)+1,*hit.span(),key,idx,
                                            product,ref,'embedded_literal'))
        spans+=orig;supp+=recovered;literals+=other
        old={graph(c) for c in cand}
        reread=old|{s['canonical_isomeric_smiles'] for s in recovered}
        def components(graphs):return set().union(*(parts(g) for g in graphs))
        x=components(old);y=components(reread)
        z=dict(model=model,uid=uid,task=task,original_stratum=group(ref,old),plot_stratum=group(ref,reread),
               n_draft=len(cand),n_occurrences=len(orig),n_recovered=len(recovered),n_embedded_literal=len(other),
               input_echo=int(bool(parts(product)&x)),reread_input_echo=int(bool(parts(product)&y)),
               n_ref_components=len(parts(ref)),n_ref_found=len(parts(ref)&x),reread_n_ref_found=len(parts(ref)&y),
               additional_candidate_component=int(bool(x-parts(product)-parts(ref))),
               reread_additional_component=int(bool(y-parts(product)-parts(ref))),
               draft_flip=int(r['corrupt_draft_dperf']==-1),fg_flip=int(r['all_wrong_cot_dperf']==-1),
               trace_start=match.start(1),trace_end=match.end(1),trace_sha256=sha(text.encode('utf-8')))
        if paired is not None:
            a=paired[(model,uid)]
            for k,v in z.items():
                if k in a:assert str(v)==a[k],(model,uid,k,v,a[k])
        records.append(z)
    print(model,'verified',sum(r['model']==model for r in records),flush=True)
assert len(records)==len({(x['model'],x['uid']) for x in records})==4610
expected=[(420,56,15),(1067,170,41),(681,93,60),(687,274,11),(1486,770,7),(269,98,5)]
summary=[]
for model in models:
    for group_name in ['single_span','distributed','incomplete']:
        sub=[r for r in records if r['model']==model and r['plot_stratum']==group_name]
        counts={k:sum(r[k] for r in sub) for k in ['draft_flip','fg_flip','n_draft','n_occurrences','n_recovered','n_embedded_literal','input_echo','reread_input_echo','additional_candidate_component','reread_additional_component']}
        assert (len(sub),counts['draft_flip'],counts['fg_flip'])==expected[len(summary)]
        summary.append(dict(model=model,plot_stratum=group_name,responses=len(sub),**counts))
save('Fig5e_responses.csv',records)
save('Fig5e_candidates.csv',spans)
save('Fig5e_recovered.csv',supp)
save('Fig5e_embedded_literals.csv',literals)
save('Fig5e_summary.csv',summary)
(out/'Fig5e_sources.json').write_text(json.dumps(dict(rdkit=rdBase.rdkitVersion,sha256=hashes),indent=2)+'\n')
print('responses, candidates, occurrences, recovered, embedded',len(records),
      sum(r['n_draft'] for r in records),len(spans),len(supp),len(literals))
