"""Teacher-forced attribution on archived responses. No sampling or updates.
Run from the repo with an explicit local checkpoint and the template configuration
of the original generator. Results go to a NEW output tree, never to data/raw.
"""
from pathlib import Path
from collections import Counter
import os, argparse, gzip, json, hashlib, math, random, re, sys, time
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers
from attribution_spans import response_bounds, char_to_tok, canonical, smiles_tok_in, fg_tok_in

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prompts
import diagnose_hallucination as dh
import io_utils as io

SYN = tuple(dict.fromkeys(s for _, strings, *_ in dh.FUNCTIONAL_GROUP_DB.values() for s in strings if s))
SPEC = [(key,s) for key,v in dh.FUNCTIONAL_GROUP_DB.items() if key not in dh.GENERIC_FG_NAMES
        for s in sorted(v[1],key=len,reverse=True) if s]
CLASSES = ['SMILES_frag','FG_word','position_digit','other_word','punct','space']
TASKS = ['cap2mol','mol2cap','retrosynthesis','s2_MolCustom_AtomNum','s2_MolCustom_BondNum',
         's2_MolCustom_FunctionalGroup','s2_MolEdit_AddComponent','s2_MolEdit_DelComponent',
         's2_MolEdit_SubComponent','s2_MolOpt_LogP','s2_MolOpt_MR','s2_MolOpt_QED']
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def read_rows(data, name):
    rows=[]
    for task in TASKS:
        path=io.find(str(data/'responses'/name/task/'output.json'))[0]
        xs=io.load_json(path)
        if isinstance(xs,dict):
            xs=xs['results']
        rows.extend((task,str(x['id']),x['question'],x['answer']) for x in xs)
    assert len(rows)==16107 and len(set((x[0],x[1]) for x in rows))==len(rows)
    random.Random(0).shuffle(rows)
    return rows

def encoding(tok, row):
    task,uid,desc,response=row
    if not response or not desc:
        return 'empty'
    prompt=tok.apply_chat_template(prompts.build_messages(task,desc), add_generation_prompt=True, tokenize=False)
    text=prompt+response
    bounds=response_bounds(text,len(prompt))
    if not bounds:
        return 'format'
    lo,hi,a,b=bounds
    d=prompt.rfind(desc)
    if d<0:
        return 'missing_input'
    # Some Transformers versions replace ether-0's byte-level pretokenizer
    # with Metaspace. Keep the checkpoint's exact JSON pipeline and test
    # a full decode before accepting a single token position.
    if hasattr(tok, 'archived_encoder'):
        enc=tok.archived_encoder.encode(text,add_special_tokens=False)
        ids,offs=enc.ids,enc.offsets
        if tok.archived_encoder.decode(ids,skip_special_tokens=False)!=text:
            raise ValueError(f'Cannot round-trip {task} {uid}')
    else:
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        ids,offs=enc.input_ids,enc.offset_mapping
    if len(ids)>3500:
        return 'long'
    trace=char_to_tok(offs,lo,hi,text)
    ans=char_to_tok(offs,a,b,text)
    inp=char_to_tok(offs,d,d+len(desc),text)
    if not trace or not ans or not inp or max(trace)>=min(ans) or max(inp)>=min(trace):
        return 'empty_span'
    if min(offs[i][0] for i in ans)>a+len(text[a:b])-len(text[a:b].lstrip()) or max(offs[i][1] for i in ans)<a+len(text[a:b].rstrip()):
        return 'uncovered_answer'
    meta=dict(task=task,id=uid,n=len(ids),prompt_hash=sha(prompt),response_hash=sha(response),
              n_ans=len(ans),cross_start=offs[ans[0]][0]<a and bool(text[a:offs[ans[0]][1]].strip()),
              cross_end=offs[ans[-1]][1]>b and bool(text[offs[ans[-1]][0]:b].strip()))
    return dict(text=text,ids=ids,offs=offs,trace=trace,ans=ans,inp=inp,
                bounds=(lo,hi,a,b,d,d+len(desc)),meta=meta)

def classify(ex):
    text,offs=ex['text'],ex['offs']
    lo,hi,a,b,d,end=ex['bounds']
    trace=ex['trace']
    sm,found=smiles_tok_in(offs,text,lo,hi)
    fg=fg_tok_in(offs,text,lo,hi,SYN)-sm
    def cat(i):
        if i in sm: return 0
        if i in fg: return 1
        v=text[slice(*offs[i])].strip()
        if not v: return 5
        if re.search(r'\d',v): return 2
        if re.search(r'[a-zA-Z]{3}',v): return 3
        return 4
    categories=np.array([cat(i) for i in trace],dtype=np.uint8)
    ans=text[a:b].strip()
    mol=canonical(ans.split()[0])
    copy=bool(mol and any(canonical(s)==mol for s in found))
    matched=None
    if ex['meta']['task']=='cap2mol':
        low=text.lower()
        for key,s in SPEC:
            name=s.lower()
            q=low.find(name,d,end)
            if q<0:continue
            t=low.find(name,lo,hi)
            if t<0:continue
            left=char_to_tok(offs,q,q+len(name),text)
            right=char_to_tok(offs,t,t+len(name),text)
            if left and right:
                matched=(s,left,right)
                break
    return categories,copy,matched

class MiddleLayer:
    """Reconstruct only requested rows of the middle-layer causal softmax.
    The batched model forward and backward use unmodified causal SDPA.
    No position can see right padding. Validate against the SDPA output.
    """
    def __init__(self, model, batch, verify):
        self.batch=batch
        self.mid=len(model.model.layers)//2
        self.layer=0
        self.verify=verify
        self.original=F.scaled_dot_product_attention
        self.width=max(len(e['ans']) for e in batch)
        ids=[e['ans']+[0]*(self.width-len(e['ans'])) for e in batch]
        self.rows=torch.tensor(ids,device='cuda')

    def __call__(self,q,k,v,*args,**kwargs):
        out=self.original(q,k,v,*args,**kwargs)
        self.layer+=1
        if self.layer!=self.mid+1:
            return out
        assert kwargs.get('is_causal') and kwargs.get('attn_mask') is None
        with torch.no_grad():
            b,h,n,c=q.shape
            scale=kwargs.get('scale') or c**(-0.5)
            index=self.rows[:,None,:,None].expand(-1,h,-1,c)
            queries=q.gather(2,index)
            keys=k.repeat_interleave(h//k.shape[1],dim=1)
            weights=(queries@keys.transpose(2,3)).float()*scale
            cols=torch.arange(n,device='cuda')
            weights.masked_fill_(cols[None,None,None,:]>self.rows[:,None,:,None],-torch.inf)
            att=weights.softmax(-1)
            if self.verify:
                reference=out.gather(2,index)
                calc=att.to(v.dtype)@v.repeat_interleave(h//v.shape[1],dim=1)
                rel=((calc.float()-reference.float()).norm()/reference.float().norm()).item()
                print('attention relative output error',rel,flush=True)
                assert rel<0.04
            self.means=(att.mean(1)*(self.rows>0)[:,:,None]).sum(1)/(self.rows>0).sum(1)[:,None]
        return out

def score(model, batch, grad, verify=False):
    width=max(len(e['ids']) for e in batch)
    tokens=torch.tensor([e['ids']+[0]*(width-len(e['ids'])) for e in batch],device='cuda')
    tap=MiddleLayer(model,batch,verify)
    with torch.set_grad_enabled(grad):
        x=model.get_input_embeddings()(tokens).detach().requires_grad_(grad)
        F.scaled_dot_product_attention=tap
        try:
            states=model.model(inputs_embeds=x,use_cache=False).last_hidden_state
        finally:
            F.scaled_dot_product_attention=tap.original
        assert tap.layer==len(model.model.layers)
        sal=None
        if grad:
            rows,cols=(tap.rows>0).nonzero(as_tuple=True)
            pos=tap.rows[rows,cols]
            z=states[rows,pos-1]
            target=tokens[rows,pos]
            loss=F.cross_entropy(model.lm_head(z).float(),target,reduction='sum')
            dx,=torch.autograd.grad(loss,x)
            sal=(dx.float()*x.detach().float()).sum(-1).abs().cpu().numpy()
            assert np.isfinite(sal).all()
    att=tap.means.cpu().numpy()
    assert np.isfinite(att).all() and np.allclose(att.sum(1),1.,atol=2e-5)
    return sal,att

def persist(batch, result, table, tokens, examples):
    sal,att=result
    for k,ex in enumerate(batch):
        cats,copy,matched=classify(ex)
        m=ex['meta']
        trace=ex['trace']
        m['n_trace']=len(trace)
        m['counts']=np.bincount(cats,minlength=6).tolist()
        m['draft_copy']=copy
        m['attention']=[float(att[k,trace][cats==i].mean()) if m['counts'][i] else None for i in [0,1]]
        if matched:
            s,pi,ti=matched
            m['match']=[s,float(att[k,pi].mean()),float(att[k,ti].mean())]
        if sal is not None:
            weights=sal[k,trace].astype('float64')
            assert weights.sum()>0
            m['mass']=np.bincount(cats,weights=weights/weights.sum(),minlength=6).tolist()
        seq=dict(task=m['task'],id=m['id'],ids=ex['ids'],bounds=ex['bounds'],trace=trace,ans=ex['ans'],
                 offsets=ex['offs'],categories=cats.tolist(),attention=att[k,:m['n']].tolist(),
                 saliency=sal[k,:m['n']].tolist() if sal is not None else None)
        if ex['example']:
            assert sal is not None
            seq['text']=ex['text']
            examples.write(json.dumps(seq,ensure_ascii=False)+'\n')
            examples.flush()
        tokens.write(json.dumps(seq,separators=(',',':'),ensure_ascii=False)+'\n')
        table.write(json.dumps(m,separators=(',',':'))+'\n')
    table.flush()

def main():
    parser=argparse.ArgumentParser()
    for s in ('model','checkpoint','template','examples','output','data'):
        parser.add_argument('--'+s,required=True)
    parser.add_argument('--max-tokens',type=int,default=6400)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.manual_seed(0)
    if 'ASSIGNED_UUID' in os.environ:
        assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")==os.environ["ASSIGNED_UUID"].lower().removeprefix("gpu-")
    name=args.model
    path=Path(args.output)/name
    path.mkdir(exist_ok=False,parents=True)
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    if name=='ether-0':
        from tokenizers import Tokenizer
        tok.archived_encoder=Tokenizer.from_file(str(Path(args.checkpoint)/'tokenizer.json'))
    source=Path(args.template)
    if (source/'chat_template.jinja').is_file():
        template=(source/'chat_template.jinja').read_text()
    else:
        template=json.loads((source/'tokenizer_config.json').read_text())['chat_template']
    assert isinstance(template,str) and template
    tok.chat_template=template
    examples={(t,u) for model,t,u in json.loads(Path(args.examples).read_text()) if model==name}
    rows=read_rows(Path(args.data),name)
    settings=dict(model=name,checkpoint=Path(args.checkpoint).name,template=sha(template),
                  torch=torch.__version__,transformers=transformers.__version__,device=torch.cuda.get_device_name(),
                  examples=sorted(examples),classes=CLASSES,n_input=len(rows),max_tokens=args.max_tokens)
    settings['tokenizer_json_sha256']=hashlib.sha256((Path(args.checkpoint)/'tokenizer.json').read_bytes()).hexdigest()
    settings['native_json']=hasattr(tok,'archived_encoder')
    print(settings,flush=True)
    (path/'settings.json').write_text(json.dumps(settings,indent=2))
    start=time.time()
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint,local_files_only=True,
             dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False).to('cuda')
    skipped=Counter()
    n=ngrad=sampled=0
    first=True
    shown=set()
    def run(batch,grad):
        nonlocal n,first,ngrad
        try:
            result=score(model,batch,grad,first)
        except torch.cuda.OutOfMemoryError:
            if len(batch)==1:raise
        else:
            first=False
            persist(batch,result,table,tokens,example_out)
            n+=len(batch)
            if grad:ngrad+=len(batch)
            return
        torch.cuda.empty_cache()
        mid=len(batch)//2
        run(batch[:mid],grad)
        run(batch[mid:],grad)
    # Keep the original deterministic shuffle. Score displayed examples even
    # outside the ether-0 gradient subsample without adding them to its mean.
    with (path/'records.jsonl').open('x') as table, gzip.open(path/'tokens.jsonl.gz','xt',compresslevel=1) as tokens, (path/'examples.jsonl').open('x') as example_out:
        for begin in range(0,len(rows),512):
            todo=[]
            for row in rows[begin:begin+512]:
                ex=encoding(tok,row)
                if isinstance(ex,str):
                    skipped[ex]+=1
                    continue
                ex['example']=row[:2] in examples
                if ex['example']:shown.add(row[:2])
                ok=len(ex['ids'])<=3000 and (name!='ether-0' or sampled<1500)
                sampled+=int(ok)
                ex['meta']['gradient_sample']=ok
                ex['grad']=ok or ex['example']
                todo.append(ex)
            todo.sort(key=lambda e:(e['grad'],len(e['ids'])))
            batch=[]
            for ex in todo:
                if batch and (batch[0]['grad']!=ex['grad'] or (len(batch)+1)*len(ex['ids'])>args.max_tokens):
                    run(batch,batch[0]['grad'])
                    batch=[]
                    if args.smoke:break
                batch.append(ex)
            if batch:run(batch,batch[0]['grad'])
            print('rows',n,'gradients',ngrad,'skipped',dict(skipped),'seconds',round(time.time()-start,2),flush=True)
            if args.smoke:break
    if not args.smoke:
        assert shown==examples,(shown,examples)
        assert n+sum(skipped.values())==len(rows)
    stats=dict(n=n,gradient_sample=sampled,gradients=ngrad,skipped=skipped,examples=sorted(shown))
    (path/'complete.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    main()
