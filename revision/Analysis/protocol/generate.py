"""Fresh repeated draws for the released coupled checkpoint. Run one process per GPU."""
import os,sys,hashlib,time,json,gzip
from pathlib import Path
from importlib.metadata import version
from collections import Counter
def digest(b):return hashlib.sha256(b).hexdigest()
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
    t.replace(p)
BATCH=256
def main():
    rank=int(sys.argv[1]);assert rank in [0,1]
    ckpt=Path(os.environ['CKPT']);base=Path(os.environ['PROJECT'])
    assert ckpt.as_posix().endswith('easyr1_merged_v8_coupled/global_step_936/actor/huggingface')
    sys.path.insert(0,str(base))
    from prompts import build_messages
    import torch
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    assert torch.cuda.device_count()==1
    device=torch.cuda.get_device_name(0)
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['ASSIGNED_UUID'].lower().removeprefix('gpu-')
    data=sorted((base/'data/responses/Chem-R-Faithful').glob('*/output.json.gz'))
    inp=digest(b''.join(x.read_bytes() for x in data))
    assert inp=='9320d7f75e7636d09cbf5118ef2b8df8436c79cc3aab22af9e2ac4d5f8d4950b'
    assert digest((base/'prompts.py').read_bytes())=='993bd856e856e87b6950524e6b40326a8da3890eaf1d8dde1835edd251e21edb'
    tok=AutoTokenizer.from_pretrained(ckpt,local_files_only=True)
    template=json.loads((ckpt/'tokenizer_config.json').read_text())['chat_template']
    assert isinstance(template,str) and template
    if not tok.chat_template:tok.chat_template=template
    assert tok.chat_template==template
    req=[]
    for x in data:
        task=x.parent.name
        for ex in json.load(gzip.open(x,'rt')):
            req.append((task,str(ex['id']),ex['question']))
    assert len(req)==len({(a,b) for a,b,c in req})==16107
    req=req[rank::2]
    samples=Path('draws')/str(rank)
    samples.mkdir(parents=True,exist_ok=True)
    seed=rank
    record=dict(model='Chem-R-Faithful',checkpoint='easyr1_merged_v8_coupled/global_step_936',rank=rank,
        prompts=len(req),archive_sha256=inp,chat_template_sha256=digest(template.encode()),config_sha256=digest((ckpt/'config.json').read_bytes()),
        weights_index_sha256=digest((ckpt/'model.safetensors.index.json').read_bytes()),dtype='bfloat16',n=10,temperature=0.8,top_p=0.95,
        max_tokens=4096,max_model_len=4096,tensor_parallel=1,gpu=device,seed=seed,vllm=version('vllm'),transformers=version('transformers'),batch=BATCH)
    meta=samples/'protocol.json'
    if meta.exists():assert json.loads(meta.read_text())==record
    else:atomic(meta,record)
    print('starting',record,flush=True)
    llm=None;start=time.monotonic();n_tokens=0;n_finished=0
    for i in range(0,len(req),BATCH):
        chunk=req[i:i+BATCH]
        dest=samples/f'{i:05}.jsonl.gz'
        if dest.exists():
            entries=[json.loads(line) for line in gzip.open(dest,'rt')]
            assert [(v['task'],v['id']) for v in entries]==[r[:2] for r in chunk] and all(len(v['completions'])==10 for v in entries)
            print('verified',dest,flush=True);continue
        if llm is None:
            llm=LLM(model=str(ckpt),tokenizer=str(ckpt),dtype='bfloat16',tensor_parallel_size=1,seed=seed,
                gpu_memory_utilization=.90,max_model_len=4096,max_num_seqs=512,max_num_batched_tokens=8192,
                generation_config='vllm',enforce_eager=os.environ.get('MRH_EAGER','0')=='1')
        params=SamplingParams(n=10,temperature=.8,top_p=.95,max_tokens=4096)
        prompts=[tok.apply_chat_template(build_messages(a,c),tokenize=False,add_generation_prompt=True) for a,b,c in chunk]
        assert all('You are an expert chemist.' in p for p in prompts)
        print('batch',i,'size',len(prompts),time.strftime('%F %T'),flush=True)
        out=llm.generate(prompts,params,use_tqdm=False)
        assert len(out)==len(chunk)
        part=dest.with_suffix('.tmp')
        finishes=Counter()
        with gzip.open(part,'wt',compresslevel=2) as fh:
            for (a,b,c),p,resp in zip(chunk,prompts,out):
                assert resp.finished and resp.prompt==p
                items=sorted(resp.outputs,key=lambda x:x.index)
                assert [o.index for o in items]==list(range(10))
                lens=[len(x.token_ids) for x in items]
                stops=[o.finish_reason for o in items]
                assert min(lens)>0 and all(s in ('stop','length') for s in stops)
                n_tokens+=sum(lens);finishes.update(stops)
                v=dict(task=a,id=b,question_sha256=digest(c.encode()),prompt_sha256=digest(p.encode()),
                    completions=[o.text for o in items],tokens=lens,finish=stops)
                fh.write(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
        part.replace(dest); n_finished+=len(chunk)
        elapsed=time.monotonic()-start
        item=dict(rank=rank,completed=i+len(out),total=len(req),seconds=round(elapsed,1),generated_tokens=n_tokens,
            tok_s=round(n_tokens/elapsed),eta_minutes=round(elapsed*(len(req)-i-len(out))/n_finished/60,2),
            last_finish=finishes,at=time.strftime('%F %T'))
        atomic(samples/'progress.json',item)
        print('progress',json.dumps(item),flush=True)
    atomic(samples/'finished.json',dict(n=len(req),attempts=10*len(req)))
    print('finished',rank,len(req),flush=True)
if __name__=='__main__':main()
