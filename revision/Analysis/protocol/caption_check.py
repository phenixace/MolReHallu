"""Separate supported and unsupported categories in traces and captions."""
import json,gzip,sys,csv
from pathlib import Path
import pandas as pd
from nltk.tokenize import wordpunct_tokenize
from nltk.translate.bleu_score import sentence_bleu,SmoothingFunction
out=Path(__file__).resolve().parent
import os
root=Path(os.environ.get('MOLREHALLU_ROOT',Path.cwd())).resolve()
if not (root/'diagnose_hallucination.py').is_file():
    raise SystemExit('Run from the MolReHallu release root or set MOLREHALLU_ROOT.')
sys.path.insert(0,str(root))
import diagnose_hallucination as dh
import diagnose_multitask as dm
rows=[]
summ=[]
sm=SmoothingFunction().method1
def groups(s):
    return dh.extract_chemical_entities(s).get('functional_groups',set())
for model in ['Chem-R','Chem-R-Faithful']:
    d=next((root/'data/results'/model/'mol2cap').glob('*.jsonl.gz'))
    ans={str(x['id']):x for x in json.load(gzip.open(root/'data/responses'/model/'mol2cap/output.json.gz','rt'))}
    local=[]
    for txt in gzip.open(d,'rt'):
        r=json.loads(txt)
        a=ans[str(r['id'])]
        evidence=set(r['details']['ER']['input_fgs'])
        trace=dh.extract_think(a['answer']) or ''
        caption=dm._extract_answer(a['answer'])
        assert trace and caption[:500]==r['pred_caption']
        t=groups(trace)
        c=groups(caption)
        j=groups(trace+' '+caption)
        assert j==set(r['details']['ER']['claimed_fgs'])
        score=lambda x: round(len(x-evidence)/max(1,len(x))*60,2)
        assert score(j)==r['hallucination_scores']['ER_factual_fabrication']
        bleu=sentence_bleu([wordpunct_tokenize(a['gt'].strip())],wordpunct_tokenize(r['pred_caption']),smoothing_function=sm)
        local.append(dict(model=model,task='mol2cap',id=r['id'],joint=score(j),trace=score(t),caption=score(c),
                      distinct_trace_categories=len(t),distinct_caption_categories=len(c),
                      unsupported_trace=len(t-evidence),unsupported_caption=len(c-evidence),
                      shared_unsupported=len((t&c)-evidence),join_effect=int(j!=t|c),
                      caption_over_500=int(len(caption)>500),sentence_BLEU4=bleu,
                      caption_Jaccard=r['caption_jaccard'],caption_Jaccard_ge_085=int(r['exact_match'])))
    assert len(local)==3300
    rows+=local
    df=pd.DataFrame(local)
    t,c,j=df.trace.gt(0),df.caption.gt(0),df.joint.gt(0)
    summary=dict(model=model,n=len(df),joint_flagged=j.sum(),trace_flagged=t.sum(),caption_flagged=c.sum(),
                 trace_alone=(t&~c).sum(),caption_alone=(~t&c).sum(),both=(t&c).sum(),neither=(~t&~c).sum(),
                 join_effect=df.join_effect.sum(),cross_boundary_flag_change=(j!=(t|c)).sum(),
                 shared_category=df.shared_unsupported.gt(0).sum(),caption_over_500=df.caption_over_500.sum(),
                 mean_ER_joint=df.joint.mean(),mean_ER_trace=df.trace.mean(),mean_ER_caption=df.caption.mean(),
                 r_BLEU_joint=df.joint.corr(df.sentence_BLEU4),r_BLEU_trace=df.trace.corr(df.sentence_BLEU4),
                 r_binary_joint=df.joint.corr(df.caption_Jaccard_ge_085),r_binary_trace=df.trace.corr(df.caption_Jaccard_ge_085))
    summ.append(summary)
pd.DataFrame(rows).to_csv(out/'Caption_by_prompt.csv',index=False)
pd.DataFrame(summ).to_csv(out/'Caption_summary.csv',index=False)
print(pd.DataFrame(summ).T.to_string())
