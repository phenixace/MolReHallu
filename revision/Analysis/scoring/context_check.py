"""Optional, deterministic sensitivity analysis of positive functional-group mentions.

Run from the repository root with Python and the project evaluation dependencies:
    python revision/Analysis/scoring/context_check.py --out /path/to/report
By default the published detector, weights, inputs and answer text remain unchanged.
The contextual variant suppresses candidate terms at their exact offsets in the
reasoning span. It does not assign truth values to assertions of absence.
"""
import argparse
import csv
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

ROOT = Path.cwd()
C=Path(__file__).resolve().parents[2]/'cohort.csv'
if not C.exists(): C=ROOT/'revision'/'cohort.csv'
with C.open(newline='') as f:
    keep={row['id'] for row in csv.DictReader(f) if row['keep']=='1'}
assert len(keep)==4956

sys.path.insert(0, str(ROOT))
from rdkit import RDLogger
import diagnose_hallucination as DH
import diagnose_multitask as dm
from eval import metrics as met

# The local negation cues used for the earlier name-masking control.
OPTION=r'(?:an?|the|explicit|any|other|specific|additional|free|obvious|unmodified|such|further|visible|clear|direct|identifiable|distinct|apparent)'
PRE=r'\b(?:no|without|lack(?:s|ing)?|absence of|free of|not (?:(?:explicitly|directly|appear to|seem to|actually) )?(?:contain|have|include|show|feature|indicate|mention))\s+(?:'+OPTION+r'\s+){0,3}'
POST=r'(?:\s+(?:functional )?(?:groups?|moiet(?:y|ies)|bonds?|units?))?\s+(?:is|are|was|were)\s+(?:(?:not|no longer)\s+(?:(?:directly|explicitly|clearly|immediately)\s+)?(?:present|found|visible|observed|identified|identifiable|detected|shown|included|mentioned|seen)|absent|missing)\b'
KW=sorted({s for k,(_,v) in DH.FUNCTIONAL_GROUP_DB.items() if k not in DH.GENERIC_FG_NAMES for s in v},key=lambda s:(-len(s),s))
TERM=r'(?<![a-z])(?:'+('|'.join(map(re.escape,KW)))+r')(?:e?s)?(?![a-z])'
BEFORE=re.compile(PRE+r'('+TERM+r')',re.I)
AFTER=re.compile(r'('+TERM+r')'+POST,re.I)
CUES=re.compile(r'\b(no|not|absence|without|lacks?|lacking|free of|absent|missing|no longer)\b',re.I)
def cue_spans(tr):
    if not CUES.search(tr):return []
    return sorted({m.span(1) for pat in [BEFORE,AFTER] for m in pat.finditer(tr)})

# Preserve a possible affirmative reference when the same group is elided,
# e.g. "The intermediate has no ester, but the product does."
ELLIPSIS = re.compile(
    r'^[^.?!;\n]{0,40}?\b(?:but|whereas|while|although|yet)\s+(?:the\s+)?'
    r'(?:it|they|(?:final\s+)?products?|reactants?|precursors?|intermediates?|'
    r'molecules?|compounds?)\s+(?:does|do|has|have|contains?|includes?)'
    r'(?:\s+(?:one|it|them|this group))?\s*(?:[.!?,;\n]|$)', re.I)

# Strict rules require a direct absence construction. A statement that
# the prompt "does not mention X" is not a statement of structural absence.
DIRECT_PRE = re.compile(
    r'\b(?:no|lacks?|lacking|absence of|(?:does|do|did) not '
    r'(?:contain|have|include|feature))\s+(?:(?:an?|the|any)\s+)?$', re.I)
GROUP = r'(?:\s+(?:functional )?(?:groups?|moiet(?:y|ies)|bonds?|units?))?'
DIRECT_POST = re.compile('^'+GROUP+r'\s+(?:is|are|was|were)\s+(?:absent|not present)\b', re.I)
LIMIT = re.compile('^'+GROUP+r'\s+(?:at|on|as|attached|mentioned|stated|described|'
                   r'specified|listed|bound|located|connected|linked|positioned|directly)\b',re.I)
def negation_spans(text):
    spans=[]
    for a,b in cue_spans(text):
        left, right=text[max(0,a-100):a],text[b:b+112]
        if ELLIPSIS.search(right):
            continue
        post=DIRECT_POST.match(right)
        if not (post or DIRECT_PRE.search(left)):
            continue
        tail=right[post.end():] if post else right
        if LIMIT.search(tail) or re.match(r"^(?:[-']|\s+(?:in|from)\s+(?:the\s+)?(?:description|text|prompt|name|instruction|list|caption))",tail,re.I):
            continue
        spans.append((a,b))
    return spans

# A narrow screen for an explicit local revision. The second term must be
# rejected, the alternative retained, and a shift in molecular role excluded.
_CONTRAST = re.compile(r'\b(?:rather than|not an?|does not contain|is absent|is not present|is not actually present)\b', re.I)
_CUE = re.compile(r'\b(?:but|however|actually|on closer inspection|upon closer inspection|correction|mistaken|incorrect|misinterpreted|retract|instead|initially|in fact)\b', re.I)
_ROLE = re.compile(r'\b(?:reactants?|precursors?|intermediates?|starting materials?|reagents?|substrates?|formed|removed?|converted?|converting|add(?:ed|ing)?|replac(?:e|ing|ed)|delet(?:e|ed|ing)|attack|reducti(?:on|ve)|oxidation|substitut(?:ion|e)|hints?|provided|functional group(?:s)? list)\b', re.I)
_ALREADY_NEG = re.compile(r'\b(?:no|without|not|rather than|absence of)\s+(?:(?:an?|the|distinct|separate|free|any)\s+){0,3}$', re.I)
_SENT = re.compile(r'(?<=[.!?])\s+|\n+')
_REJECT = re.compile(r'\b(?:rather than|,?\s*not|does not contain)\s+(?:(?:an?|the|separate|distinct|free)\s+){0,3}$', re.I)
_NP = r'(?:(?:\s+functional)?\s+(?:groups?|moiety|linkage|bond|pattern))?'
_NEGPOST = re.compile('^'+_NP+r'\s+(?:is|are)\s+(?:absent|not (?:actually )?present)\b', re.I)
_NPNEG = re.compile('^'+_NP+r'\s+(?:is|are)\s+not\b',re.I)

@lru_cache(None)
def _matcher(aliases):
    if aliases is None:
        from diagnose_hallucination import FUNCTIONAL_GROUP_DB, GENERIC_FG_NAMES
        aliases = {a for name,(_,words) in FUNCTIONAL_GROUP_DB.items()
                   if name not in GENERIC_FG_NAMES for a in words}
    terms = sorted(set(aliases), key=lambda t:(-len(t),t))
    return re.compile(r'(?<![a-z])(?:'+'|'.join(map(re.escape,terms))+r')(?:e?s)?(?![a-z])',re.I)

def retraction_pairs(trace, aliases=None):
    """Return ((earlier start,end), (repeated start,end)) corrections.

    Require literal repetition within one sentence or the next, a local
    correction cue, rejection of the repeated term, and a different group
    near the rejection. Skip known role changes and transformations.
    """
    if not _CONTRAST.search(trace) or not _CUE.search(trace):
        return []
    matcher = _matcher(None if aliases is None else tuple(aliases))
    hits=list(matcher.finditer(trace))
    previous={}; pairs=[]
    for j,b in enumerate(hits):
        name=b[0].lower()
        prior=previous.get(name)
        previous[name]=j
        if prior is None: continue
        a=hits[prior]
        if b.start()-a.end()>250:continue
        bridge=trace[a.end():b.start()]
        if len(_SENT.findall(bridge))>1 or '\n\n' in bridge:continue
        if not _CUE.search(bridge):continue
        if _ROLE.search(trace[max(0,a.start()-85):b.end()]):continue
        if _ALREADY_NEG.search(trace[max(0,a.start()-48):a.start()]) or _NPNEG.search(bridge):continue
        r=_REJECT.search(bridge)
        post=_NEGPOST.search(trace[b.end():])
        if not (r or post):continue
        # There must be a local alternative category, e.g. "an ester
        # rather than a separate ether", or "not an ether but an ester".
        preceding=hits[prior+1:j]
        following=hits[j+1:j+2]
        alt_before=any(b.start()-c.end()<=72 and c[0].lower()!=name and not _SENT.search(trace[c.end():b.start()]) for c in preceding)
        alt_after=any(c.start()-b.end()<=60 and c[0].lower()!=name and re.search(r'\b(?:but|rather|actually|instead|it is)\b',trace[b.end():c.start()],re.I) for c in following)
        if not (alt_before or alt_after):continue
        pairs.append((a.span(), b.span()))
    return pairs

def retraction_spans(trace,aliases=None):
    return sorted({span for pair in retraction_pairs(trace,aliases) for span in pair})


def apply_mask(trace, spans):
    buf = list(trace)
    for a,b in spans:
        assert 0 <= a < b <= len(trace)
        # Keep string length and whitespace positions for the existing
        # derivation-window rule. Do not change other mentions of that name.
        buf[a:b] = ['#' if not c.isspace() else c for c in trace[a:b]]
    return ''.join(buf)

def reasoning(row):
    return re.search(r'<think>(.*?)</think>', row['answer'], flags=re.S)

def rescore(task, row, spans):
    """Reapply the unchanged graph verifier to the filtered reasoning only."""
    if not spans:
        return dm.diagnose_one(task, row, verbose=True)
    m = reasoning(row)
    assert m
    original = row['answer']
    start, end = m.span(1)
    edited = original[:start]+apply_mask(m[1], spans)+original[end:]
    assert edited[end:]==original[end:]
    assert DH.extract_answer_region(edited)==DH.extract_answer_region(original)
    return dm.diagnose_one(task,dict(row,answer=edited),verbose=True)

def contextual_er(task,row):
    """Opt-in presence score, with offsets for inspecting the rule decisions."""
    m=reasoning(row)
    t=m[1] if m else ''
    neg=negation_spans(t)
    rev=retraction_spans(t)
    d=rescore(task,row,neg+rev)
    return {'er':score(d),'negated':neg,'reconsidered':rev,'specific':specific(d)}

def score(d):
    return float(d['hallucination_scores']['ER_factual_fabrication'])

def specific(d):
    return len(set(d.get('details',{}).get('ER',{}).get('claimed_fgs',[]) or []) - DH.GENERIC_FG_NAMES)

def check_examples():
    examples=[
      ('The product does not contain an ester group.', ['ester'], []),
      ('There is no ester, but an amide is present.', ['ester'], []),
      ('The intermediate has no ester, whereas the product does.', [], []),
      ('The molecule contains an ester.', [], []),
      ('An ester is present and an ether is absent.', ['ether'], []),
      ('There is no hydroxyl at position 4.', [], []),
      ('The molecule has no hydroxyl group at position 4.', [], []),
      ('An ester is not mentioned in the prompt.', [], []),
      ('An ether is not directly mentioned but is part of the structure.', [], []),
      ('The model may have meant an ether.', [], []),
      ('It appears to be an ether. However, this is an ester rather than a separate ether.', [], ['ether','ether']),
      ('It is an ether. Correction: it is not an ether but an ester.', [], ['ether','ether']),
      ('The intermediate contains an ether, but the product contains an ester rather than an ether.', [], []),
      ('An ether was removed but an ester rather than an ether remains.', [], []),
      ('The input has no ester. An ester appears in the product.', ['ester'], []),
    ]
    for t,neg,rev in examples:
        for f,want in [(negation_spans,neg),(retraction_spans,rev)]:
            actual=[t[a:b] for a,b in f(t)]
            assert actual==want,(t,actual,want)
    t='It is an ether. Correction: it is not an ether but an ester. An ether exists elsewhere.'
    out=apply_mask(t,retraction_spans(t))
    assert out.count('ether')==1 and 'ester' in out and len(out)==len(t)

def analyze(out):
    RDLogger.DisableLog('rdApp.*')
    check_examples()
    models=['Chem-R','Chem-R-Faithful']
    tasks=['cap2mol','mol2cap','retrosynthesis']+met.S2
    arms=['original','negation','reconsidered','joint','broad','broad_joint']
    stats={m:Counter() for m in models}
    cases=[]
    results={}
    for task in tasks:
        ids=None
        for model in models:
            outputs,details=met.outputs(model,task),met.details(model,task)
            assert outputs and outputs.keys()==details.keys()
            if ids is not None:assert outputs.keys()==ids
            ids=outputs.keys()
            if task=="retrosynthesis": assert keep <= set(outputs)
            for sid,row in outputs.items():
                if task=="retrosynthesis" and sid not in keep:continue
                st=stats[model]
                st['N']+=1
                m=reasoning(row)
                t=m[1] if m else ''
                a=negation_spans(t)
                b=retraction_spans(t)
                screened=cue_spans(t)
                st['missing_trace']+=int(not t.strip())
                st['screened']+=bool(screened)
                st['strict_skipped']+=len(screened)-len(a)
                original=details[sid]
                ref=score(original)
                if screened or b:
                    check=rescore(task,row,[])
                    assert (score(check),specific(check))==(ref,specific(original)), (task,model,sid)
                cache={():original}
                rec={'model':model,'task':task,'source_id':sid,'broad_mentions':len(screened),'negated_mentions':len(a),
                     'reconsidered_pairs':len(b)//2,'original_specific':specific(original)}
                for label,spans in zip(arms,[[],a,b,a+b,screened,screened+b]):
                    k=tuple(sorted(set(spans)))
                    if k not in cache:cache[k]=rescore(task,row,spans)
                    d=cache[k]
                    er=score(d)
                    rec[label]=er
                    z=er==0
                    has=specific(d)>0
                    st[label+'_hits']+=bool(spans)
                    st[label+'_zero']+=z
                    st[label+'_has_group']+=has
                    st[label+'_zero_nonempty']+=z and has
                    st[label+'_ER_changed']+=er!=ref
                    st[label+'_gained']+=z and ref>0
                    st[label+'_lost']+=not z and ref==0
                    st[label+'_sum']+=er
                    if label=='joint':rec['joint_specific']=specific(d)
                if screened or b:cases.append(rec)
                results[model,task,sid]=(ref,rec['joint'])
    assert all(st['N']==16056 for st in stats.values())
    assert results['Chem-R','retrosynthesis','uspto_test_1161']==(10.,0.)
    assert results['Chem-R','mol2cap','5460801']==(10.,0.)
    stats={m:dict(s)for m,s in stats.items()}
    for m,st in stats.items():
        for label in arms:st[label+'_mean_ER']=round(st.pop(label+'_sum')/st['N'],6)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'context_candidates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    assert sum(st['joint_ER_changed'] for st in stats.values())==15
    assert sum(st['joint_gained'] for st in stats.values())==3
    assert sum(st['negation_hits'] for st in stats.values())==282
    (out/'context_results.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    analyze(cli.parse_args().out)
