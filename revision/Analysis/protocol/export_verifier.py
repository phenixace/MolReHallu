"""Export the frozen MolReHallu category tables and exact screening conventions."""
import csv,hashlib,json,sys
from pathlib import Path
out=Path(__file__).resolve().parent
import os
root=Path(os.environ.get('MOLREHALLU_ROOT',Path.cwd())).resolve()
if not (root/'diagnose_hallucination.py').is_file():
    raise SystemExit('Run from the MolReHallu release root or set MOLREHALLU_ROOT.')
sys.path.insert(0,str(root))
import diagnose_hallucination as dh
import diagnose_multitask as dm
from rdkit import Chem,rdBase
def save(name,rows):
    with open(out/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(name):
    return hashlib.sha256((root/name).read_bytes()).hexdigest()
release='60b858a4818c1297bf613517515592c976df564e'
db=dh.FUNCTIONAL_GROUP_DB
gen=dh.GENERIC_FG_NAMES
assert len(db)==99 and len(gen)==6 and len(dh.MOLECULAR_CLASS_HINTS)==9
assert len(dh._compiled_fg_patterns())==len(db)
cats=[]
for id,(smarts,aliases) in db.items():
    cats.append(dict(category=id,status='generic' if id in gen else 'specific',
                     scope='all tasks',aliases_json=json.dumps(aliases),SMARTS=smarts))
save('Verifier_categories.csv',cats)
alias_rows=[dict(category=id,alias=a,regex=dh._kw_pattern(a).pattern) for id,(_,aliases) in db.items() for a in aliases]
assert len(alias_rows)==231
save('Verifier_aliases.csv',alias_rows)
def classes():
    for key,h in dh.MOLECULAR_CLASS_HINTS.items():
        yield dict(molecular_class=key,scope='cap2mol',aliases_json=json.dumps(h['keywords']),
                   min_rings=h.get('min_rings',''),requires_N=h.get('requires_N',False),
                   inactive_hints_json=json.dumps({k:v for k,v in h.items() if k not in {'keywords','min_rings','requires_N'}}))
save('Verifier_classes.csv',list(classes()))
examples=[
('phenol','hydroxyl','Oc1ccccc1',True,True,'Phenol contains a hydroxyl group.'),
('phenol','hydroxyl','CCO',True,True,'Ethanol also passes the broad query. The rule cannot establish phenol identity.'),
('phenol','hydroxyl','COC',True,False,'Dimethyl ether lacks a hydroxyl group.'),
('boronic acid','boronic_acid','CB(O)O',True,True,'Methylboronic acid satisfies the query.'),
('boronate','boronic_acid','CC1(C)OB(C)OC1(C)C',True,False,'An ester can be missed because neither ester oxygen bears hydrogen or a negative charge.'),
('boronic acid','boronic_acid','OB(O)O',True,True,'The query accepts boric acid because it does not require a carbon neighbour.'),
('boronate','boronic_acid','C[B-](O)(O)O',True,False,'Tetracoordinate boron does not satisfy the tricoordinate query.'),
('there is no ester','ester','CCO',True,False,'The original mention rule does not resolve negation.'),
('esters','ester','CC(=O)OC',True,True,'Plural forms are recognized.'),
('together','ether','COC',False,True,'Letter boundaries suppress the substring match.')]
zz=[]
for text,key,mol,ct,mt,why in examples:
    a=key in dh.extract_chemical_entities(text).get('functional_groups',set())
    m=Chem.MolFromSmiles(mol)
    b=key in dh._get_mol_fgs(m)
    assert m is not None and ct==a and mt==b,(text,key,mol,a,b)
    zz.append(dict(phrase=text,category=key,structure_SMILES=mol,text_match=int(a),query_match=int(b),
                   flag_if_only_evidence=int(a and not b),interpretation=why))
save('Verifier_examples.csv',zz)
files=['diagnose_hallucination.py','diagnose_multitask.py','reward/verification_grounded_reward.py','semantic_entropy.py','eval/cot_condsent.py','eval/cot_drift.py']
rules=dict(
 version=release,source_sha256={f:digest(f) for f in files},audit_rdkit=rdBase.rdkitVersion,
 counts=dict(category=len(db),specific=len(db)-len(gen),generic=len(gen),alias_entries=len(alias_rows),class_hints=9),
 extraction=dict(normalization='lowercase, strip outer whitespace and collapse whitespace runs to one space',
                 regex='See Verifier_aliases.csv for all group expressions. Molecular-class names use the same boundary and plural rules.',
                 categories='One occurrence per distinct category per response. Multiple categories may match one span.',
                 graph='RDKit HasSubstructMatch on each parseable molecular graph',
                 scope='Each named category needs a match in any one source in the evidence list.',
                 cap2mol_derivation_re=dh._DERIV_RE.pattern,
                 cap2mol_context_each_side_characters=dh._DERIV_WINDOW,
                 cap2mol_description_split_re=r'(?<=[.!?])\s+',
                 cap2mol_description_exclude_if_contains=dh.BIO_ROLE_KEYWORDS,
                 cap2mol_description_fallback='Original description if no structural sentence remains.'),
 tasks=dict(
    cap2mol=dict(scan='reasoning outside derivation windows',evidence=['predicted graph','reference graph','structural prompt text'],class_hints=True),
    mol2cap=dict(scan='reasoning and generated caption together',evidence=['input graph']),
    retrosynthesis=dict(scan='reasoning',evidence=['input product graph','each parseable predicted reactant']),
    s2_design=dict(scan='reasoning',evidence=['source molecule if supplied','predicted graph','instruction text']),
    forward_prediction=dict(scan='reasoning',evidence=['each parseable input reactant','each parseable predicted product'])),
 scores=dict(
    variables={'g':'distinct group categories mentioned, including generic categories','u':'unsupported group categories',
               'c':'number of distinct molecular-class hints mentioned','w':'number of contradicted class hints',
               'v':'verified specific categories','f':'unsupported specific categories'},
    cap2mol_ER='min(100, 15*(5*u+8*w)/(max(g,1)+(c if w>0 else 0)))',
    other_ER='60*u/max(g,1)',
    rounding='ER rounded to two decimal places. No flags yields zero, including when no category is extracted.',
    specificity='2*min(v,5)/5*v/(v+f) if v>0 else 0',
    continuation_reward='0.1*format + 0.4*accuracy*I(ER == 0) + 0.4*(1-overall/100) + 0.2*specificity',
    accuracy='Exact match in cap2mol and retrosynthesis, caption token-set Jaccard for mol2cap, task success for design.'))
(out/'Verifier_rules.json').write_text(json.dumps(rules,ensure_ascii=False,indent=2)+'\n')
print(rules['counts'],rdBase.rdkitVersion)
