"""Reproduce the three graph comparisons in Fig. 6a from the released responses.
Run from the project root using Python with RDKit. No network or model calls.
The comparisons test connectivity, not reaction mechanisms or atom provenance.
"""
from pathlib import Path
import gzip
import json
import re
from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parents[2]
# Python character offsets into the original, already released answer field.
WINDOWS = (
    ("Chem-R-Faithful", "uspto_test_1", 1670, 2301),
    ("ChemDFM-R", "uspto_test_31", 538, 1011),
    ("ether-0", "uspto_test_76", 779, 1165),
)

def canonical(mol):
    """Order-independent stereochemistry-aware representation of the full set."""
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

def matches(mol, pattern):
    return mol.GetSubstructMatches(Chem.MolFromSmarts(pattern))

def one(mol, pattern):
    hits = matches(mol, pattern)
    assert len(hits) == 1, (pattern, hits)
    return hits[0]

def test_alcohol(product, reference):
    # Compare both complete graphs after normalizing just the terminal C=O bond.
    c, o = one(product, '[CH1;X3](=[O;X1])')
    one(reference, '[CH2;X4][OH1]')
    normalized = Chem.RWMol(product)
    normalized.GetBondBetweenAtoms(c, o).SetBondType(Chem.BondType.SINGLE)
    Chem.SanitizeMol(normalized)
    assert canonical(normalized) == canonical(reference)
    return dict(changed_site='terminal aldehyde in product / primary alcohol in precursor',
                entire_graph_matches_after_single_bond_order_change=True,
                product_zero_based_indices=[c,o])

def test_ester(product, reference):
    # Test both possible oxygen assignments. Retain the reference atom set
    # except for chloride, whose absence is specified by the product graph.
    acyl, _, cl = one(reference, '[C;X3](=[O;X1])Cl')
    _, side = one(reference, '[CH2;X4][OH1]')
    _, phenol = one(reference, 'c[OH1]')
    assert side != phenol
    result = {}
    for label, oxygen in [('side_chain',side), ('phenolic',phenol)]:
        candidate = Chem.RWMol(reference)
        candidate.AddBond(acyl, oxygen, Chem.BondType.SINGLE)
        candidate.RemoveAtom(cl)
        Chem.SanitizeMol(candidate)
        result[label] = dict(candidate_graph=canonical(candidate),
                             matches_product=canonical(candidate)==canonical(product))
    assert result['side_chain']['matches_product'] and not result['phenolic']['matches_product']
    one(product, 'c[OH1]')
    one(product, '[C;X3](=[O;X1])[O;X2][CH2]c')
    return dict(oxygen_assignments=result, free_phenolic_hydroxyl_in_product=True)

def compare(model, uid, i, j):
    with gzip.open(ROOT / 'data/responses' / model / 'retrosynthesis/output.json.gz','rt') as source:
        row, = (item for item in json.load(source) if item['id']==uid)
    answer=row['answer']
    prediction = re.search(r'(?:<answer>|<\|answer_start\|>)(.*?)(?:</answer>|<\|answer_end\|>)',answer,re.S)[1].strip()
    product,reference,predicted=map(Chem.MolFromSmiles,(row['question'],row['gt'],prediction))
    assert canonical(reference)==canonical(predicted)
    if uid=='uspto_test_1':
        result=test_ester(product,reference)
        quotes=['hydroxymethyl group on the ring, which could participate in the esterification','reacting with the phenol']
    elif uid=='uspto_test_31':
        result=test_alcohol(product,reference)
        assert len(matches(product,'c1ccccc1')) == len(matches(reference,'c1ccccc1')) == 3
        result['aromatic_rings_retained']=3
        quotes=['aromatic rings remain intact','reverting the oxidation change']
    elif uid=='uspto_test_76':
        result=test_alcohol(product,reference)
        one(product, '[C][OX2][Si]')
        one(reference,'[C][OX2][Si]')
        result['silyl_ether_retained']=True
        assert row['question'] in answer[:j]
        quotes=['reduced to a primary alcohol','silyl ether group is a protecting group and should remain intact']
    else:
        raise ValueError(uid)
    assert all(t in answer[i:j] for t in quotes)
    return dict(checkpoint=model,record=uid,product=row['question'],reference=row['gt'],
                prediction=prediction,canonical_isomeric_precursors_match=True,
                phrases_in_original_window=quotes,**result)

if __name__=='__main__':
    results = [compare(*window) for window in WINDOWS]
    assert len(results)==3
    print(json.dumps(dict(rdkit=rdBase.rdkitVersion,examples=results),indent=2))
