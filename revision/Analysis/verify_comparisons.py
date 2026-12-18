"""Check published denominators from the two workbooks. No network or models needed."""
from pathlib import Path
import sys
from openpyxl import load_workbook
def read(x):
    return load_workbook(x,read_only=True,data_only=True)
D=Path(sys.argv[1])
A=read(D/'Supplementary_Table_1.xlsx')
B=read(D/'Supplementary_Table_2.xlsx')
def rows(w,s):
    it=w[s].values
    return list(it)[2 if w is B else 1:]
r=rows(A,'USPTO records');u=rows(A,'USPTO subsets')
assert len(r)==len(u)==5007 and all(x[:2]==y[:2] for x,y in zip(r,u))
assert len(set(x[2] for x in r))==4188
assert sum(y[7] for y in u)==23
for x,y in zip(r,u):
    assert y[2]==x[4]*x[8] and y[3]==y[2]*(x[6]==x[10])
    assert y[4]==y[2]*x[12]*x[16] and y[7]==y[5]*y[6]
    assert y[8]==y[2]*(1-y[7]) and y[9]==y[2]*(1-y[5])*(1-y[6])
for ix,dr,expect in [(2,0,(3565,2044,299)),(3,0,(848,566,55)),(4,0,(1547,878,106)),(4,8,(1547,1333,100)),(8,0,(3550,2033,299)),(9,0,(3539,2026,299)),(None,8,(1954,1695,131))]:
    selected=[x for x,y in zip(r,u) if (y[ix] if ix is not None else x[12]*x[16])]
    print(ix,dr,expect,(len(selected),sum(x[5+dr] for x in selected),sum(x[9+dr] for x in selected)))
    assert (len(selected),sum(x[5+dr] for x in selected),sum(x[9+dr] for x in selected))==expect
    if ix==2:assert [sum(x[k] for x in selected) for k in [6,10,7,11]]==[18652,21662,2946,306]
    if ix==8:assert len(set(x[2] for x in selected))==3049
s=rows(A,'Scaffold records')
assert len(s)==1500 and [sum(x[j] for x in s) for j in (7,12)]==[673,1158]
for k,expected in [(14,(637,372,21)),(15,(562,330,20)),(16,(245,146,7))]:
    sel=[x for x in s if x[k]]
    assert (len(sel),sum(x[8] for x in sel),sum(x[13] for x in sel))==expected
assert sorted((r[3],r[4]) for r in rows(A,'ChemIQ'))==[(33,3),(33,14),(35,2),(36,15)]
d=rows(B,'Response counts')
assert len(d)==84 and sum(x[2] for x in d)==112749
for m,c in [('Chem-R',(15929,6544)),('Chem-R-Faithful',(15978,14182))]:
    assert tuple(sum(x[i] for x in d if x[0]==m) for i in [6,7])==c
assert len(rows(B,'Categories'))==99 and len(rows(B,'Aliases'))==231
e=rows(B,'Entropy by task')
assert len(e)==60 and sum(x[4] for x in e)==805350 and len(set(x[0] for x in e))==5
print('Verified paired comparisons, scaffold criteria, ChemIQ notation, scoring denominators and entropy counts.')
