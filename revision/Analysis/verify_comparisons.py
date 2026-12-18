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
assert len(r)==len(u)==4956 and all(x[:2]==y[:2] for x,y in zip(r,u))
assert len(set(x[2] for x in r))==4147
assert sum(y[7] for y in u)==0
assert sum(y[5] for y in u)==9 and sum(y[6] for y in u)==3
assert len({x[1] for x in r})==len(r)
assert sum(y[2] for y in u)==3530
s=rows(A,'Scaffold records')
assert len(s)==1500 and [sum(x[j] for x in s) for j in (7,12)]==[673,1158]
for k,expected in [(14,(637,372,21)),(15,(562,330,20)),(16,(245,146,7))]:
    sel=[x for x in s if x[k]]
    assert (len(sel),sum(x[8] for x in sel),sum(x[13] for x in sel))==expected
assert sorted((r[3],r[4]) for r in rows(A,'ChemIQ'))==[(33,3),(33,14),(35,2),(36,15)]
d=rows(B,'Response counts')
assert len(d)==84 and sum(x[2] for x in d)==112392
for m,c in [('Chem-R',(15878,6535)),('Chem-R-Faithful',(15927,14139))]:
    assert tuple(sum(x[i] for x in d if x[0]==m) for i in [6,7])==c
assert len(rows(B,'Categories'))==99 and len(rows(B,'Aliases'))==231
e=rows(B,'Entropy by task')
assert len(e)==60 and sum(x[4] for x in e)==802800 and len(set(x[0] for x in e))==5
print('Verified paired comparisons, scaffold criteria, ChemIQ notation, scoring denominators and entropy counts.')
