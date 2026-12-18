"""Reconstruct the paired USPTO results and verify Supplementary Table 1."""
import csv
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
BOOK = 'Source_Data/Supplementary_Table_1.xlsx'


def sample():
    decisions=list(csv.DictReader((BASE/'cohort.csv').open()))
    keep={d['id'] for d in decisions if d['keep']=='1'}
    assert len(keep)==4956 and len(decisions)==5007
    old=load_workbook(BASE/'baseline'/BOOK,read_only=True,data_only=True)
    records=[r for r in list(old['USPTO records'].values)[1:] if r[1] in keep]
    flags=[s for s in list(old['USPTO subsets'].values)[1:] if s[1] in keep]
    old.close()
    assert len(records)==len(flags)==4956
    for r,s in zip(records,flags):
        assert r[:2]==s[:2] and not s[7]
        assert s[2]==r[4]*r[8] and s[3]==s[2]*(r[6]==r[10])
        assert s[4]==s[2]*r[12]*r[16] and s[8]==s[2]
        assert s[9]==s[2]*(1-s[5])*(1-s[6])
    return records,flags


def stats(rows, name, direction, start):
    n=len(rows)
    a,b=zip(*((r[start],r[start+4]) for r in rows))
    counts=Counter(zip(a,b))
    groups=defaultdict(lambda:[0,0])
    for r in rows:
        p=groups[r[2]]
        p[0]+=1
        p[1]+=r[start+4]-r[start]
    w,d=np.array(list(groups.values())).T
    rng=np.random.default_rng(20261205)
    rep=[]
    for _ in range(100):
        idx=rng.integers(len(groups),size=(100,len(groups)),dtype=np.int32)
        rep.extend(100*d[idx].sum(axis=1)/w[idx].sum(axis=1))
    lo,hi=map(float,np.percentile(rep,[2.5,97.5]))
    total=[name,direction,n,len(groups),sum(a),sum(b),sum(a)/n,sum(b)/n,(sum(b)-sum(a))*100/n,lo,hi]
    detail=[name,direction,*[counts[z] for z in [(1,0),(0,1),(1,1),(0,0)]],
            *[sum(r[start+k] for r in rows) for k in (1,5,2,6)]]
    return total,detail


def summarize(r,s):
    def subset(i):
        return [x for x,y in zip(r,s) if y[i]]
    both_retro=[x for x in r if x[12]*x[16]]
    tests=[(subset(2),'Both correct','Forward',5),
           (subset(3),'Equal counts','Forward',5),
           (subset(4),'Both directions','Forward',5),
           (subset(4),'Both directions','Retro',13),
           (both_retro,'Both correct','Retro',13),
           (subset(9),'Either side excluded','Forward',5),
           (r,'All','Forward',5),(r,'All','Retro',13)]
    return [stats(*t) for t in tests]


def main():
    r,s=sample()
    book=load_workbook(BASE/BOOK,read_only=True,data_only=True)
    assert list(book['USPTO records'].values)[1:]==r
    assert list(book['USPTO subsets'].values)[1:]==s
    checks=list(book['USPTO checks'].values)
    paired=list(book['USPTO paired'].values)
    results=summarize(r,s)
    for i,(row,detail) in enumerate(results):
        if i<6:
            assert tuple(row[:2])==checks[4+i][:2]
            np.testing.assert_allclose(checks[4+i][2:],row[2:],atol=1e-8)
            assert checks[15+i][:10]==tuple(detail)
        print(row)
    for j,i in enumerate([6,0,7,4]):
        a=results[i][0]
        np.testing.assert_allclose(paired[13+j][2:6],[a[2],*a[8:]],atol=1e-8)
    for j,i in enumerate([4,12]):
        assert paired[4+3*j][2:7:2][0]==len(r)
        for k in (0,4):
            assert sum(x[i+k] for x in r)==paired[4+3*j][3+k//2]
    print('Verified both directions, shared outcomes and 10,000 patent resamples per comparison.')


if __name__=='__main__':
    main()
