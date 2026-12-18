"""Rebuild Supplementary Table 1 from the archive. Invoke from the repository root."""
import argparse
import csv
from pathlib import Path
from collections import Counter
import json

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from reactions import BASE, BOOK, sample, summarize


def put(sheet, row, seq, first=1):
    for j, v in enumerate(seq, first):
        sheet.cell(row,j).value=v


def refresh(sheet,data):
    if len(data)+1 < sheet.max_row:
        sheet.delete_rows(len(data)+2,sheet.max_row-1-len(data))
    for i, record in enumerate(data,2):
        put(sheet,i,record)
    for tab in sheet.tables.values():
        tab.ref=f"A1:{get_column_letter(sheet.max_column)}{len(data)+1}"
        if tab.autoFilter:
            tab.autoFilter.ref=tab.ref


def build(target,metrics,results):
    b=load_workbook(BASE/'baseline'/BOOK)
    records,flags=sample()
    for n in ['Tasks','Methods','Contents','Provenance']:
        sh=b[n]
        for row in sh:
            for cell in row:
                if isinstance(cell.value,str):
                    cell.value=cell.value.replace('16,107','16,056')
    for i in [4,15]:
        sh=b['Tasks']
        sh.cell(i,4).value='Unique reactions outside the training split'
        for j in [5,6,8,9]:
            sh.cell(i,j).value=len(records)
        sh.cell(i,10).value='See USPTO selection'
    for i in (13,15):
        put(b['Provenance'],i,[4956,'4,956 distinct reaction pairs from the last 5,007 records after excluding training matches'],4)
        b['Provenance'].row_dimensions[i].height=54
    sh=b['Reaction classes']
    cls=Counter(int(row[3]) for row in records)
    for i in range(2,12):
        sh.cell(i,3).value=cls[int(sh.cell(i,2).value)]
    sh=b['Structures']
    for i,r in enumerate(list(sh.values),1):
        if r[0]=='retrosynthesis':
            put(sh,i,metrics[r[1]+'|'+r[2]][0],4)
    sh=b['Features']
    for i,r in enumerate(list(sh.values),1):
        if r[0]=='retrosynthesis':
            values,freq=metrics[r[1]+'|'+r[2]]
            put(sh,i,[freq[r[3]].get(str(r[4]),0),values[1]],6)
    refresh(b['USPTO records'],records)
    refresh(b['USPTO subsets'],flags)
    p=b['USPTO paired']
    p['A2']='Both models saw the same 4,956 reactions in each direction. The USPTO selection sheet records the inclusion rule for every source row.'
    for i,base in enumerate([4,12]):
        n=len(records)
        a,c=[sum(row[base+k] for row in records) for k in [0,4]]
        put(p,5+3*i,[n,a,a/n,c,c/n],3)
    for j,i in enumerate([6,0,7,4]):
        a=results[i][0]
        put(p,[6,7,9,10][j],[a[k] for k in (2,4,6,5,7)],3)
        put(p,14+j,[a[2],*a[8:]],3)
    sh=b['USPTO checks']
    sh['A2']='Rates use reactions answered correctly by both models. R denotes Chem-R and F denotes Chem-RF. The sensitivity check also excludes matches on just one side of the reaction.'
    for i,(stat,detail) in enumerate(results[:6]):
        put(sh,5+i,stat)
        put(sh,16+i,detail)
    sh['A24']='Matches to the retrosynthesis continuation data among retained test reactions'
    sh['B25']='All 4,956'
    for i,ix in enumerate([(5,),(6,),(5,6),(7,)],26):
        sub=[y for y in flags if any(y[k] for k in ix)]
        put(sh,i,[len(sub),sum(y[2] for y in sub)],2)
    sh['E28']='The final sensitivity row above excludes all one-sided matches. Structures compares individual graphs across structural roles.'
    sh['E29']='The USPTO selection sheet documents the split and filtering steps. Each retained reaction occurs once.'
    sh=b['Contents']
    sh['B13']='Correct answers and flagged traces for both directions. See USPTO selection for filtering.'
    sh=b.create_sheet('USPTO selection',b.sheetnames.index('USPTO records'))
    for i,text in enumerate([
        'USPTO-50k   |   Selection for forward prediction and retrosynthesis',
        'We matched full reactant sets and products as canonical isomeric SMILES, preserving disconnected components.',
        'From the last 5,007 rows, we retained the first instance of each graph pair (5,001). We excluded 45 pairs found in the first 40,002 training rows, leaving 4,956.',
        'The 23 pairs also present in continuation training are a subset of the 45 training matches. “Record” is the zero-based test ID. Both directions use the same rows.',
        'The upstream file hash is on Sources. The released cohort.csv records all decisions. A match on one side alone does not exclude a reaction.'],1):
        sh.merge_cells(start_row=i,start_column=1,end_row=i,end_column=7)
        sh.cell(i,1).value=text
        sh.cell(i,1).alignment=Alignment(vertical='center',wrap_text=True)
        sh.row_dimensions[i].height=36 if i!=1 else 28
        sh.cell(i,1).font=Font(name='Arial',size=12 if i==1 else 10,bold=i==1,color='FFFFFF' if i==1 else '183649')
        sh.cell(i,1).fill=PatternFill('solid',fgColor='193C51' if i==1 else 'EFF5F7')
    put(sh,6,['Record','Retro ID','Forward ID','Repeats row ID','Train pair','Continuation pair','Keep'])
    for j,width in enumerate([12,23,25,21,15,23,10],1):
        sh.column_dimensions[get_column_letter(j)].width=width
        c=sh.cell(6,j)
        c.font=Font(name='Arial',size=10,bold=True,color='FFFFFF')
        c.fill=PatternFill('solid',fgColor='1B5162')
    sh.row_dimensions[6].height=22
    with (BASE/'cohort.csv').open() as f:
        for i,r in enumerate(csv.DictReader(f),7):
            k=int(r['record'])
            put(sh,i,[k,r['id'],'rxnpred_test_'+str(k),r['duplicate_of'] or None,
                      int(r['reason'] in ['upstream_train','continuation']),int(r['reason']=='continuation'),int(r['keep'])])
    sh.freeze_panes='B7'
    sh.auto_filter.ref='A6:G5013'
    b.save(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--coverage',type=Path,help='JSON exported by structures.py')
    opts=parser.parse_args()
    if opts.coverage:
        m=json.loads(opts.coverage.read_text())
    else:
        from structures import calculate
        m=json.loads(json.dumps(calculate()))
    build(opts.out,m,summarize(*sample()))
