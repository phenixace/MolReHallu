from pathlib import Path as P
from collections import defaultdict
import csv,os,re,hashlib,io,json
from zipfile import ZipFile
from xml.etree import ElementTree as ET
F=P(__file__).resolve().parent
S=F.parent/'spans'
def read(f):return list(csv.DictReader(f.open(encoding="utf-8-sig")))
groups=['single_span','distributed','incomplete']
models=['Chem-R','Chem-R-Faithful']
def mid(m):return m.replace('-Faithful','F')
pair={(r['model'],r['uid']):r for r in read(F/'paired.csv') if r['task']=='retrosynthesis' and r['archive_correct']=='1'}
frows=read(S/'Fig5e_responses.csv')
assert len(frows)==len(pair)==4610
xy={(r['model'],r['uid']):r for r in frows}
assert xy.keys()==pair.keys()
plot={(r['model'],r['stratum']):r for r in read(F/'plot.csv')}
boot={(r['model'],r['stratum']):r for r in read(F/'patent_bootstrap.csv') if r['classification']=='reread'}
parts=defaultdict(list); rec=defaultdict(list)
for token,store in [('candidates',parts),('recovered',rec)]:
 for x in read(S/('Fig5e_'+token+'.csv')):
  store[x['model'],x['uid']].append(x)
for key,r in xy.items():
 a=pair[key]
 for k in 'plot_stratum draft_flip fg_flip input_echo n_ref_components reread_n_ref_found additional_candidate_component reread_additional_component'.split():assert a[k]==r[k]
 assert len(parts[key])==int(r['n_occurrences'])
 assert len(rec[key])==int(r['n_recovered'])
 assert int(r['additional_candidate_component'])==max(int(x['other_component']) for x in parts[key])
 assert int(r['reread_additional_component'])==max(int(x['other_component']) for x in parts[key]+rec[key])
 g='single_span' if any(int(x['whole_precursor_set']) for x in parts[key]+rec[key]) else 'distributed' if r['n_ref_components']==r['reread_n_ref_found'] else 'incomplete'
 assert g==r['plot_stratum']
rows=[]
for m in models:
 for g in groups+['complete','no_component']:
  items=[r for r in frows if r['model']==m and (r['plot_stratum']==g or g=='complete' and r['plot_stratum']!='incomplete' or g=='no_component' and not int(r['reread_n_ref_found']))]
  def add(k):return sum(int(r[k]) for r in items)
  n=len(items);d=add('draft_flip');t=add('fg_flip');a=add('additional_candidate_component');b=add('reread_additional_component')
  res=dict(model=mid(m),coverage=g,n=n,draft_flips=d,group_flips=t,draft_pct=round(100*d/n,1),group_pct=round(100*t/n,1),extra_original=a,extra_reread=b,product=add('input_echo'),flip_product=sum(int(r['draft_flip'])*int(r['input_echo']) for r in items),flip_extra=sum(int(r['draft_flip'])*int(r['additional_candidate_component']) for r in items))
  if g in groups:
   j=plot[m,g];bt=boot[m,g];assert (n,d,t)==tuple(int(j[k]) for k in ('n','draft_flips','fg_flips'))
   assert abs((d-t)*100/n-float(bt['draft_minus_fg_pp']))<1e-5
   res.update(diff_pp=round(100*(d-t)/n,1),lo=round(float(bt['draft_minus_fg_pp_cluster_lo']),1),hi=round(float(bt['draft_minus_fg_pp_cluster_hi']),1))
  print(' '.join(str(x) for x in res.values()))
  rows.append(res)
with (F/'paired_coverage_check.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('4649',[(r["plot_stratum"],r["draft_flip"],r["fg_flip"]) for r in frows if r['model']==models[1] and r['uid'].endswith('_4649')])
print('per-task paired')
for r in read(F/"rates.csv"):
 if r['stratum']=='paired':print(r['model'],r['task'],r['n'],r['draft_flips'],r['fg_flips'])
