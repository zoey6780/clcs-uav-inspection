from pathlib import Path
import csv,json,gzip,collections,statistics as st,math,hashlib
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
def save(name,rows):
 with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def means(rows,group,metrics):
 g=collections.defaultdict(list)
 for r in rows:g[tuple(r[k] for k in group)].append(r)
 return [dict(zip(group,k),n=len(rr),**{m:st.mean(float(x[m]) for x in rr if x.get(m) is not None and x.get(m)!='') for m in metrics}) for k,rr in g.items()]
def collect():
 allrows=[];plantimes=[];planned=[];scores=[]
 paths=list((ROOT/'publication').glob('*.json.gz'))
 assert len(paths)==390,len(paths)
 for p in sorted(paths):
  x=json.load(gzip.open(p,'rt',encoding='utf-8'));spec=x['spec'];kind,speed,rate,size,layout,scenario=spec
  rows,plans,trace,*tail=x['data']
  for r in rows:
   assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(experiment=kind,speed=speed,rate=rate);allrows.append(r)
  for r in plans:r.update(experiment=kind,speed=speed,rate=rate);planned.append(r)
  for r in trace:r.update(experiment=kind,speed=speed,rate=rate);scores.append(r)
  timing=tail[-1];timing.update(experiment=kind,speed=speed,rate=rate,size=size,layout=layout,scenario=scenario);plantimes.append(timing)
 assert len(allrows)==19200,len(allrows)
 save('publication_runs',allrows);save('publication_plans',planned);save('publication_scores',scores);save('publication_timing',plantimes)
 metrics=['closure_min','flight_min']
 m=means(allrows,['experiment','speed','rate','size','arm'],metrics);save('publication_means',m)
 improvements=[]
 for (kind,v,eta,size) in dict.fromkeys((r['experiment'],r['speed'],r['rate'],r['size']) for r in allrows):
  a,b=[next(r for r in m if r['experiment']==kind and r['speed']==v and r['rate']==eta and r['size']==size and r['arm']==arm) for arm in ['conventional','proposed']]
  improvements.append(dict(experiment=kind,speed=v,rate=eta,size=size,C_reduction=100*(1-b['closure_min']/a['closure_min']),F_reduction=100*(1-b['flight_min']/a['flight_min'])))
 save('publication_improvements',improvements)
 # Independent, original, and validation percentages for a common data-only table.
 orig=read(ROOT/'original_components.csv')
 om=means(orig,['arm'],['C','F','relocations']);save('original_component_means',om)
 # Preserve per-map confidence intervals.
 pm=[]
 for ref in ['baseline','greedy','no_forecast']:
  d=collections.defaultdict(list); rr={(r['layout'],r['scenario'],r['seed']):r for r in orig if r['arm']==ref}
  cc=[r for r in orig if r['arm']=='clcs']
  for metric in ['C','F','relocations']:
   d.clear()
   for r in cc:d[r['layout']].append(float(r[metric])-float(rr[r['layout'],r['scenario'],r['seed']][metric]))
   vals=[st.mean(x) for x in d.values()];mu=st.mean(vals);se=st.stdev(vals)/math.sqrt(len(vals));half=t.ppf(.975,len(vals)-1)*se
   pm.append(dict(reference=ref,metric=metric,delta=mu,low=mu-half,high=mu+half,p=2*t.sf(abs(mu/se),len(vals)-1) if se else int(mu==0)))
 save('original_component_statistics',pm)
 # Scenario reductions on the original maps.
 sm=means(orig,['scenario','arm'],['C','F'])
 ssum=[]
 for sc in dict.fromkeys(r['scenario'] for r in orig):
  a,b=[next(r for r in sm if r['scenario']==sc and r['arm']==arm) for arm in ['baseline','clcs']]
  ssum.append(dict(scenario=sc,C_reduction=100*(1-b['C']/a['C']),F_reduction=100*(1-b['F']/a['F'])))
 save('original_scenario_improvements',ssum)
 for folder in ['forecast','supply','efficiency']:
  assert (ROOT/folder/'COMPLETE.json').exists(),folder
 eff=read(ROOT/'efficiency/runs.csv');ed=read(ROOT/'efficiency/decisions.csv')
 assert len(eff)==2000
 timing=collections.defaultdict(float)
 for r in ed:timing[tuple(r[k] for k in ['size','layout','scenario','arm','seed'])]+=float(r['seconds'])*1000
 out=[]
 for size in ('5','6','8','10'):
  for a in ('A','E','J','L','RHO'):
   rr=[r for r in eff if r['size']==size and r['arm']==a];ok=[r for r in rr if r['status']=='completed']
   out.append(dict(size=size,arm=a,n=len(rr),completed=len(ok),planning_timeouts=sum(r['status']=='planning_timeout' for r in rr),C=st.mean(float(r['closure_min']) for r in ok) if ok else '',F=st.mean(float(r['flight_min']) for r in ok) if ok else '',total_dispatch_ms=st.mean(timing[tuple(r[k] for k in ['size','layout','scenario','arm','seed'])] for r in ok) if ok else '',relocations=st.mean(float(r['relocation_count']) for r in ok) if ok else ''))
 save('efficiency_summary',out)
 # Evidence that the manuscript and figure sources were untouched.
 before=json.loads((ROOT/'paper_unchanged_hashes.json').read_text())
 paper_same=all(Path(p).exists() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in before.items())
 report=dict(paper_unchanged=paper_same,publication_runs=len(allrows),efficiency_runs=len(eff),publication_jobs=len(paths),tests_complete=True)
 (ROOT/'data_update_validation.json').write_text(json.dumps(report,indent=2))
 print('Collected',len(allrows),'publication simulations and',len(eff),'efficiency runs')
if __name__=='__main__':collect()
