import csv,json,collections,statistics as st,math
from pathlib import Path
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize():
 new=read(ROOT/'holdout/runs.csv')
 old=read(ROOT/'old_runs.csv')
 assert len(new)==4800 and all(r['status']=='completed' and r['tasks']==r['verified'] for r in new)
 group=collections.defaultdict(dict)
 for r in new:group[r['arm']][r['layout'],r['scenario'],r['seed']]=r
 summary=[]
 for a,g in group.items():
  summary.append(dict(arm=a,n=len(g),C=st.mean(float(r['closure_min']) for r in g.values()),F=st.mean(float(r['flight_min']) for r in g.values()),score=st.mean(float(r['flight_min'])+8*float(r['closure_min']) for r in g.values())))
 save(ROOT/'means.csv',summary)
 pairs=[]
 for ref in ['A','C','E','J','K']:
  for field in ['closure_min','flight_min']:
   assert group[ref].keys()==group['L'].keys()
   d=collections.defaultdict(list)
   for k,l in group['L'].items():d[k[0]].append(float(l[field])-float(group[ref][k][field]))
   delta=[st.mean(v) for v in d.values()];mean=st.mean(delta);se=st.stdev(delta)/math.sqrt(10);ci=t.ppf(.975,9)*se
   pairs.append(dict(comparator=ref,metric=field,delta=mean,low=mean-ci,high=mean+ci,p=2*t.sf(abs(mean/se),9) if se else int(mean==0)))
 family=sorted([x for x in pairs if x['comparator'] in ['A','J']],key=lambda x:x['p']);h=0
 for i,x in enumerate(family):h=max(h,min(1,(len(family)-i)*x['p']));x['primary_holm_p']=h
 for x in pairs:x.setdefault('primary_holm_p','')
 save(ROOT/'paired_map_statistics.csv',pairs)
 # Validate all executed relocation decisions and preserve a change audit.
 drones={};executed=0
 for r in read(ROOT/'holdout/decisions.csv'):
  k=tuple(r[n] for n in ['layout','scenario','arm','seed'])
  ds=drones.setdefault(k,[0,0,1,1,2,2,3,4])
  if not r['actual']:continue
  i,b,z=json.loads(r['actual'])
  if b>float(r['time_min'])+1e-7:continue
  if ds[i]!=z:
   assert ds.count(ds[i])>1,(k,ds,i,z)
   ds[i]=z;executed+=1
  assert all(ds.count(j)>=1 for j in range(5))
 prev={(r['layout'],r['scenario'],r['arm'],r['seed']):r for r in old}
 changed=[]
 for r in new:
  k=tuple(r[n] for n in ['layout','scenario','arm','seed']);p=prev[k]
  dc=float(r['closure_min'])-float(p['closure_min']);df=float(r['flight_min'])-float(p['flight_min'])
  changed.append(dict(layout=k[0],scenario=k[1],arm=k[2],seed=k[3],delta_C=dc,delta_F=df,changed=int(max(abs(dc),abs(df))>1e-7)))
 save(ROOT/'old_vs_new.csv',changed)
 oldplan={(r['layout'],r['scenario'],r['plan']):json.loads(r['route']) for r in read(ROOT/'old_plans.csv')}
 plans=read(ROOT/'holdout/plans.csv');pc=collections.Counter()
 for r in plans:pc[r['plan']]+=json.loads(r['route'])!=oldplan[r['layout'],r['scenario'],r['plan']]
 print(summary);print('changed plans',dict(pc));print('changed runs',collections.Counter(r['arm'] for r in changed if r['changed']))
 (ROOT/'validation.json').write_text(json.dumps(dict(runs=len(new),all_completed=True,empty_station_violations=0,executed_relocations=executed,changed_plans=dict(pc)),indent=2))
if __name__=='__main__':summarize()
