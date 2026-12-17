import csv, ast, statistics as st
from pathlib import Path
import supplement_20261202 as s
from scipy.stats import t
from collections import defaultdict
import os
os.chdir(Path(__file__).resolve().parent)
def read(n):
 with open(n+'.csv',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(n,rows):
 with open(n+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):return int(r['layout']),r['scenario']
def plans(n,a):return {key(r):ast.literal_eval(r['routes']) for r in read(n) if r['arm']==a and r['routes']}
lo=plans('test_planning','nearby');hi=plans('scheme1_planning','s1_0.5');full=plans('new_planning','weight8')
assert len(lo)==40 and lo.keys()==hi.keys()==full.keys()
pool=defaultdict(dict)
for r in read('planning_pool'):pool[key(r)][int(r['mask'])]=float(r['planning_total_flight'])+8*float(r['planning_closure'])
ref={(key(r),r['arm'],int(r['seed'])):r for n in ['new_samples','frozen_prior_samples'] for r in read(n)}
e=s.engine('ablation_engine',s.PATCHED);s.setup(e,5)
# Match the original Python 3.10 left-to-right floating-point sum.
def sum310(values,start=0):
 for v in values:start+=v
 return start
e.sum=sum310
audit=[];out=[];details=[];choices=[];draws=[];fixedplans=[]
for k in sorted(lo):
 layout,sc=k;factor,conc=s.SCENARIOS[sc];pts=e.make_points(layout,conc)
 base=dict(layout=layout,scenario=sc)
 def sample(i):
  c=e.make_cases(pts,i,factor)
  assert c
  draws.append(dict(**base,seed=i,phase='planning' if i<900000 else 'test',cases=repr(c)))
  return c
 planning=[sample(661000+layout%100*100+i) for i in range(16)]
 def prepare(plan):
  routes=tuple(tuple(e.patrol([pts[i] for i in seq]) for seq in rr) for rr in plan)
  assert sorted(i for rr in plan for seq in rr for i in seq)==list(range(100))
  assert all(pts[i].station==h for h,rr in enumerate(plan) for seq in rr for i in seq)
  assert all(q.energy<=70+1e-7 for rr in routes for q in rr)
  _,d,_,fl=e.simulate(pts,routes,{},'no_reflight')
  b=e.Baseline(d);b.flight_total=sum(f[1] for f in fl)
  return routes,d,b
 def combine(m):return tuple((hi if m>>j&1 else lo)[k][j] for j in range(5))
 def local(m):
  d=prepare(combine(m))[1]
  return [sum(e.RISK_PROBABILITY[p.risk]*d[p.id] for p in pts if p.station==h) for h in range(5)]
 a,b=local(0),local(31)
 pool[k]={}
 for m in range(32):
  routes,_,bl=prepare(combine(m));metrics=[]
  for case in planning:
   e.DECISION_TIMES=[]
   rr=e.simulate(pts,routes,case.copy(),'cfa_prediction',bl)[0]
   assert rr['tasks']==rr['verified']
   metrics.append(rr)
  pool[k][m]=st.mean(r['flight_min']+8*r['closure_min'] for r in metrics)
 lm=sum((y<x)<<j for j,(x,y) in enumerate(zip(a,b)))
 scores={}
 for m in range(32):
  _,d,bl=prepare(combine(m))
  D=st.mean(st.mean(d[i] for i in c) for c in planning)
  scores[m]=bl.flight_total+8*D
  details.append(dict(**base,mask=m,initial_F=bl.flight_total,mean_detection=D,open_score=scores[m],closed_score=pool[k].get(m,'')))
 om=min(scores,key=scores.get);fm=min(pool[k],key=pool[k].get)
 fixedplans.append(dict(layout=layout,scenario=sc,arm="weight8",routes=repr(combine(fm)),mask=fm))
 masks={'All-budget':0,'All-risk':31,'Local':lm,'Open-loop':om,'Full CLCS':fm}
 choices.append(dict(**base,**masks,J0=a,J1=b))
 tests={i:sample(i) for i in range(991000+layout%100*100,991010+layout%100*100)}
 for method,m in masks.items():
  routes,_,bl=prepare(combine(m))
  for seed,c in tests.items():
   e.DECISION_TIMES=[]
   r,_,_,_=e.simulate(pts,routes,c.copy(),'cfa_prediction',bl)
   assert r['verified']==r['tasks']==len(c) and r['max_airborne_draw']<=70+1e-7
   C,F=r['closure_min'],r['flight_min']
   arm={'All-budget':'nearby','All-risk':'scheme1','Full CLCS':'weight8'}.get(method)
   if arm:
    old=ref[k,arm,seed]
    audit.append(dict(**base,method=method,seed=seed,dC=C-float(old['closure_min']),dF=F-float(old['flight_min'])))
   out.append(dict(**base,seed=seed,method=method,mask=m,C=C,F=F,score=F+8*C,tasks=len(c)))
print('verified',len(out))
save('selected_routes',fixedplans)
save('runs',out);save('selection',choices);save('scores',details);save('draws',draws)


save('audit',audit)
print(len(audit),sum(max(abs(x['dC']),abs(x['dF']))>1e-7 for x in audit))
def avg(rows,q):return st.mean(r[q] for r in rows)
def summary(rows):
 return [{ 'method':m,**{q:avg([r for r in rows if r['method']==m],q) for q in ['C','F','score']}} for m in masks]
save('summary',summary(out))
batch=[];diff=[];paired=[]
for layout in sorted({r['layout'] for r in out}):
 subset=[r for r in out if r['layout']==layout]
 assert len(subset)==200
 batch.extend(dict(layout=layout,**r) for r in summary(subset))
save('map_summary',batch)
for m in list(masks)[:-1]:
 for q in ['C','F','score']:
  u,v=[[r[q] for r in batch if r['method']==method] for method in ('Full CLCS',m)]
  ds=[x-y for x,y in zip(u,v)]
  half=t.ppf(.975,9)*st.stdev(ds)/10**.5
  delta=st.mean(ds)
  diff.append(dict(reference=m,metric=q,full_minus_reference=delta,ci_low=delta-half,ci_high=delta+half,saving_pct=-100*delta/st.mean(v),wins=sum(x<0 for x in ds),same_plan=sum(r[m]==r['Full CLCS'] for r in choices)))
save('differences',diff)
for r in out:
 if r['method']=='Full CLCS':continue
 paired.append(dict(**{i:r[i] for i in ('layout','scenario','seed','method')},**{q:next(x[q] for x in out if x['method']=='Full CLCS' and all(x[i]==r[i] for i in ('layout','scenario','seed')))-r[q] for q in ['C','F','score']}))
save('paired_runs',paired)
