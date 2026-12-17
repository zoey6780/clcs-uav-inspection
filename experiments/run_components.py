from pathlib import Path
import sys,csv,ast,statistics as st
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import supplement_20261202 as s
def rd(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,r):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def sum310(xs,start=0):
 for x in xs:start+=x
 return start
plan={(int(r['layout']),r['scenario']):ast.literal_eval(r['routes']) for r in rd(ROOT/'ablation/selected_routes.csv')}
risk={(int(r['layout']),r['scenario']):ast.literal_eval(r['routes']) for r in rd(ROOT/'ablation/scheme1_planning.csv') if r['arm']=='risk' and r['routes']}
assert len(risk)==40
e=s.engine('original_components_fixed',s.PATCHED);s.setup(e,5);e.sum=sum310
out=[]
for k,route in sorted(plan.items()):
 m,sc=k;fac,conc=s.SCENARIOS[sc];pts=e.make_points(m,conc)
 for arm,rt,mode in [('baseline',risk[k],'local'),('greedy',route,'cross_greedy_stay'),('no_forecast',route,'cfa_no_prediction'),('clcs',route,'cfa_prediction')]:
  fl=tuple(tuple(e.patrol([pts[i] for i in seq]) for seq in rr) for rr in rt)
  _,ins,_,ff=e.simulate(pts,fl,{},'no_reflight');b=e.Baseline(ins);b.flight_total=sum(f[1] for f in ff)
  for i in range(10):
   seed=991000+m%100*100+i;case=e.make_cases(pts,seed,fac);e.DECISION_TIMES=[]
   r=e.simulate(pts,fl,case,mode,b)[0];assert r['tasks']==r['verified']
   out.append(dict(layout=m,scenario=sc,arm=arm,seed=seed,C=r['closure_min'],F=r['flight_min'],cross=r['cross'],relocations=r['stay']))
save(ROOT/'original_components.csv',out)
print('original components',len(out),flush=True)
