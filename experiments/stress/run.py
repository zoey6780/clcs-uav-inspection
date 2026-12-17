import os,csv,ast,math,statistics as st,random
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import supplement_20261202 as s
from dataclasses import replace
from collections import Counter
def save(n,rows):
 with open(n+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(n):
 with open(n+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
# Log aircraft availability and implement a report gate only in the burst scenario.
src=s.PATCHED
for a,b in [
 ('        flights.append((now,fl.flight,tag,src,fl.dest,fl.energy))',"""        trace_rows.append((now,k,src,fl.dest,d.ready,tag,fl.marks[0][0]))
        flights.append((now,fl.flight,tag,src,fl.dest,fl.energy))"""),
 ('                inspected[pid]=when',"""                inspected[pid]=when
                if gate and pid in cases:
                    sev,dur,h=cases[pid]
                    cases[pid]=(sev,math.ceil((when+dur)/gate)*gate-when,h)""")]:
 assert src.count(a)==1
 src=src.replace(a,b)
e=s.engine('stress_engine',src);e.math=math
def sum310(values,start=0):
 for x in values:start+=x
 return start
e.sum=sum310
plans={int(r['layout']):ast.literal_eval(r['routes']) for r in read('new_planning') if r['scenario']=='heavy' and r['arm']=='weight8'}
assert len(plans)==10
def draw(pts,seed,scenario):
 rng=random.Random(seed);cases={}
 for p in pts:
  u=rng.random();sev=rng.random()<.3
  dur=rng.lognormvariate(math.log(180 if sev else 75),.4 if sev else .35)
  h=rng.uniform(3,4)
  prob=e.RISK_PROBABILITY[p.risk]*(2.5 if scenario=='high' else 1.6)
  if scenario=='spatial':prob*=.30 if p.station<3 else 2.05
  assert 0<=prob<=1
  if u<prob:cases[p.id]=(sev,dur,h)
 return cases
# Integrate station minutes while a local request awaits dispatch and no local UAV is ready.
def shortage(tasks):
 events=[]
 for x in tasks:
  events.extend([(x['release'],0,x['station'],1),(x['departure'],0,x['station'],-1)])
 for now,k,src,dst,ready,tag,pid in e.trace_rows:
  events.extend([(now,1,src,-1),(ready,1,dst,1)])
 state=[[0]*5,list(e.FLEET)];prev=0;area=0
 for tm,idx,h,delta in sorted(events):
  area+=(e.operating(tm)-e.operating(prev))*sum(q>0 and n==0 for q,n in zip(*state))
  state[idx][h]+=delta;prev=tm
 assert not any(state[0]) and sum(state[1])==sum(e.FLEET)
 return area
runs=[];tasks=[];draws=[]
for scenario in ['reference','high','few','spatial','tight','continuous','burst']:
 s.setup(e,5);e.CAPACITY=2 if scenario=='tight' else 3
 if scenario=='few':e.FLEET=(1,)*5
 e.gate=60 if scenario=='burst' else 0
 batches=2 if scenario=='continuous' else 1
 for layout,route in sorted(plans.items()):
  original=e.make_points(layout,False)
  pts=[replace(p,id=100*b+p.id) for b in range(batches) for p in original]
  routes=tuple(tuple(e.patrol([pts[100*b+i] for i in seq]) for b in range(batches) for seq in rr) for rr in route)
  for rep in range(10):
   seed=991000+(layout%100)*100+rep
   cases=draw(pts,seed,scenario)
   if scenario!='spatial':
    assert {i:v for i,v in cases.items() if i<100}==e.make_cases(original,seed,2.5 if scenario=='high' else 1.6)
   key=dict(scenario=scenario,layout=layout,seed=seed)
   for i,(sev,dur,h) in cases.items():draws.append(dict(**key,point=i,severe=sev,rectification=dur,service=h))
   for on in [0,1]:
    ident=dict(**key,forecast=on);e.trace_rows=[];e.DECISION_TIMES=[];c=cases.copy()
    r,ins,closed,fl=e.simulate(pts,routes,c,'cfa_prediction' if on else 'cfa_no_prediction')
    assert len(ins)==len(pts) and len(closed)==len(cases)>0 and r['max_airborne_draw']<=70+1e-7
    dep={pid:tm for tm,k,src,dst,ready,tag,pid in e.trace_rows if tag=='verify'}
    rows=[]
    for i in cases:
     release=ins[i]+c[i][1];resp=closed[i]-release;wait=dep[i]-release
     assert wait>=-1e-7 and resp>=wait and (not e.gate or abs(release/60-round(release/60))<1e-8)
     rows.append(dict(**ident,point=i,batch=i//100+1,station=pts[i].station,detection=ins[i],release=release,departure=dep[i],close=closed[i],wait=wait,response=resp,late=int(e.operating(closed[i])-e.operating(release)>(60 if c[i][0] else 120))))
    tasks.extend(rows);C=r['closure_min'];F=r['flight_min'];responses=[x['response'] for x in rows]
    assert abs(C-st.mean(x['close'] for x in rows))<1e-7
    runs.append(dict(**ident,n=len(rows),wait=st.mean(x['wait'] for x in rows),response=st.mean(responses),p95=st.quantiles(responses,n=100,method='inclusive')[94],late_pct=100*st.mean(x['late'] for x in rows),shortage=shortage(rows),cross=r['cross'],relocations=r['stay'],C=C,F=F,score=F+8*C,peak=max(Counter(round(x['release'],6) for x in rows).values())))
 print(scenario,len(runs),flush=True)
save('runs',runs);save('tasks',tasks);save('draws',draws)

