def job(spec):
 layout,sc,n,phase,smoke=spec
 _,sd,_=frozen_s1.run((layout,sc,0,phase,True));_,ld=strict.job((layout,sc,0,phase,False))
 skeleton={r['arm']:r['routes'] for r in sd if r.get('record_kind')=='routes'}
 low={r['arm']:r['routes'] for r in ld if r.get('record_kind')=='routes'}
 plans={'original':skeleton['original'],'strict':low['nearby'],'scheme1':skeleton['s1_0.5'],'risk':skeleton['risk']}
 e=s.engine('dual_engine',s.PATCHED);s.setup(e,5);factor,conc=s.SCENARIOS[sc];points=e.make_points(layout,conc);cache={}
 def flight(seq):
  if seq not in cache:cache[seq]=e.patrol([points[i] for i in seq])
  return cache[seq]
 evalcache={}
 def evaluate(plan,seeds):
  key=(plan,tuple(seeds))
  if key in evalcache:return evalcache[key]
  routes=tuple(tuple(flight(seq) for seq in rr) for rr in plan);_,base,_,fl=e.simulate(points,routes,{},'no_reflight');base=e.Baseline(base);base.flight_total=sum(f[1] for f in fl);rows=[]
  for seed in seeds:
   cases=e.make_cases(points,seed,factor);e.DECISION_TIMES=[];r,ins,closed,_=e.simulate(points,routes,cases,'cfa_prediction',base)
   assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(seed=seed,planned_first_flight=base.flight_total,discovery_to_closure_min=statistics.mean(closed[i]-ins[i] for i in closed));rows.append(r)
  evalcache[key]=rows;return rows
 planning_seeds=tuple(661000+(layout%100)*100+i for i in range(2 if smoke else 16));pool={};trace=[];began=time.perf_counter()
 masks=[0,10,31] if smoke else range(32)
 for mask in masks:
  plan=tuple(plans['scheme1'][h] if (mask>>h)&1 else plans['strict'][h] for h in range(5))
  if plan in pool:continue
  rows=evaluate(plan,planning_seeds);c=statistics.mean(r['closure_min'] for r in rows);f=statistics.mean(r['flight_min'] for r in rows);pool[plan]=(c,f,mask);trace.append(dict(phase=phase,layout=layout,scenario=sc,mask=mask,planning_closure=c,planning_total_flight=f))
 chosen={}
 for policy in POLICIES:
  if policy.startswith('cap'):
   threshold=int(policy[3:]);eligible=[p for p,v in pool.items() if v[0]<threshold]
   plan=min(eligible,key=lambda p:(pool[p][1],pool[p][0])) if eligible else min(pool,key=lambda p:(pool[p][0],pool[p][1]))
  else:
   weight=int(policy[6:]);plan=min(pool,key=lambda p:(pool[p][1]+weight*pool[p][0],pool[p][0]))
  chosen[policy]=plan
 plans.update(chosen);diag=[];output=[]
 seeds=tuple((771000 if phase=='calibration' else 991000)+(layout%100)*100+i for i in range(n));assert not(set(seeds)&set(planning_seeds))
 for arm,plan in ((a,plans[a]) for a in ('weight8','cap143')):
  ids=[i for rr in plan for seq in rr for i in seq];assert sorted(ids)==list(range(100))
  assert all(points[i].station==h and flight(seq).energy<=70+1e-7 for h,rr in enumerate(plan) for seq in rr for i in seq)
  diag.append(dict(phase=phase,layout=layout,scenario=sc,arm=arm,routes=plan,mask=pool[plan][2] if plan in pool else None,search_seconds=time.perf_counter()-began if arm in POLICIES else None,pool_size=len(pool)))
  for raw in evaluate(plan,seeds):
   r=dict(raw);r.update(phase=phase,layout=layout,scenario=sc,arm=arm);output.append(r)
 return output,diag,trace
