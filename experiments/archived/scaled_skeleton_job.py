def job(spec):
 layout,scenario,n,phase,smoke=spec;e=s.engine('hybrid_engine',s.PATCHED);s.setup(e,TASK_SIZE)
 factor,conc=s.SCENARIOS[scenario];points=e.make_points(layout,conc);cache={}
 def flight(ids):
  if ids not in cache:cache[ids]=e.patrol([points[i] for i in ids])
  return cache[ids]
 def canonical(routes):
  return tuple(sorted((tuple(r) for r in routes if r),key=lambda r:-sum(e.RISK_PROBABILITY[points[i].risk] for i in r)/flight(r).ready_after))
 def station_value(routes,h):return u.station_cost(e,points,tuple(flight(r) for r in routes),h)
 def plan_flight(plan):return sum(flight(r).flight for rr in plan for r in rr)
 def proxy(plan):return sum(station_value(rr,h) for h,rr in enumerate(plan))
 def unpack(plans):return tuple(tuple(tuple(i for i,_ in fl.marks) for fl in rr) for rr in plans)
 def pack(plan):return tuple(tuple(flight(r) for r in rr) for rr in plan)
 def insert(routes,pid,h,lam=0.):
  best=None
  for ri in range(len(routes)+1):
   route=routes[ri] if ri<len(routes) else ()
   for pos in range(len(route)+1):
    changed=route[:pos]+(pid,)+route[pos:]
    if flight(changed).energy>70+1e-7:continue
    rr=list(routes)
    if ri<len(rr):rr[ri]=changed
    else:rr.append(changed)
    rr=canonical(rr);value=station_value(rr,h)+lam*sum(flight(r).flight for r in rr)
    if best is None or value<best[0]:best=(value,rr)
  assert best is not None
  return best[1]
 def skeleton(lam):
  plan=[]
  for h in range(TASK_SIZE):
   high=[p.id for p in points if p.station==h and p.risk==3];routes=[]
   while high:
    route=();where=e.STATIONS[h]
    while True:
     feasible=[i for i in high if flight(route+(i,)).energy<=70+1e-7]
     if not feasible:break
     pid=min(feasible,key=lambda i:math.dist(where,points[i].xy));route+=(pid,);high.remove(pid);where=points[pid].xy
    assert route;routes.append(route)
   routes=canonical(routes)
   for pid in sorted((p.id for p in points if p.station==h and p.risk!=3),key=lambda i:(-points[i].risk,i)):routes=insert(routes,pid,h,lam)
   plan.append(routes)
  return tuple(plan)
 start=time.perf_counter();orig,_=e.sortie_plan(points,'milp');risk,_=e.sortie_plan(points,'risk');density=u.reorder(e,points,orig,'density')
 plans={'original':unpack(orig),'density':unpack(density),'risk':unpack(risk)};diag=[];trace=[]
 for lam in LAMBDAS:
  began=time.perf_counter();arm='s1_'+str(lam);plans[arm]=skeleton(lam);diag.append(dict(phase=phase,layout=layout,scenario=scenario,arm=arm,planning_seconds=time.perf_counter()-began,planned_flight=plan_flight(plans[arm]),proxy=proxy(plans[arm])))
 def evaluate(plan,seeds):
  routes=pack(plan);_,ins,_,fl=e.simulate(points,routes,{},'no_reflight');baseline=e.Baseline(ins);baseline.flight_total=sum(x[1] for x in fl);rows=[]
  for seed in seeds:
   cases=e.make_cases(points,seed,factor);e.DECISION_TIMES=[];r,ins,closed,_=e.simulate(points,routes,cases,'cfa_prediction',baseline)
   assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r['discovery_to_closure_min']=statistics.mean(closed[i]-ins[i] for i in closed);r['seed']=seed;rows.append(r)
  return rows
 seeds_search=tuple(551000+(layout%100)*100+i for i in range(2 if smoke else 4))
 for delta in BUDGETS:
  began=time.perf_counter();limit=plan_flight(plans['original'])*(1+delta)
  pool={p:proxy(p) for p in plans.values() if plan_flight(p)<=limit+1e-7}
  rng=random.Random(layout+int(delta*1000));current=min(pool,key=pool.get)
  for step in range(8 if smoke else 60):
   rr=[list(r) for r in current];h=rng.randrange(TASK_SIZE);ids=[i for r in rr[h] for i in r]
   removed=rng.sample(ids,min(len(ids),rng.randint(1,4)));routes=tuple(tuple(i for i in r if i not in removed) for r in rr[h]);routes=tuple(r for r in routes if r)
   for pid in sorted(removed,key=lambda i:-points[i].risk):routes=insert(routes,pid,h)
   proposal=list(current);proposal[h]=routes;proposal=tuple(proposal)
   if plan_flight(proposal)<=limit+1e-7:
    value=proxy(proposal);pool[proposal]=value
    if value<proxy(current) or rng.random()<.12:current=proposal
   if step%10==9:current=rng.choice(list(pool))
  candidates=sorted(pool,key=pool.get)[:(4 if smoke else 12)]
  if plans['original'] not in candidates:candidates[-1]=plans['original']
  scores=[]
  for index,candidate in enumerate(candidates):
   rows=evaluate(candidate,seeds_search);score=statistics.mean(r['closure_min'] for r in rows);scores.append(score);trace.append(dict(phase=phase,layout=layout,scenario=scenario,budget_delta=delta,candidate=index,search_closure=score,proxy=pool[candidate],planned_flight=plan_flight(candidate),budget_limit=limit))
  full=candidates[min(range(len(scores)),key=lambda i:scores[i])];surrogate=min(candidates,key=proxy)
  for kind,plan in [('s2',full),('s2proxy',surrogate)]:
   arm=kind+'_'+str(delta);plans[arm]=plan;diag.append(dict(phase=phase,layout=layout,scenario=scenario,arm=arm,planning_seconds=time.perf_counter()-began,planned_flight=plan_flight(plan),budget_limit=limit,proxy=proxy(plan),candidate_count=len(candidates)))
 result=[];base_seed=771000 if phase=='calibration' else 991000
 for arm,plan in plans.items():
  ids=[i for rr in plan for route in rr for i in route];assert sorted(ids)==list(range(len(points)))
  assert all(points[i].station==h and flight(route).energy<=70+1e-7 for h,rr in enumerate(plan) for route in rr for i in route)
  diag.append(dict(phase=phase,layout=layout,scenario=scenario,arm=arm,record_kind='routes',routes=plan))
  seeds=tuple(base_seed+(layout%100)*100+i for i in range(n));assert not(set(seeds)&set(seeds_search))
  for r in evaluate(plan,seeds):
   r.update(phase=phase,layout=layout,scenario=scenario,arm=arm,planned_first_flight=plan_flight(plan));result.append(r)
 return result,diag,trace
