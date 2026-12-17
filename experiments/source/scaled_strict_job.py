def job(spec):
 layout,sc,n,phase,smoke=spec;e=s.engine('strict_engine',s.PATCHED);s.setup(e,TASK_SIZE);factor,conc=s.SCENARIOS[sc];points=e.make_points(layout,conc)
 cache={}
 def fl(seq):
  if seq not in cache:cache[seq]=e.patrol([points[i] for i in seq])
  return cache[seq]
 def canon(rr):return tuple(sorted((tuple(r) for r in rr if r),key=lambda r:-sum(e.RISK_PROBABILITY[points[i].risk] for i in r)/fl(r).ready_after))
 def length(rr):return sum(fl(r).flight for r in rr)
 def value(rr,h):return u.station_cost(e,points,tuple(fl(r) for r in rr),h)
 def optimize(initial,kind):
  answer=[];stats=[]
  for h,initial_routes in enumerate(initial):
   limit=length(initial_routes);best=canon(initial_routes);val=value(best,h);attempts=0;passes=0
   near={i:set(sorted((j for j in points if j.station==h and j.id!=i),key=lambda j:math.dist(points[i].xy,j.xy))[:4][k].id for k in range(min(4,sum(p.station==h for p in points)-1))) for route in initial_routes for i in route}
   for iteration in range(2 if smoke else 8):
    winner=best;winval=val
    candidates=set()
    for a,route in enumerate(best):
     for i in range(len(route)):
      for j in range(i+1,len(route)):
       rr=list(best);rr[a]=route[:i]+route[i:j+1][::-1]+route[j+1:];candidates.add(canon(rr))
      for j in range(len(route)):
       rr=list(best);r=list(route);r.insert(j,r.pop(i));rr[a]=tuple(r);candidates.add(canon(rr))
    if kind=='nearby':
     for a,ra in enumerate(best):
      for b in range(a+1,len(best)):
       rb=best[b]
       for i,pid in enumerate(ra):
        for j,qid in enumerate(rb):
         if qid not in near[pid]:continue
         rr=list(best);x=list(ra);y=list(rb);x[i],y[j]=y[j],x[i];rr[a],rr[b]=tuple(x),tuple(y);candidates.add(canon(rr))
     for a,ra in enumerate(best):
      for i,pid in enumerate(ra):
       for b,rb in enumerate(best):
        if a==b or not any(q in near[pid] for q in rb):continue
        for j in range(len(rb)+1):
         rr=list(best);rr[a]=ra[:i]+ra[i+1:];rr[b]=rb[:j]+(pid,)+rb[j:];candidates.add(canon(rr))
    for candidate in sorted(candidates):
     attempts+=1
     if any(fl(r).energy>70+1e-7 for r in candidate) or length(candidate)>limit+1e-7:continue
     v=value(candidate,h)
     if v<winval-1e-9:winner,winval=candidate,v
    if winval>=val-1e-9:break
    best,val=winner,winval;passes+=1
   assert length(best)<=limit+1e-7
   answer.append(best);stats.append(dict(station=h,proposals=attempts,accepted_passes=passes,patrol_budget=limit,patrol_flight=length(best)))
  return tuple(answer),stats
 def unpack(pp):return tuple(tuple(tuple(i for i,_ in f.marks) for f in rr) for rr in pp)
 def pack(plan):return tuple(tuple(fl(r) for r in rr) for rr in plan)
 start=time.perf_counter();original,_=e.sortie_plan(points,'milp');milp_seconds=time.perf_counter()-start
 plans={'original':unpack(original),'density':unpack(u.reorder(e,points,original,'density'))};diag=[]
 for arm in ['intra','nearby']:
  began=time.perf_counter();plans[arm],stats=optimize(plans['original'],arm);diag.append(dict(phase=phase,layout=layout,scenario=sc,arm=arm,optimization_seconds=time.perf_counter()-began,milp_seconds=milp_seconds,station_stats=stats))
 rows=[]
 for arm,plan in plans.items():
  ids=[i for rr in plan for route in rr for i in route];assert sorted(ids)==list(range(len(points)))
  assert all(points[i].station==h and fl(route).energy<=70+1e-7 for h,rr in enumerate(plan) for route in rr for i in route)
  routes=pack(plan);_,baseline,_,flights=e.simulate(points,routes,{},'no_reflight');baseline=e.Baseline(baseline);baseline.flight_total=sum(f[1] for f in flights)
  planned=sum(length(rr) for rr in plan);assert planned<=sum(length(rr) for rr in plans['original'])+1e-7
  actual=sum(e.RISK_PROBABILITY[points[i].risk]*at for i,at in baseline.items());modeled=sum(value(rr,h) for h,rr in enumerate(plan));assert abs(actual-modeled)<1e-7
  diag.append(dict(phase=phase,layout=layout,scenario=sc,arm=arm,record_kind='routes',routes=plan,planned_flight=planned,proxy=modeled))
  for i in range(n):
   seed=(771000 if phase=='calibration' else 991000)+(layout%100)*100+i;cases=e.make_cases(points,seed,factor);e.DECISION_TIMES=[]
   r,inspected,closed,_=e.simulate(points,routes,cases,'cfa_prediction',baseline)
   assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(phase=phase,layout=layout,scenario=sc,arm=arm,seed=seed,planned_first_flight=planned,discovery_to_closure_min=statistics.mean(closed[i]-inspected[i] for i in closed));rows.append(r)
 return rows,diag
