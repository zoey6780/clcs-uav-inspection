import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,math,time,statistics,random,hashlib,sys,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import supplement_20261202 as s
import patrol_order_trial_20261202 as u
ROOT=Path(__file__).resolve().parent
CAL=tuple(range(20290311,20290314));TEST=tuple(range(20290411,20290421))
LAMBDAS=(0.,.5,2.);BUDGETS=(0.,.1,.2)
def job(spec):
 layout,scenario,n,phase,smoke=spec;e=s.engine('hybrid_engine',s.PATCHED);s.setup(e,5)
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
  for h in range(5):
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
   rr=[list(r) for r in current];h=rng.randrange(5);ids=[i for r in rr[h] for i in r]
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
def phase(out,label,maps,n,smoke):
 jobs=[(l,sc,n,label,smoke) for l in maps for sc in (['base','heavy_concentrated'] if smoke else list(s.SCENARIOS))];rows=[];diag=[];trace=[];began=time.perf_counter()
 with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as pool:
  futures=[pool.submit(job,j) for j in jobs]
  for i,f in enumerate(as_completed(futures),1):
   rr,dd,tt=f.result();rows.extend(rr);diag.extend(dd);trace.extend(tt);s.save_csv(out/(label+'_samples.csv'),rows);s.save_csv(out/(label+'_planning.csv'),diag);s.save_csv(out/(label+'_search.csv'),trace);print('PROGRESS',label,i,'/',len(jobs),'rows',len(rows),'elapsed',round(time.perf_counter()-began,1),flush=True)
 return rows,diag,trace

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args();smoke=args.smoke
 out=ROOT/('hybrid12_'+('smoke_' if smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for f in [Path(__file__),ROOT/'supplement_20261202.py',ROOT/'patrol_order_trial_20261202.py',ROOT/'formal_engine_scaled.py']:(out/f.name).write_bytes(f.read_bytes())
 (out/'engine_instrumented.py').write_text(s.PATCHED)
 maps_cal=CAL[:1] if smoke else CAL;maps_test=TEST[:1] if smoke else TEST;n=2 if smoke else 10
 config={'calibration_maps':maps_cal,'test_maps':maps_test,'evaluation_samples_per_map':n,'scenarios':['base','heavy_concentrated'] if smoke else list(s.SCENARIOS),'s1_lambda':LAMBDAS,'s2_flight_budget_delta':BUDGETS,'search_proposals':8 if smoke else 60,'maximum_candidates':4 if smoke else 12,'planning_simulation_samples':2 if smoke else 4,'search_seeds':'551000+(layout%100)*100+i','calibration_evaluation_seeds':'771000+(layout%100)*100+i','test_evaluation_seeds':'991000+(layout%100)*100+i','fleet':s.FLEETS[5],'weights':[2,.5,.3,1],'prediction_window':60,'coverage_guard':True,'selection':'minimum mean calibration closure within each method family; no test-based selection','source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest(),'python':sys.version,'scipy':s.scipy.__version__,'primary_comparisons':['s1-selected vs risk/original/density','s2-selected vs risk/original/density/s1-selected','s2-selected vs proxy selection at same budget'],'intervals':'map mean paired t 95%; exploratory unadjusted'}
 (out/'manifest.json').write_text(json.dumps(config,indent=2))
 cal,cd,ct=phase(out,'calibration',maps_cal,n,smoke)
 scores={arm:statistics.mean(r['closure_min'] for r in cal if r['arm']==arm) for arm in set(r['arm'] for r in cal)}
 chosen={family:min((a for a in scores if a.startswith(family+'_')),key=lambda a:(scores[a],a)) for family in ['s1','s2']}
 frozen={'chosen':chosen,'scores':scores,'test_results_seen':False};(out/'SELECTION_FROZEN.json').write_text(json.dumps(frozen,indent=2));print('SELECTION_FROZEN',frozen,flush=True)
 test,td,tt=phase(out,'test',maps_test,n,smoke)
 means=[];contrasts=[]
 metrics=s.METRICS+['planned_first_flight']
 for sc in config['scenarios']:
  block=[r for r in test if r['scenario']==sc]
  for arm in sorted(set(r['arm'] for r in block)):
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,n=len(rr),**{m:statistics.mean(v) for m in metrics if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  a1,a2=chosen['s1'],chosen['s2'];pairs=[(a1,'risk'),(a1,'original'),(a1,'density'),(a2,'risk'),(a2,'original'),(a2,'density'),(a2,a1),(a2,a2.replace('s2_','s2proxy_'))]
  for a,b in pairs:
   left=[r for r in block if r['arm']==a];right=[r for r in block if r['arm']==b]
   for r in s.contrast(left,right,a+' minus '+b):contrasts.append(dict(scenario=sc,left_arm=a,right_arm=b,**r))
 s.save_csv(out/'test_means.csv',means);s.save_csv(out/'primary_paired_map_ci.csv',contrasts)
 key=lambda r:tuple(r[k] for k in ['phase','layout','scenario','arm','seed']);assert len(set(map(key,cal+test)))==len(cal+test)
 validation={'calibration_rows':len(cal),'test_rows':len(test),'all_completed':all(r['tasks']==r['verified'] for r in cal+test),'all_energy_feasible':all(r['max_airborne_draw']<=70+1e-7 for r in cal+test),'unique_records':True,'coverage_and_station_membership_checked':True,'s2_budget_checked':all(r['planned_flight']<=r['budget_limit']+1e-7 for r in cd+td if 'budget_limit' in r),'planning_and_test_seeds_disjoint':True,'original_source_unchanged':hashlib.sha256((ROOT/'formal_engine_scaled.py').read_bytes()).hexdigest()==config['source_sha256']}
 (out/'VALIDATION.json').write_text(json.dumps(validation,indent=2))
 text=['# Hybrid methods 1 and 2','Frozen selection: '+str(chosen),'|scenario|contrast|closure difference|CI low|CI high|','|---|---|---:|---:|---:|']
 for r in contrasts:
  if r['metric']=='closure_min':text.append('|'+ '|'.join(str(r[k]) for k in ['scenario','contrast','difference_left_minus_right','ci_low','ci_high'])+'|')
 (out/'RESULTS.md').write_text('\n'.join(text));(out/'COMPLETE.json').write_text(json.dumps(validation,indent=2))
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,out.name+'/'+f.name)
 print('COMPLETE',out,validation,flush=True)
if __name__=='__main__':main()
