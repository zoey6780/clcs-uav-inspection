import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,math,time,statistics,hashlib,sys,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import supplement_20261202 as s
import patrol_order_trial_20261202 as u
ROOT=Path(__file__).resolve().parent
CAL=tuple(range(20290511,20290514));TEST=tuple(range(20290611,20290621))
ARMS=('original','density','intra','nearby')
def job(spec):
 layout,sc,n,phase,smoke=spec;e=s.engine('strict_engine',s.PATCHED);s.setup(e,5);factor,conc=s.SCENARIOS[sc];points=e.make_points(layout,conc)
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
  ids=[i for rr in plan for route in rr for i in route];assert sorted(ids)==list(range(100))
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
def phase(out,label,maps,n,smoke):
 rows=[];diag=[];scenarios=['base','heavy_concentrated'] if smoke else list(s.SCENARIOS);jobs=[(l,sc,n,label,smoke) for l in maps for sc in scenarios];began=time.perf_counter()
 with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as pool:
  futures=[pool.submit(job,j) for j in jobs]
  for i,f in enumerate(as_completed(futures),1):
   rr,dd=f.result();rows.extend(rr);diag.extend(dd);s.save_csv(out/(label+'_samples.csv'),rows);s.save_csv(out/(label+'_planning.csv'),diag);print('PROGRESS',label,i,'/',len(jobs),'rows',len(rows),'seconds',round(time.perf_counter()-began,1),flush=True)
 return rows,diag

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args();smoke=args.smoke
 out=ROOT/('strict_local_'+('smoke_' if smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for f in [Path(__file__),ROOT/'supplement_20261202.py',ROOT/'patrol_order_trial_20261202.py',ROOT/'formal_engine_scaled.py']:(out/f.name).write_bytes(f.read_bytes())
 (out/'engine_instrumented.py').write_text(s.PATCHED)
 maps_cal=CAL[:1] if smoke else CAL;maps_test=TEST[:1] if smoke else TEST;n=2 if smoke else 10;scenarios=['base','heavy_concentrated'] if smoke else list(s.SCENARIOS)
 manifest={'calibration_maps':maps_cal,'test_maps':maps_test,'samples_per_map':n,'scenarios':scenarios,'arms':ARMS,'fleet':[2,2,2,1,1],'weights':[2,.5,.3,1],'prediction_window':60,'coverage_guard':True,'station_patrol_flight_budget':'at most original MILP for every station/map/scenario','maximum_search_passes':2 if smoke else 8,'cross_sortie_neighbor_count':4,'selection':'minimum calibration mean closure among original and candidates with calibration mean total flight <= original','primary':'frozen selected versus original; cross-scenario map-mean closure and total flight','secondary':'each arm/scenario vs original, density','intervals':'unadjusted paired map-mean t 95%, exploratory','source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest(),'python':sys.version,'scipy':s.scipy.__version__}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
 cal,cd=phase(out,'calibration',maps_cal,n,smoke)
 scores={arm:{m:statistics.mean(r[m] for r in cal if r['arm']==arm) for m in ['closure_min','flight_min']} for arm in ARMS}
 eligible=[arm for arm in ARMS if scores[arm]['flight_min']<=scores['original']['flight_min']+1e-9];chosen=min(eligible,key=lambda a:(scores[a]['closure_min'],ARMS.index(a)))
 frozen={'chosen':chosen,'eligible':eligible,'calibration_scores':scores,'test_results_seen':False};(out/'SELECTION_FROZEN.json').write_text(json.dumps(frozen,indent=2));print('SELECTION',frozen,flush=True)
 test,td=phase(out,'test',maps_test,n,smoke)
 means=[];ci=[]
 for sc in scenarios+['all_equal_weight']:
  block=[r for r in test if sc=='all_equal_weight' or r['scenario']==sc]
  for arm in ARMS:
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,**{m:statistics.mean(v) for m in s.METRICS+['planned_first_flight'] if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  for arm in ['density','intra','nearby','selected']:
   actual=chosen if arm=='selected' else arm
   for ref in ['original','density']:
    left=[dict(r,seed=str(r['scenario'])+'_'+str(r['seed'])) for r in block if r['arm']==actual];right=[dict(r,seed=str(r['scenario'])+'_'+str(r['seed'])) for r in block if r['arm']==ref]
    for d in s.contrast(left,right,arm+' minus '+ref):ci.append(dict(scenario=sc,left_actual=actual,right_actual=ref,**d))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 assert len(cal)==len(maps_cal)*len(scenarios)*n*4 and len(test)==len(maps_test)*len(scenarios)*n*4
 key=lambda r:tuple(r[k] for k in ['layout','scenario','arm','seed']);assert len(set(map(key,test)))==len(test)
 v={'calibration_rows':len(cal),'test_rows':len(test),'all_tasks_completed':all(r['tasks']==r['verified'] for r in cal+test),'all_energy_feasible':all(r['max_airborne_draw']<=70+1e-7 for r in cal+test),'station_patrol_budgets_checked':True,'point_coverage_and_station_membership_checked':True,'static_objective_matches_simulation':True,'selected_calibration_total_flight_nonincreasing':scores[chosen]['flight_min']<=scores['original']['flight_min']+1e-9,'original_source_unchanged':hashlib.sha256((ROOT/'formal_engine_scaled.py').read_bytes()).hexdigest()==manifest['source_sha256']}
 (out/'VALIDATION.json').write_text(json.dumps(v,indent=2));(out/'COMPLETE.json').write_text(json.dumps(v,indent=2))
 text=['# Strict-budget local route optimization','Frozen selection: '+chosen,'|scenario|contrast|metric|difference|CI low|CI high|','|---|---|---|---:|---:|---:|']
 for d in ci:
  if d['contrast']=='selected minus original' and d['metric'] in ['closure_min','flight_min']:text.append('|'+ '|'.join(str(d[k]) for k in ['scenario','contrast','metric','difference_left_minus_right','ci_low','ci_high'])+'|')
 (out/'RESULTS.md').write_text('\n'.join(text))
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,out.name+'/'+f.name)
 print('COMPLETE',out,v,flush=True)
if __name__=='__main__':main()
