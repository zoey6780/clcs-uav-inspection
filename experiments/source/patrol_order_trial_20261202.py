import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,math,time,statistics,hashlib,sys,zipfile,heapq
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import supplement_20261202 as s
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
CAL=tuple(range(20290111,20290114));TEST=tuple(range(20290211,20290221))
VARIANTS=('original','density','scheduled_local')
def station_cost(e,points,routes,station):
 ready=[(0.,k) for k in range(e.FLEET[station])];heapq.heapify(ready);value=0.
 for fl in routes:
  at,k=heapq.heappop(ready);begin=e.start_at(at,fl.flight)
  value+=sum(e.RISK_PROBABILITY[points[pid].risk]*(begin+mark) for pid,mark in fl.marks)
  heapq.heappush(ready,(begin+fl.ready_after,k))
 return value

def reorder(e,points,plans,method):
 if method=='original':return plans
 answer=[]
 for station,routes in enumerate(plans):
  weight=lambda fl:sum(e.RISK_PROBABILITY[points[p].risk] for p,_ in fl.marks)
  density=tuple(sorted(routes,key=lambda f:-weight(f)/f.ready_after))
  if method=='density':answer.append(density);continue
  cost=lambda order:station_cost(e,points,order,station)
  best=min([tuple(routes),density],key=cost);best_value=cost(best)
  for iteration in range(30):
   improved=best;value=best_value
   for i in range(len(best)):
    for j in range(len(best)):
     if i==j:continue
     candidate=list(best);candidate.insert(j,candidate.pop(i));candidate=tuple(candidate);v=cost(candidate)
     if v<value-1e-9:improved,value=candidate,v
   if value>=best_value-1e-9:break
   best,best_value=improved,value
  assert best_value<=cost(routes)+1e-7
  assert sorted(tuple(p for p,_ in f.marks) for f in best)==sorted(tuple(p for p,_ in f.marks) for f in routes)
  answer.append(best)
 return tuple(answer)

def job(spec):
 layout,scenario,n,phase=spec
 e=s.engine('order_engine',s.PATCHED);s.setup(e,5);factor,concentrated=s.SCENARIOS[scenario]
 points=e.make_points(layout,concentrated);start=time.perf_counter();original,_=e.sortie_plan(points,'milp');milp_time=time.perf_counter()-start
 plans={};times={};diagnostics=[]
 for arm in VARIANTS:
  start=time.perf_counter();plans[arm]=reorder(e,points,original,arm);times[arm]=time.perf_counter()-start
  _,inspected,_,_=e.simulate(points,plans[arm],{},'no_reflight')
  actual=sum(e.RISK_PROBABILITY[points[p].risk]*at for p,at in inspected.items())
  modeled=sum(station_cost(e,points,r,h) for h,r in enumerate(plans[arm]))
  assert abs(actual-modeled)<1e-7,(actual,modeled)
  diagnostics.append(dict(phase=phase,layout=layout,scenario=scenario,arm=arm,static_weighted_discovery=actual,reorder_seconds=times[arm],milp_generation_seconds=milp_time))
 if phase=='test':
  for arm,method in [('risk','risk'),('nearest','nearest')]:
   start=time.perf_counter();plans[arm],_=e.sortie_plan(points,method);times[arm]=time.perf_counter()-start
 rows=[]
 for arm,routes in plans.items():
  _,inspected,_,flights=e.simulate(points,routes,{},'no_reflight');baseline=e.Baseline(inspected);baseline.flight_total=sum(f[1] for f in flights)
  for i in range(n):
   seed=(771000 if phase=='calibration' else 991000)+(layout-(CAL[0] if phase=='calibration' else TEST[0]))*100+i
   cases=e.make_cases(points,seed,factor);e.DECISION_TIMES=[]
   start=time.perf_counter();r,inspected,closed,_=e.simulate(points,routes,cases,'cfa_prediction',baseline)
   assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(phase=phase,layout=layout,scenario=scenario,arm=arm,seed=seed,size=5,method=arm,simulation_seconds=time.perf_counter()-start,discovery_to_closure_min=statistics.mean(closed[p]-inspected[p] for p in closed),reorder_seconds=times[arm])
   rows.append(r)
 return rows,diagnostics
def phase(out,label,maps,n,workers,scenarios):
 rows=[];diag=[];jobs=[(layout,sc,n,label) for layout in maps for sc in scenarios]
 with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
  futures=[pool.submit(job,j) for j in jobs]
  for i,f in enumerate(as_completed(futures),1):
   rr,dd=f.result();rows.extend(rr);diag.extend(dd);s.save_csv(out/(label+'_samples.csv'),rows);print('PROGRESS',label,i,'/',len(jobs),flush=True)
 s.save_csv(out/(label+'_diagnostics.csv'),diag);return rows,diag

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
 out=ROOT/('patrol_order_trial_'+('smoke_' if args.smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for src,target in [(Path(__file__),'runner.py'),(ROOT/'supplement_20261202.py','supplement_20261202.py'),(ROOT/'formal_engine_scaled.py','formal_engine_scaled.py')]: (out/target).write_bytes(src.read_bytes())
 scenarios=['base','heavy_concentrated'] if args.smoke else list(s.SCENARIOS)
 maps_cal=CAL[:1] if args.smoke else CAL;maps_test=TEST[:1] if args.smoke else TEST;n=2 if args.smoke else 10
 manifest={'calibration_maps':maps_cal,'test_maps':maps_test,'samples_per_map':n,'scenarios':scenarios,'fleet':[2,2,2,1,1],'weights':[2,.5,.3,1],'horizon':60,'variants':VARIANTS,'selection':'minimum mean calibration closure across scenarios; original retained on exact ties','primary_contrasts':['selected minus original','selected minus risk'],'coverage_guard':'retain one drone at station with unfinished patrol queue','local_search':'best insertion; max30 passes per station; static expected discovery objective with actual fleet and charging','test_plan_frozen_before_calibration':True,'source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest(),'python':sys.version,'scipy':s.scipy.__version__}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
 cal,cd=phase(out,'calibration',maps_cal,n,4,scenarios)
 scores={a:statistics.mean(r['closure_min'] for r in cal if r['arm']==a) for a in VARIANTS};chosen=min(VARIANTS,key=lambda a:scores[a]);selection={'chosen':chosen,'calibration_scores':scores,'test_results_seen':False}
 (out/'SELECTION_FROZEN.json').write_text(json.dumps(selection,indent=2));print('FROZEN_SELECTION',selection,flush=True)
 test,td=phase(out,'test',maps_test,n,4,scenarios)
 means=[];contrasts=[]
 for sc in scenarios:
  block=[r for r in test if r['scenario']==sc]
  for arm in list(VARIANTS)+['risk','nearest']:
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,n=len(rr),**{m:statistics.mean(v) for m in s.METRICS if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  for idx,(a,b) in enumerate([('density','original'),('scheduled_local','original'),('scheduled_local','risk'),('original','risk'),(chosen,'original'),(chosen,'risk')]):
   label=('selected' if idx>=4 else a)+' minus '+b
   contrasts.extend(dict(scenario=sc,left_arm=a,right_arm=b,**r) for r in s.contrast([r for r in block if r['arm']==a],[r for r in block if r['arm']==b],label))
 s.save_csv(out/'test_means.csv',means);s.save_csv(out/'paired_map_ci.csv',contrasts)
 expected_cal=len(maps_cal)*len(scenarios)*n*3;expected_test=len(maps_test)*len(scenarios)*n*5
 assert len(cal)==expected_cal and len(test)==expected_test
 key=lambda r:tuple(r[k] for k in ('layout','scenario','arm','seed'))
 assert len(set(map(key,test)))==len(test)
 for ds in [cd,td]:
  for layout in set(r['layout'] for r in ds):
   for sc in scenarios:
    values={r['arm']:r['static_weighted_discovery'] for r in ds if r['layout']==layout and r['scenario']==sc}
    assert values['scheduled_local']<=values['original']+1e-7
 validation={'calibration_rows':len(cal),'test_rows':len(test),'all_completed':all(r['tasks']==r['verified'] for r in cal+test),'all_energy_feasible':all(r['max_airborne_draw']<=70+1e-7 for r in cal+test),'local_order_static_objective_never_worse':True,'modeled_start_times_match_simulated_discovery':True,'original_source_unchanged':hashlib.sha256((ROOT/'formal_engine_scaled.py').read_bytes()).hexdigest()==manifest['source_sha256']}
 (out/'VALIDATION.json').write_text(json.dumps(validation,indent=2))
 text=['# Patrol order trial','Frozen selection: '+chosen,'Primary: selected minus original and selected minus risk. Negative means faster. Map-level unadjusted t intervals; exploratory.','|scenario|contrast|closure difference|min CI|max CI|','|---|---|---:|---:|---:|']
 for r in contrasts:
  if r['metric']=='closure_min':text.append('|'+ '|'.join(str(r[k]) for k in ['scenario','contrast','difference_left_minus_right','ci_low','ci_high'])+'|')
 (out/'RESULTS.md').write_text('\n'.join(text));(out/'COMPLETE.json').write_text(json.dumps(validation,indent=2))
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,out.name+'/'+f.name)
 print('COMPLETE',out,validation,flush=True)
if __name__=='__main__':main()
