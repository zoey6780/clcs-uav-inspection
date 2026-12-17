import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,statistics,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import scale_weight8_20261203 as a
s=a.s;ROOT=a.ROOT;MAPS=tuple(range(20291211,20291221));SCENARIOS=tuple(s.SCENARIOS)
ARMS=('conventional','original_milp','risk_full_cfa','weight8_greedy','proposed')
def profiles(layout,sc):
 created=[];original=s.engine
 def instrument(name,src):
  e=original(name,src);real=e.milp;record={'engine':name,'solver':[],'module':e};created.append(record)
  def measured(*args,**kwargs):
   begin=time.perf_counter();result=real(*args,**kwargs);gap=getattr(result,'mip_gap',None)
   record['solver'].append({'seconds':time.perf_counter()-begin,'status':int(result.status),'mip_gap':float(gap) if gap is not None else None,'columns':len(args[0])});return result
  e.milp=measured;return e
 s.engine=instrument
 try:
  _,ld=a.low.job((layout,sc,0,'fresh_validation',False))
  ns=dict(a.h.__dict__);ns.update(LAMBDAS=(.5,),BUDGETS=())
  import inspect
  exec(compile(inspect.getsource(a.h.job),'frozen_skeleton','exec'),ns);_,hd,_=ns['job']((layout,sc,0,'fresh_validation',False))
 finally:s.engine=original
 low={v['arm']:v['routes'] for v in ld if v.get('record_kind')=='routes'};high={v['arm']:v['routes'] for v in hd if v.get('record_kind')=='routes'};assert low['original']==high['original']
 perf=[]
 for r in created:
  e=r.pop('module');r['candidate_station_seconds']=list(e.CANDIDATE_TIMES);perf.append(r)
 return low['nearby'],high['s1_0.5'],high['risk'],low['original'],perf

def job(spec):
 layout,sc,en=spec;started=time.perf_counter();strict,high,risk,orig,perf=profiles(layout,sc)
 e=s.engine('fresh_eval',s.PATCHED);s.setup(e,5);factor,conc=s.SCENARIOS[sc];pts=e.make_points(layout,conc);cache={}
 def fl(seq):
  if seq not in cache:cache[seq]=e.patrol([pts[i] for i in seq])
  return cache[seq]
 def prepare(plan):
  flights=tuple(tuple(fl(seq) for seq in rr) for rr in plan);_,ins,_,ff=e.simulate(pts,flights,{},'no_reflight');base=e.Baseline(ins);base.flight_total=sum(v[1] for v in ff);return flights,base
 search_started=time.perf_counter();trace=[];pool={};seeds_plan=[661000+(layout%100)*100+i for i in range(16)]
 for mask in range(32):
  plan=tuple(high[k] if mask>>k&1 else strict[k] for k in range(5))
  if plan in pool:continue
  flights,base=prepare(plan);rr=[]
  for seed in seeds_plan:
   e.DECISION_TIMES=[];r=e.simulate(pts,flights,e.make_cases(pts,seed,factor),'cfa_prediction',base)[0];assert r['tasks']==r['verified'];rr.append(r)
  c=statistics.mean(r['closure_min'] for r in rr);f=statistics.mean(r['flight_min'] for r in rr);pool[plan]=(f+8*c,c,mask);trace.append(dict(layout=layout,scenario=sc,mask=mask,planning_closure=c,planning_flight=f,score=f+8*c))
 chosen=min(pool,key=pool.get);mask=pool[chosen][2];search_seconds=time.perf_counter()-search_started
 arms=[('conventional',risk,'local'),('original_milp',orig,'cfa_prediction'),('risk_full_cfa',risk,'cfa_prediction'),('weight8_greedy',chosen,'cross_greedy_stay'),('proposed',chosen,'cfa_prediction')];rows=[];plans=[];decisions=[];seeds_eval=[991000+(layout%100)*100+i for i in range(en)];assert not set(seeds_plan)&set(seeds_eval)
 for arm,plan,mode in arms:
  ids=[i for rr in plan for seq in rr for i in seq];assert sorted(ids)==list(range(100));assert all(pts[i].station==k and fl(seq).energy<=70+1e-7 for k,rr in enumerate(plan) for seq in rr for i in seq)
  flights,base=prepare(plan);plans.append(dict(layout=layout,scenario=sc,arm=arm,mode=mode,routes=plan,selected_mask=mask if arm in ('proposed','weight8_greedy') else None,fleet=list(e.FLEET)))
  for seed in seeds_eval:
   e.DECISION_TIMES=[];begin=time.perf_counter();r,ins,closed,_=e.simulate(pts,flights,e.make_cases(pts,seed,factor),mode,base);assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(layout=layout,scenario=sc,arm=arm,seed=seed,size=5,simulation_seconds=time.perf_counter()-begin,discovery_to_closure_min=statistics.mean(closed[i]-ins[i] for i in closed),decision_count=len(e.DECISION_TIMES));rows.append(r)
   decisions.extend(dict(layout=layout,scenario=sc,arm=arm,seed=seed,seconds=v) for v in e.DECISION_TIMES)
 timing=dict(layout=layout,scenario=sc,profile_generation_seconds=search_started-started,combination_search_seconds=search_seconds,offline_planning_seconds=search_started-started+search_seconds,total_job_seconds=time.perf_counter()-started,unique_combinations=len(pool),selected_mask=mask,milp=perf)
 return rows,plans,trace,decisions,timing

def report(out,rows,decisions):
 means=[];ci=[]
 for sc in list(SCENARIOS)+['all_equal_weight']:
  block=[r for r in rows if sc=='all_equal_weight' or r['scenario']==sc]
  for arm in ARMS:
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,n=len(rr),**{m:statistics.mean(v) for m in s.METRICS if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  for ref in ARMS[:-1]:
   left=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']=='proposed'];right=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==ref]
   ci.extend(dict(scenario=sc,**v) for v in s.contrast(left,right,'proposed minus '+ref))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 dsum=[]
 for arm in ARMS:
  d=[v['seconds']*1000 for v in decisions if v['arm']==arm]
  if d:dsum.append(dict(arm=arm,n=len(d),mean_ms=statistics.mean(d),p50_ms=float(s.np.quantile(d,.5)),p95_ms=float(s.np.quantile(d,.95)),max_ms=max(d),timing_context='eight concurrent experiment workers; not isolated latency'))
 s.save_csv(out/'decision_timing_summary.csv',dsum)

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
 out=ROOT/('fresh_validation_'+('smoke_' if args.smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 cfg={'maps':MAPS,'scenarios':SCENARIOS,'stations':5,'fleet':s.FLEETS[5],'points':100,'planning_samples':16,'evaluation_samples_per_map_scenario':10,'arms':ARMS,'workers':8,'weight8_coefficient':8,'skeleton_lambda':.5,'strict_passes':8,'CFA_weights':[2,.5,.3,1],'prediction_window':60,'coverage_guard':True,'selection':'full 32 combinations, min(flight+8*closure), tie closure then first mask','primary_comparison':'proposed vs conventional, overall equal-weight four scenarios','primary_endpoints':['closure_min','flight_min'],'secondary':'all stronger comparators and each scenario, exploratory unadjusted 95% map-level intervals','independent_unit':'map, n=10, df=9 for formal run','no_outcome_based_exclusion_or_tuning':True,'forecast_sensitivity':'not run; forecast is supplementary, no predictive-innovation claim','source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest(),'python':sys.version,'scipy':s.scipy.__version__,'new_map_precheck':'fresh_maps_precheck_20261203.json'}
 (out/'manifest.json').write_text(json.dumps(cfg,indent=2));(out/'engine_instrumented.py').write_text(s.PATCHED)
 for name in ['fresh_validation_20261203.py','fresh_maps_precheck_20261203.json','scale_weight8_20261203.py','supplement_20261202.py','strict_local_20261202.py','hybrid12_20261202.py','patrol_order_trial_20261202.py','formal_engine_scaled.py']:(out/name).write_bytes((ROOT/name).read_bytes())
 if args.smoke:
  rows,plans,trace,decisions,tm=job((20290611,'base',2));refs={int(v['seed']):v for v in a.read(ROOT/'dual_fixed_cohort_formal_20261202_231135'/'new_samples.csv') if v['arm']=='weight8' and v['layout']=='20290611' and v['scenario']=='base'}
  for r in rows:
   if r['arm']=='proposed':
    for m in ('closure_min','flight_min','verification_wait_min'):assert abs(r[m]-float(refs[r['seed']][m]))<1e-9
  (out/'SMOKE_PASS.json').write_text(json.dumps({'frozen_five_station_exact_match':True,'rows':len(rows),'no_holdout_evaluated':True}));print('SMOKE_EXACT_MATCH',flush=True);return
 assert not set(MAPS)&set(json.loads((ROOT/'fresh_maps_precheck_20261203.json').read_text())['historical_map_ids'])
 tasks=[(l,sc,10) for l in MAPS for sc in SCENARIOS];rows=[];plans=[];trace=[];decisions=[];timing=[];began=time.perf_counter()
 with ProcessPoolExecutor(max_workers=8,mp_context=get_context('spawn')) as pool:
  for i,f in enumerate(as_completed([pool.submit(job,v) for v in tasks]),1):
   rr,pp,tt,dd,tm=f.result();rows.extend(rr);plans.extend(pp);trace.extend(tt);decisions.extend(dd);timing.append(tm)
   for name,data in [('samples.csv',rows),('plans.csv',plans),('planning_pool.csv',trace),('decisions.csv',decisions)]:s.save_csv(out/name,data)
   (out/'planning_timing.json').write_text(json.dumps(timing,indent=2));print('PROGRESS',i,'/',len(tasks),'rows',len(rows),'elapsed',round(time.perf_counter()-began,1),flush=True)
 assert len(rows)==2000 and len(plans)==200 and len(timing)==40
 for arm in ARMS:
  rr=[r for r in rows if r['arm']==arm];assert len(rr)==400 and len({(r['layout'],r['scenario'],r['seed']) for r in rr})==400
 report(out,rows,decisions);valid={'rows':len(rows),'maps':10,'scenarios':4,'arms':5,'all_complete':all(r['tasks']==r['verified'] for r in rows),'energy_feasible':all(r['max_airborne_draw']<=70+1e-7 for r in rows),'source_unchanged':hashlib.sha256((ROOT/'formal_engine_scaled.py').read_bytes()).hexdigest()==cfg['source_sha256'],'no_retuning':True,'no_archive':True,'elapsed_seconds':time.perf_counter()-began}
 assert valid['all_complete'] and valid['energy_feasible'] and valid['source_unchanged'];(out/'COMPLETE.json').write_text(json.dumps(valid,indent=2));print('COMPLETE',out,valid,flush=True)
if __name__=='__main__':main()
