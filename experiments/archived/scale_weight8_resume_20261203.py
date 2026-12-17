import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,inspect,time,statistics,hashlib,sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import supplement_20261202 as s
import strict_local_20261202 as low
import hybrid12_20261202 as h
ROOT=Path(__file__).resolve().parent
MAPS=tuple(range(20290611,20290616));SCENARIOS=('base','heavy')
LOW_SRC=inspect.getsource(low.job).replace('s.setup(e,5)','s.setup(e,TASK_SIZE)').replace('range(100)','range(len(points))')
HIGH_SRC=inspect.getsource(h.job).replace('s.setup(e,5)','s.setup(e,TASK_SIZE)').replace('range(5)','range(TASK_SIZE)').replace('rng.randrange(5)','rng.randrange(TASK_SIZE)')
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def profiles(size,layout,sc):
 ns=dict(low.__dict__);ns['TASK_SIZE']=size;exec(compile(LOW_SRC,'scaled_strict_job.py','exec'),ns);_,ld=ns['job']((layout,sc,0,'test',False))
 ns=dict(h.__dict__);ns.update(TASK_SIZE=size,LAMBDAS=(.5,),BUDGETS=());exec(compile(HIGH_SRC,'scaled_skeleton_job.py','exec'),ns);_,hd,_=ns['job']((layout,sc,0,'test',False))
 a={r['arm']:r['routes'] for r in ld if r.get('record_kind')=='routes'};b={r['arm']:r['routes'] for r in hd if r.get('record_kind')=='routes'}
 return a['nearby'],b['s1_0.5'],b['risk']
def job(spec):
 size,layout,sc,planning_n,evaluation_n=spec;started=time.perf_counter();strict,skeleton,risk=profiles(size,layout,sc)
 e=s.engine('scaled_weight8_engine',s.PATCHED);s.setup(e,size);factor,conc=s.SCENARIOS[sc];pts=e.make_points(layout,conc);cache={}
 def fl(seq):
  if seq not in cache:cache[seq]=e.patrol([pts[i] for i in seq])
  return cache[seq]
 def prepare(plan):
  flights=tuple(tuple(fl(seq) for seq in rr) for rr in plan);_,ins,_,ff=e.simulate(pts,flights,{},'no_reflight');base=e.Baseline(ins);base.flight_total=sum(f[1] for f in ff);return flights,base
 seeds_plan=tuple(661000+(layout%100)*100+i for i in range(planning_n));best=None;trace=[];seen=set();search_started=time.perf_counter()
 for mask in range(1<<size):
  plan=tuple(skeleton[k] if (mask>>k)&1 else strict[k] for k in range(size))
  if plan in seen:continue
  seen.add(plan);flights,base=prepare(plan);closures=[];flying=[]
  for seed in seeds_plan:
   cases=e.make_cases(pts,seed,factor);e.DECISION_TIMES=[];r=e.simulate(pts,flights,cases,'cfa_prediction',base)[0];assert r['tasks']==r['verified'];closures.append(r['closure_min']);flying.append(r['flight_min'])
  c=statistics.mean(closures);f=statistics.mean(flying);score=f+8*c;trace.append(dict(size=size,layout=layout,scenario=sc,mask=mask,planning_closure=c,planning_flight=f,score=score))
  if best is None or (score,c)<best[:2]:best=(score,c,mask,plan)
  if mask%128==127:print('POOL',size,layout,sc,mask+1,'/',1<<size,'seconds',round(time.perf_counter()-search_started,1),flush=True)
 search_seconds=time.perf_counter()-search_started;_,_,mask,chosen=best
 arms=[('conventional',risk,'local'),('risk_full_cfa',risk,'cfa_prediction'),('weight8_greedy',chosen,'cross_greedy_stay'),('proposed',chosen,'cfa_prediction')]
 rows=[];plans=[];evaluation_seeds=tuple(991000+(layout%100)*100+i for i in range(evaluation_n));assert not(set(seeds_plan)&set(evaluation_seeds))
 for arm,plan,mode in arms:
  ids=[i for rr in plan for seq in rr for i in seq];assert sorted(ids)==list(range(size*20));assert all(pts[i].station==k and fl(seq).energy<=70+1e-7 for k,rr in enumerate(plan) for seq in rr for i in seq)
  flights,base=prepare(plan);plans.append(dict(size=size,layout=layout,scenario=sc,arm=arm,mode=mode,routes=plan,fleet=list(e.FLEET),planned_first_flight=base.flight_total,selected_mask=mask))
  for seed in evaluation_seeds:
   cases=e.make_cases(pts,seed,factor);e.DECISION_TIMES=[];begin=time.perf_counter();r,ins,closed,_=e.simulate(pts,flights,cases,mode,base);assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(size=size,layout=layout,scenario=sc,arm=arm,seed=seed,fleet=list(e.FLEET),simulation_seconds=time.perf_counter()-begin,discovery_to_closure_min=statistics.mean(closed[i]-ins[i] for i in closed),planned_first_flight=base.flight_total);rows.append(r)
 timing={'size':size,'layout':layout,'scenario':sc,'total_job_seconds':time.perf_counter()-started,'profile_generation_seconds':search_started-started,'combination_search_seconds':search_seconds,'unique_combinations':len(seen),'maximum_combinations':1<<size,'planning_samples':planning_n,'selected_mask':mask}
 return rows,plans,trace,timing

def restore(path):
 import ast
 data=read(path)
 for v in data:
  for k,x in list(v.items()):
   if x=='':v[k]=None;continue
   try:v[k]=ast.literal_eval(x)
   except (ValueError,SyntaxError):pass
 return data

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=8);args=p.parse_args()
 out=ROOT/'scale_weight8_formal_20261203_113432';print('RESUME',out,flush=True)
 for name in [Path(__file__).name,'supplement_20261202.py','strict_local_20261202.py','hybrid12_20261202.py','patrol_order_trial_20261202.py','formal_engine_scaled.py']:(out/name).write_bytes((ROOT/name).read_bytes())
 (out/'scaled_strict_job.py').write_text(LOW_SRC);(out/'scaled_skeleton_job.py').write_text(HIGH_SRC)
 if args.smoke:
  rr,_,_,_=job((5,20290611,'base',16,2));ref={int(r['seed']):r for r in read(ROOT/'dual_fixed_cohort_formal_20261202_231135'/'new_samples.csv') if r['arm']=='weight8' and r['layout']=='20290611' and r['scenario']=='base'}
  for r in rr:
   if r['arm']=='proposed':
    for m in ['closure_min','flight_min','verification_wait_min']:assert abs(r[m]-float(ref[r['seed']][m]))<1e-9
  print('FIVE_STATION_EXACT_MATCH',flush=True)
 sizes=(6,8,10);maps=MAPS[:1] if args.smoke else MAPS;scenarios=('base',) if args.smoke else SCENARIOS;pn=1 if args.smoke else 16;en=2 if args.smoke else 10
 config={'sizes':sizes,'maps':maps,'scenarios':scenarios,'planning_samples':pn,'evaluation_samples_per_map_scenario':en,'fleets':{str(k):s.FLEETS[k] for k in sizes},'area_km2':{str(k):20*k for k in sizes},'points':{str(k):20*k for k in sizes},'weight8_coefficient':8,'skeleton_lambda':.5,'strict_max_passes':8,'full_combination_enumeration':True,'CFA_weights':[2,.5,.3,1],'horizon':60,'coverage_guard':True,'no_retuning':True,'scope':'first scale validation, base/heavy only; no risk-concentration claim','map_count':len(maps),'model_source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest(),'packaging':False};(out/'manifest.json').write_text(json.dumps(config,indent=2))
 tasks=[(size,l,sc,pn,en) for size in sizes for l in maps for sc in scenarios];rows=restore(out/'samples.csv');plans=restore(out/'plans.csv');trace=restore(out/'planning_pool.csv');timing=restore(out/'planning_timing.csv');done={(v['size'],v['layout'],v['scenario']) for v in timing};tasks=[v for v in tasks if v[:3] not in done];began=time.perf_counter();print('KEPT',len(rows),'PENDING',len(tasks),flush=True)
 with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks)),mp_context=get_context('spawn')) as executor:
  futures=[executor.submit(job,task) for task in tasks]
  for index,f in enumerate(as_completed(futures),1):
   rr,pp,tt,tm=f.result();rows.extend(rr);plans.extend(pp);trace.extend(tt);timing.append(tm);s.save_csv(out/'samples.csv',rows);s.save_csv(out/'plans.csv',plans);s.save_csv(out/'planning_pool.csv',trace);s.save_csv(out/'planning_timing.csv',timing);print('PROGRESS',index,'/',len(tasks),'size',tm['size'],'rows',len(rows),'seconds',round(time.perf_counter()-began,1),'job_seconds',round(tm['total_job_seconds'],1),flush=True)
 means=[];ci=[]
 for size in sizes:
  for sc in list(scenarios)+['all_equal_weight']:
   block=[r for r in rows if r['size']==size and (sc=='all_equal_weight' or r['scenario']==sc)]
   for arm in ['conventional','risk_full_cfa','weight8_greedy','proposed']:
    rr=[r for r in block if r['arm']==arm];means.append(dict(size=size,scenario=sc,arm=arm,n=len(rr),**{m:statistics.mean(v) for m in s.METRICS if (v:=[r[m] for r in rr if r.get(m) is not None])}))
   for ref in ['conventional','risk_full_cfa','weight8_greedy']:
    left=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']=='proposed'];right=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==ref]
    for d in s.contrast(left,right,'proposed minus '+ref):ci.append(dict(size=size,scenario=sc,**d))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 assert len(rows)==len(sizes)*len(maps)*len(scenarios)*en*4
 for size in sizes:
  block=[r for r in rows if r['size']==size];expected={(r['layout'],r['scenario'],r['seed']) for r in block if r['arm']=='proposed'}
  for arm in ['conventional','risk_full_cfa','weight8_greedy']:assert {(r['layout'],r['scenario'],r['seed']) for r in block if r['arm']==arm}==expected
 v={'rows':len(rows),'tasks':len(sizes)*len(maps)*len(scenarios),'all_complete':all(r['tasks']==r['verified'] for r in rows),'energy_checked':all(r['max_airborne_draw']<=70+1e-7 for r in rows),'all_sizes_and_arms_matched':True,'complete_station_enumeration':True,'no_retuning':True,'source_unchanged':hashlib.sha256((ROOT/'formal_engine_scaled.py').read_bytes()).hexdigest()==config['model_source_sha256'],'no_archive_created':True};(out/'VALIDATION.json').write_text(json.dumps(v,indent=2));(out/'COMPLETE.json').write_text(json.dumps(v,indent=2));print('COMPLETE',out,v,flush=True)
if __name__=='__main__':main()
