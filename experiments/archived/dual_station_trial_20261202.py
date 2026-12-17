import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,statistics,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import supplement_20261202 as s
import strict_local_20261202 as strict
import s1_same_cohort_20261202 as frozen_s1
ROOT=Path(__file__).resolve().parent
CAL=tuple(range(20290711,20290714));TEST=tuple(range(20290811,20290821))
POLICIES=('cap143','cap146','cap149','weight8','weight16','weight32')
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
 for arm,plan in plans.items():
  ids=[i for rr in plan for seq in rr for i in seq];assert sorted(ids)==list(range(100))
  assert all(points[i].station==h and flight(seq).energy<=70+1e-7 for h,rr in enumerate(plan) for seq in rr for i in seq)
  diag.append(dict(phase=phase,layout=layout,scenario=sc,arm=arm,routes=plan,mask=pool[plan][2] if plan in pool else None,search_seconds=time.perf_counter()-began if arm in POLICIES else None,pool_size=len(pool)))
  for raw in evaluate(plan,seeds):
   r=dict(raw);r.update(phase=phase,layout=layout,scenario=sc,arm=arm);output.append(r)
 return output,diag,trace

def phase(out,label,maps,n,smoke):
 rows=[];diag=[];trace=[];scenarios=['base','heavy_concentrated'] if smoke else list(s.SCENARIOS);jobs=[(l,sc,n,label,smoke) for l in maps for sc in scenarios];began=time.perf_counter()
 with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as pool:
  futures=[pool.submit(job,j) for j in jobs]
  for i,f in enumerate(as_completed(futures),1):
   rr,dd,tt=f.result();rows.extend(rr);diag.extend(dd);trace.extend(tt);s.save_csv(out/(label+'_samples.csv'),rows);s.save_csv(out/(label+'_planning.csv'),diag);s.save_csv(out/(label+'_pool.csv'),trace);print('PROGRESS',label,i,'/',len(jobs),'rows',len(rows),'seconds',round(time.perf_counter()-began,1),flush=True)
 return rows,diag,trace
def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args();smoke=args.smoke
 out=ROOT/('dual_station_'+('smoke_' if smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for name in [Path(__file__).name,'supplement_20261202.py','strict_local_20261202.py','s1_same_cohort_20261202.py','hybrid12_20261202.py','patrol_order_trial_20261202.py','formal_engine_scaled.py']:(out/name).write_bytes((ROOT/name).read_bytes())
 maps_cal=CAL[:1] if smoke else CAL;maps_test=TEST[:1] if smoke else TEST;n=2 if smoke else 10;scenarios=['base','heavy_concentrated'] if smoke else list(s.SCENARIOS)
 config={'calibration_maps':maps_cal,'test_maps':maps_test,'samples_per_map_scenario':n,'scenarios':scenarios,'planning_samples':2 if smoke else 16,'policies':POLICIES,'max_station_combinations':3 if smoke else 32,'s1_lambda':.5,'strict_max_passes':8,'fleet':[2,2,2,1,1],'CFA_weights':[2,.5,.3,1],'horizon':60,'coverage_guard':True,'selection':'min calibration total flight subject to mean closure <149 and mean total flight < risk; if none use minimum closure among lower-flight candidates and mark target unmet','retuning_on_test':False,'packaging':False,'primary':'frozen selected vs risk and scheme1 and strict; across equally weighted scenarios with map-level paired t CI','source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest()};(out/'manifest.json').write_text(json.dumps(config,indent=2))
 cal,cd,ct=phase(out,'calibration',maps_cal,n,smoke)
 arms=['original','strict','scheme1','risk']+list(POLICIES);scores={a:{m:statistics.mean(r[m] for r in cal if r['arm']==a) for m in ['closure_min','flight_min']} for a in arms}
 eligible=[a for a in arms if scores[a]['closure_min']<149 and scores[a]['flight_min']<scores['risk']['flight_min']]
 fallback=[a for a in arms if scores[a]['flight_min']<scores['risk']['flight_min']]
 chosen=min(eligible,key=lambda a:(scores[a]['flight_min'],scores[a]['closure_min'])) if eligible else min(fallback or arms,key=lambda a:(scores[a]['closure_min'],scores[a]['flight_min']))
 selection={'chosen':chosen,'eligible':eligible,'calibration_target_met':bool(eligible),'scores':scores,'test_results_seen':False};(out/'SELECTION_FROZEN.json').write_text(json.dumps(selection,indent=2));print('SELECTION',selection,flush=True)
 test,td,tt=phase(out,'test',maps_test,n,smoke)
 means=[];ci=[]
 for sc in scenarios+['all_equal_weight']:
  block=[r for r in test if sc=='all_equal_weight' or r['scenario']==sc]
  for a in arms:
   rr=[r for r in block if r['arm']==a];means.append(dict(scenario=sc,arm=a,**{m:statistics.mean(v) for m in s.METRICS+['planned_first_flight'] if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  for ref in ['risk','scheme1','strict','original']:
   left=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==chosen];right=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==ref]
   for d in s.contrast(left,right,'selected minus '+ref):ci.append(dict(scenario=sc,selected_actual=chosen,**d))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 assert len(cal)==len(maps_cal)*len(scenarios)*n*len(arms) and len(test)==len(maps_test)*len(scenarios)*n*len(arms)
 keys=lambda r:tuple(r[k] for k in ['layout','scenario','arm','seed']);assert len(set(map(keys,test)))==len(test)
 v={'calibration_rows':len(cal),'test_rows':len(test),'all_complete':all(r['tasks']==r['verified'] for r in cal+test),'all_energy_feasible':all(r['max_airborne_draw']<=70+1e-7 for r in cal+test),'point_coverage_and_station_membership_checked':True,'planning_and_evaluation_seeds_disjoint':True,'source_unchanged':hashlib.sha256((ROOT/'formal_engine_scaled.py').read_bytes()).hexdigest()==config['source_sha256'],'no_archive_created':True};(out/'VALIDATION.json').write_text(json.dumps(v,indent=2));(out/'COMPLETE.json').write_text(json.dumps(v,indent=2))
 print('COMPLETE',out,v,flush=True)
if __name__=='__main__':main()
