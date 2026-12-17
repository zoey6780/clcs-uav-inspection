import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json,statistics,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import supplement_20261202 as s
ROOT=Path(__file__).resolve().parent
def read(path):
 with path.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def job(spec):
 layout,sc,plan,refs=spec;e=s.engine('conventional_engine',s.PATCHED);s.setup(e,5);factor,conc=s.SCENARIOS[sc];pts=e.make_points(layout,conc);routes=tuple(tuple(e.patrol([pts[i] for i in seq]) for seq in rr) for rr in plan)
 _,ins,_,fl=e.simulate(pts,routes,{},'no_reflight');base=e.Baseline(ins);base.flight_total=sum(f[1] for f in fl);rows=[];replays=0
 for raw in refs:
  seed=int(raw['seed']);cases=e.make_cases(pts,seed,factor);e.DECISION_TIMES=[];replay=e.simulate(pts,routes,cases,'cfa_prediction',base)[0]
  for m in ['closure_min','flight_min','verification_wait_min']:assert abs(replay[m]-float(raw[m]))<1e-9
  replays+=1;e.DECISION_TIMES=[];r,ins,closed,_=e.simulate(pts,routes,cases,'local',base)
  assert r['tasks']==int(float(raw['tasks'])) and r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
  r.update(layout=layout,scenario=sc,seed=seed,arm='conventional',patrol='risk',dispatch='local',planned_first_flight=base.flight_total,discovery_to_closure_min=statistics.mean(closed[i]-ins[i] for i in closed));rows.append(r)
 return rows,replays

def main():
 source=(ROOT/'formal.py').read_text();definition="('conventional',legacy,'risk','local',DEFAULT)";assert definition in source
 out=ROOT/('conventional_baseline_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for name in [Path(__file__).name,'formal.py','supplement_20261202.py','formal_engine_scaled.py']:(out/name).write_bytes((ROOT/name).read_bytes())
 refs=read(ROOT/'s1_same_cohort_20261202_224248'/'frozen_risk_samples.csv');plans={(r['layout'],r['scenario']):r['routes'] for r in json.loads((ROOT/'risk_vs_strict_formal_20261202_223334'/'risk_plans.json').read_text())};groups={}
 for r in refs:groups.setdefault((int(r['layout']),r['scenario']),[]).append(r)
 config={'definition_from_original_formal_py':definition,'baseline':'balanced fleet + high-risk-first patrol + local-only reflight','fleet':[2,2,2,1,1],'fixed_maps':sorted(set(k[0] for k in groups)),'scenarios':list(s.SCENARIOS),'samples_per_map_scenario':10,'no_retuning':True,'packaging':False};(out/'manifest.json').write_text(json.dumps(config,indent=2))
 rows=[];replays=0
 with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as pool:
  futures=[pool.submit(job,(l,sc,plans[l,sc],rr)) for (l,sc),rr in sorted(groups.items())]
  for i,f in enumerate(as_completed(futures),1):
   rr,n=f.result();rows.extend(rr);replays+=n;s.save_csv(out/'conventional_samples.csv',rows);print('PROGRESS',i,'/',len(groups),flush=True)
 full=[]
 for raw in read(ROOT/'dual_fixed_cohort_formal_20261202_231135'/'new_samples.csv'):
  if raw['arm']!='weight8':continue
  r=dict(raw)
  for k in r:
   if k not in ['phase','scenario','arm']:
    if not r[k]:r[k]=None
    else:
     try:r[k]=float(r[k])
     except ValueError:pass
  r['layout']=int(r['layout']);r['seed']=int(r['seed']);r['arm']='proposed';full.append(r)
 s.save_csv(out/'frozen_proposed_samples.csv',full);assert len(rows)==len(full)==replays==400
 means=[];ci=[]
 for sc in list(s.SCENARIOS)+['all_equal_weight']:
  block=[r for r in rows+full if sc=='all_equal_weight' or r['scenario']==sc]
  for arm in ['conventional','proposed']:
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,**{m:statistics.mean(v) for m in s.METRICS if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  left=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']=='proposed'];right=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']=='conventional']
  for item in s.contrast(left,right,'proposed minus conventional'):ci.append(dict(scenario=sc,**item))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 v={'new_baseline_rows':400,'frozen_proposed_rows':400,'exact_risk_CFA_replays':replays,'all_complete':all(r['tasks']==r['verified'] for r in rows),'energy_checked':True,'baseline_preexists_in_original_code':True,'no_archive_created':True};(out/'VALIDATION.json').write_text(json.dumps(v,indent=2));(out/'COMPLETE.json').write_text(json.dumps(v,indent=2));print('COMPLETE',out,v,flush=True)
if __name__=='__main__':main()
