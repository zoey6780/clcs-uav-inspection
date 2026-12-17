import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,statistics,inspect,hashlib,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import dual_station_trial_20261202 as d
import supplement_20261202 as s
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT/'s1_same_cohort_20261202_224248'
FROZEN=ROOT/'dual_station_formal_20261202_225809'
ARMS=('weight8','cap143')
original_job=inspect.getsource(d.job)
needle=' for arm,plan in plans.items():'
assert original_job.count(needle)==1
adapted=original_job.replace(needle," for arm,plan in ((a,plans[a]) for a in ('weight8','cap143')):")
namespace=dict(d.__dict__);exec(compile(adapted,'fixed_cohort_job.py','exec'),namespace);job_fun=namespace['job']
def run(spec):return job_fun(spec)
def read(path):
 with path.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def numeric(rows):
 result=[]
 for raw in rows:
  r=dict(raw)
  for k in r:
   if k not in ['phase','scenario','arm']:
    if not r[k]:r[k]=None
    else:
     try:r[k]=float(r[k])
     except ValueError:pass
  r['layout']=int(r['layout']);r['seed']=int(r['seed']);result.append(r)
 return result

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args();smoke=args.smoke
 selection=json.loads((FROZEN/'SELECTION_FROZEN.json').read_text());assert selection['chosen']=='weight8'
 assert (ROOT/'dual_station_trial_20261202.py').read_bytes()==(FROZEN/'dual_station_trial_20261202.py').read_bytes()
 out=ROOT/('dual_fixed_cohort_'+('smoke_' if smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for name in [Path(__file__).name,'dual_station_trial_20261202.py','strict_local_20261202.py','s1_same_cohort_20261202.py','hybrid12_20261202.py','patrol_order_trial_20261202.py','supplement_20261202.py','formal_engine_scaled.py']:(out/name).write_bytes((ROOT/name).read_bytes())
 (out/'fixed_cohort_job.py').write_text(adapted);(out/'prior_selection.json').write_text(json.dumps(selection,indent=2))
 prior=[]
 for filename in ['frozen_original_samples.csv','frozen_nearby_samples.csv','scheme1_samples.csv','frozen_risk_samples.csv']:
  rows=numeric(read(PRIOR/filename))
  if smoke:rows=[r for r in rows if r['layout']==20290611 and r['scenario']=='base'][:2]
  prior.extend(rows)
 s.save_csv(out/'frozen_prior_samples.csv',prior)
 keys={(r['layout'],r['scenario'],r['seed']) for r in prior if r['arm']=='risk'};groups=sorted(set((l,sc) for l,sc,_ in keys));n=2 if smoke else 10
 config={'fixed_cohort':str(PRIOR),'maps':sorted(set(l for l,sc in groups)),'new_arms':ARMS,'primary':'weight8 frozen on independent calibration','secondary':'cap143 previously reported exploratory configuration; not retuned on this cohort','prior_samples_unchanged':True,'recalibration':False,'planning_samples':16,'station_combinations':32,'test_samples_per_map_scenario':n,'comparison':'paired map-mean t95; same maps/scenarios/evaluation seeds','packaging':False,'model_source_sha256':hashlib.sha256(s.SOURCE.encode()).hexdigest()};(out/'manifest.json').write_text(json.dumps(config,indent=2))
 rows=[];plans=[];pool=[];began=time.perf_counter()
 with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as executor:
  futures=[executor.submit(run,(l,sc,n,'test',False)) for l,sc in groups]
  for i,f in enumerate(as_completed(futures),1):
   rr,pp,tt=f.result();rows.extend(rr);plans.extend(pp);pool.extend(tt);s.save_csv(out/'new_samples.csv',rows);s.save_csv(out/'new_planning.csv',plans);s.save_csv(out/'planning_pool.csv',pool);print('PROGRESS',i,'/',len(groups),'rows',len(rows),'seconds',round(time.perf_counter()-began,1),flush=True)
 assert len(rows)==len(keys)*2
 for arm in ARMS:assert {(r['layout'],r['scenario'],r['seed']) for r in rows if r['arm']==arm}==keys
 allrows=prior+rows;means=[];ci=[]
 for sc in sorted(set(r['scenario'] for r in rows))+['all_equal_weight']:
  block=[r for r in allrows if sc=='all_equal_weight' or r['scenario']==sc]
  for arm in ['risk','original','nearby','scheme1','weight8','cap143']:
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,n=len(rr),**{m:statistics.mean(v) for m in s.METRICS+['planned_first_flight'] if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  for a in ARMS:
   for ref in ['risk','original','nearby','scheme1']:
    left=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==a];right=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==ref]
    for item in s.contrast(left,right,a+' minus '+ref):ci.append(dict(scenario=sc,**item))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 validation={'new_rows':len(rows),'reused_prior_rows':len(prior),'matched_keys':True,'all_complete':all(r['tasks']==r['verified'] for r in rows),'energy_checked':all(r['max_airborne_draw']<=70+1e-7 for r in rows),'no_retuning':True,'frozen_algorithm_source_matches':True,'no_archive_created':True};(out/'VALIDATION.json').write_text(json.dumps(validation,indent=2));(out/'COMPLETE.json').write_text(json.dumps(validation,indent=2));print('COMPLETE',out,validation,flush=True)
if __name__=='__main__':main()
