import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json,inspect,time,statistics,sys,zipfile,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import hybrid12_20261202 as h
import supplement_20261202 as s
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT/'risk_vs_strict_formal_20261202_223334'
source=inspect.getsource(h.job)
assert source.count(' for delta in BUDGETS:')==1
adapted=source.replace(' for delta in BUDGETS:', ' for delta in ():')
ns=dict(h.__dict__);ns['LAMBDAS']=(.5,);exec(compile(adapted,'frozen_s1_job.py','exec'),ns);job_fun=ns['job']
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def numeric(rows):
 out=[]
 for raw in rows:
  r=dict(raw)
  for k in list(r):
   if k not in ['phase','scenario','arm']:
    if not r[k]:r[k]=None
    else:
     try:r[k]=float(r[k])
     except ValueError:pass
  r['layout']=int(r['layout']);r['seed']=int(r['seed']);out.append(r)
 return out
def run(spec):return job_fun(spec)
def main():
 frozen=json.loads((ROOT/'hybrid12_formal_20261202_220930'/'SELECTION_FROZEN.json').read_text());assert frozen['chosen']['s1']=='s1_0.5'
 manifest=json.loads((PRIOR/'manifest.json').read_text());assert hashlib.sha256(s.SOURCE.encode()).hexdigest()==manifest['source_sha256']
 out=ROOT/('s1_same_cohort_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir();print('OUTPUT',out,flush=True)
 for f in [Path(__file__),ROOT/'hybrid12_20261202.py',ROOT/'supplement_20261202.py',ROOT/'patrol_order_trial_20261202.py',ROOT/'formal_engine_scaled.py']:(out/f.name).write_bytes(f.read_bytes())
 (out/'frozen_s1_job.py').write_text(adapted);(out/'prior_s1_selection.json').write_text(json.dumps(frozen,indent=2))
 risk=numeric(read(PRIOR/'risk_samples.csv'));nearby=numeric(read(PRIOR/'frozen_nearby_samples.csv'));original=numeric(read(PRIOR/'frozen_original_samples.csv'))
 config={'lambda':.5,'retuning':False,'prior_s1_selection':str(ROOT/'hybrid12_formal_20261202_220930'/'SELECTION_FROZEN.json'),'cohort':str(PRIOR),'maps':sorted(set(r['layout'] for r in risk)),'scenarios':list(s.SCENARIOS),'n_per_map_scenario':10,'source_sha256':manifest['source_sha256'],'change_to_prior_job':'skip method2 budget loop only; retain exact frozen skeleton insertion at lambda 0.5','intervals':'paired map-mean t95, exploratory unadjusted'};(out/'manifest.json').write_text(json.dumps(config,indent=2))
 ref={(r['layout'],r['scenario'],r['seed']):r for r in risk};jobs=sorted(set((r['layout'],r['scenario']) for r in risk));new=[];diag=[];replay_checks=0
 with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as pool:
  futures=[pool.submit(run,(l,sc,10,'test',False)) for l,sc in jobs]
  for i,f in enumerate(as_completed(futures),1):
   rows,dd,_=f.result()
   for r in rows:
    if r['arm']=='risk':
     q=ref[r['layout'],r['scenario'],r['seed']]
     for m in ['closure_min','flight_min','verification_wait_min']:assert abs(r[m]-q[m])<1e-9
     replay_checks+=1
    elif r['arm']=='s1_0.5':r['arm']='scheme1';new.append(r)
   diag.extend(dd);s.save_csv(out/'scheme1_samples.csv',new);print('PROGRESS',i,'/',len(jobs),'rows',len(new),flush=True)
 assert len(new)==400 and replay_checks==400
 s.save_csv(out/'scheme1_planning.csv',diag);s.save_csv(out/'frozen_risk_samples.csv',risk);s.save_csv(out/'frozen_nearby_samples.csv',nearby);s.save_csv(out/'frozen_original_samples.csv',original)
 allrows=original+nearby+risk+new;means=[];ci=[]
 for sc in list(s.SCENARIOS)+['all_equal_weight']:
  block=[r for r in allrows if sc=='all_equal_weight' or r['scenario']==sc]
  for arm in ['original','nearby','scheme1','risk']:
   rr=[r for r in block if r['arm']==arm];means.append(dict(scenario=sc,arm=arm,**{m:statistics.mean(v) for m in s.METRICS+['planned_first_flight'] if (v:=[r[m] for r in rr if r.get(m) is not None])}))
  for baseline in ['risk','nearby','original']:
   left=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']=='scheme1'];right=[dict(r,seed=r['scenario']+'_'+str(r['seed'])) for r in block if r['arm']==baseline]
   for d in s.contrast(left,right,'scheme1 minus '+baseline):ci.append(dict(scenario=sc,**d))
 s.save_csv(out/'means.csv',means);s.save_csv(out/'paired_map_ci.csv',ci)
 v={'new_scheme1_rows':400,'frozen_rows':1200,'matched_risk_replays':replay_checks,'all_complete':all(r['tasks']==r['verified'] for r in new),'energy_checked':all(r['max_airborne_draw']<=70+1e-7 for r in new),'no_retuning':True,'test_seed_keys_match':set((r['layout'],r['scenario'],r['seed']) for r in new)==set(ref)};(out/'VALIDATION.json').write_text(json.dumps(v,indent=2));(out/'COMPLETE.json').write_text(json.dumps(v,indent=2))
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,out.name+'/'+f.name)
 print('COMPLETE',out,v,flush=True)
if __name__=='__main__':main()
