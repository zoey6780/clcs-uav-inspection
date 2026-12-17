import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,math,statistics,time,hashlib,sys,types,platform,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import numpy as np
import scipy
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
SOURCE=(ROOT/'formal_engine_scaled.py').read_text()
PATCHED=SOURCE.replace("('cfa_prediction','cfa_no_prediction','cfa_stay')", "('cfa_prediction','cfa_no_prediction','cfa_stay','cross_greedy_stay')")
assert PATCHED!=SOURCE
needle="            if mode.startswith('cfa'):"
assert PATCHED.count(needle)==2
PATCHED=PATCHED.replace(needle,"            _decision_begin=time.perf_counter()\n"+needle,1)
needle="            if begin<=now+EPS:"
assert PATCHED.count(needle)==1
PATCHED=PATCHED.replace(needle,"            DECISION_TIMES.append(time.perf_counter()-_decision_begin)\n"+needle)
UNGUARDED=PATCHED
needle="                for dest in destinations:\n                    fl=refly"
assert PATCHED.count(needle)==1
PATCHED=PATCHED.replace(needle,"                for dest in destinations:\n                    if dest!=d.station and sum(o.station==d.station for o in drones)<=1:\n                        continue\n                    fl=refly")
PATCHED=PATCHED.replace("            _decision_begin=time.perf_counter()\n", "")
PATCHED=PATCHED.replace("            choices=[]", "            _decision_begin=time.perf_counter()\n            choices=[]")
_launch="        if fl.dest!=src:"
assert PATCHED.count(_launch)==1
PATCHED=PATCHED.replace(_launch,"        if fl.dest!=src:\n            assert sum(o.station==src for o in drones)>=2\n"+_launch)
PATCHED=PATCHED.replace("        order=sorted(local", "        _candidate_begin=time.perf_counter()\n        order=sorted(local")
PATCHED=PATCHED.replace("        opt=milp(", "        CANDIDATE_TIMES.append(time.perf_counter()-_candidate_begin)\n        opt=milp(")
ARMS={'local':'local','greedy_return':'cross_greedy','greedy_dynamic':'cross_greedy_stay','cfa_no_return':'cfa_no_prediction_return','cfa_pred_return':'cfa_return','cfa_no_dynamic':'cfa_no_prediction','cfa_pred_dynamic':'cfa_prediction'}
FLEETS={5:(2,2,2,1,1),6:(2,2,2,2,1,1),8:(2,2,2,2,2,1,1,1),10:(2,2,2,2,2,2,1,1,1,1)}
SCENARIOS={'base':(1.,False),'heavy':(1.6,False),'concentrated':(1.,True),'heavy_concentrated':(1.6,True)}
METRICS=['closure_min','discovery_to_closure_min','verification_wait_min','patrol_delay_min','first巡_max_min','flight_min','reflight_in_shift','first巡_on_time','high_priority_discovery_min','stay','simulation_seconds']
def _sum310(values,start=0):
 for x in values:start+=x
 return start
def engine(name,src):
 e=types.ModuleType(name);sys.modules[name]=e;exec(compile(src,str(ROOT/'formal_engine_scaled.py'),'exec'),e.__dict__);e.DECISION_TIMES=[];e.CANDIDATE_TIMES=[];e.sum=_sum310;return e
def setup(e,size):
 e.FLEET=FLEETS[size];e.WEIGHTS=(2.,.5,.3,1.);e.MAP_SIDE=math.sqrt(20*size)
 if size==5:e.STATIONS=[(5,5),(2.5,2.5),(2.5,7.5),(7.5,2.5),(7.5,7.5)]
 else:
  cols,rows={6:(3,2),8:(4,2),10:(5,2)}[size];e.STATIONS=[((i+.5)*e.MAP_SIDE/cols,(j+.5)*e.MAP_SIDE/rows) for j in range(rows) for i in range(cols)]
def smoke_check():
 a=engine('original_smoke',SOURCE);b=engine('patched_smoke',UNGUARDED);setup(a,5);setup(b,5)
 pts=a.make_points(20281201);plans,_=a.sortie_plan(pts,'milp');cases=a.make_cases(pts,881000,1.6)
 for mode in ['local','cross_greedy','cfa_no_prediction','cfa_prediction','cfa_return','cfa_stay']:
  assert a.simulate(pts,plans,cases,mode)==b.simulate(pts,plans,cases,mode),mode
 print('SMOKE original modes exactly match',flush=True)
 for mode in ['cross_greedy_stay','cfa_no_prediction_return']:
  r=b.simulate(pts,plans,cases,mode)[0];assert r['tasks']==r['verified']
 print('SMOKE added modes complete',flush=True)
def save_csv(path,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
def run_job(job):
 size,layout,scenario,n,do_patrol=job
 e=engine('supp_engine',PATCHED);setup(e,size);factor,conc=SCENARIOS[scenario];points=e.make_points(layout,conc)
 solver=[];orig=e.milp
 def timed_milp(*args,**kw):
  start=time.perf_counter();r=orig(*args,**kw);solver.append({'solver_seconds':time.perf_counter()-start,'status':int(r.status),'gap':float(r.mip_gap) if getattr(r,'mip_gap',None) is not None else None});return r
 e.milp=timed_milp
 rows=[];planning=[];decisions=[]
 for method in (['milp','risk','nearest'] if do_patrol else ['milp']):
  solver.clear();e.CANDIDATE_TIMES=[];start=time.perf_counter();plans,details=e.sortie_plan(points,method);elapsed=time.perf_counter()-start
  planning.append({'size':size,'layout':layout,'scenario':scenario,'method':method,'planning_seconds':elapsed,'candidate_generation_seconds':sum(e.CANDIDATE_TIMES),'candidate_station_seconds':list(e.CANDIDATE_TIMES),'candidate_and_overhead_seconds':elapsed-sum(r['solver_seconds'] for r in solver),'stations':details,'solver':list(solver)})
  _,base,_,flights=e.simulate(points,plans,{},'no_reflight');baseline=e.Baseline(base);baseline.flight_total=sum(x[1] for x in flights)
  arms=ARMS if method=='milp' else {'cfa_pred_dynamic':ARMS['cfa_pred_dynamic']}
  for i in range(n):
   seed=881000+(layout-20281201)*100+i;cases=e.make_cases(points,seed,factor)
   for arm,mode in arms.items():
    e.DECISION_TIMES=[];start=time.perf_counter();r,inspected,closed,flights=e.simulate(points,plans,cases,mode,baseline);duration=time.perf_counter()-start
    assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+e.EPS
    r.update(discovery_to_closure_min=statistics.mean(closed[p]-inspected[p] for p in closed) if closed else None,simulation_seconds=duration,size=size,layout=layout,scenario=scenario,method=method,arm=arm,seed=seed,fleet=list(e.FLEET),decision_count=len(e.DECISION_TIMES))
    rows.append(r)
    decisions.extend({'size':size,'layout':layout,'scenario':scenario,'method':method,'arm':arm,'seed':seed,'seconds':v} for v in e.DECISION_TIMES)
 return rows,planning,decisions

def contrast(left,right,label):
 key=lambda r:(r['layout'],r['seed']);ref={key(r):r for r in right};assert len(ref)==len(right) and set(map(key,left))==set(ref)
 out=[]
 for metric in METRICS:
  groups={}
  for r in left:
   q=ref[key(r)]
   if r.get(metric) is not None and q.get(metric) is not None:groups.setdefault(r['layout'],[]).append(r[metric]-q[metric])
  vals=[statistics.mean(v) for v in groups.values()]
  if not vals:continue
  avg=statistics.mean(vals);half=float(t.ppf(.975,len(vals)-1)*statistics.stdev(vals)/math.sqrt(len(vals))) if len(vals)>1 else None
  out.append({'contrast':label,'metric':metric,'difference_left_minus_right':avg,'maps':len(vals),'paired_samples':sum(map(len,groups.values())),'ci_low':avg-half if half is not None else None,'ci_high':avg+half if half is not None else None})
 return out
def report(out,rows,planning,decisions):
 means=[]
 for key in sorted(set((r['size'],r['scenario'],r['method'],r['arm']) for r in rows)):
  rr=[r for r in rows if (r['size'],r['scenario'],r['method'],r['arm'])==key]
  means.append(dict(zip(['size','scenario','method','arm'],key),n=len(rr),maps=len(set(r['layout'] for r in rr)),**{m:statistics.mean(v) for m in METRICS if (v:=[r[m] for r in rr if r.get(m) is not None])}))
 save_csv(out/'means.csv',means)
 contrasts=[]
 comparisons=[('greedy_return','local'),('cfa_no_return','greedy_return'),('cfa_pred_return','cfa_no_return'),('cfa_no_dynamic','greedy_dynamic'),('cfa_pred_dynamic','cfa_no_dynamic'),('greedy_dynamic','greedy_return'),('cfa_no_dynamic','cfa_no_return'),('cfa_pred_dynamic','cfa_pred_return'),('cfa_pred_dynamic','greedy_dynamic'),('cfa_pred_dynamic','local')]
 for size,scenario in sorted(set((r['size'],r['scenario']) for r in rows)):
  block=[r for r in rows if r['size']==size and r['scenario']==scenario and r['method']=='milp']
  for a,b in comparisons:
   contrasts.extend(dict(size=size,scenario=scenario,**r) for r in contrast([r for r in block if r['arm']==a],[r for r in block if r['arm']==b],a+' minus '+b))
  if size==5:
   block=[r for r in rows if r['size']==size and r['scenario']==scenario and r['arm']=='cfa_pred_dynamic']
   for b in ['risk','nearest']:
    contrasts.extend(dict(size=size,scenario=scenario,**r) for r in contrast([r for r in block if r['method']=='milp'],[r for r in block if r['method']==b],'patrol milp minus '+b))
 save_csv(out/'paired_map_ci.csv',contrasts)
 groups={};timing=[]
 for r in decisions:groups.setdefault((r['size'],r['method'],r['arm']),[]).append(r['seconds'])
 for (s,m,a),v in groups.items():timing.append(dict(size=s,method=m,arm=a,count=len(v),mean_ms=statistics.mean(v)*1000,p50_ms=float(np.quantile(v,.5))*1000,p95_ms=float(np.quantile(v,.95))*1000,p99_ms=float(np.quantile(v,.99))*1000,max_ms=max(v)*1000))
 save_csv(out/'decision_timing.csv',timing)
 (out/'planning.json').write_text(json.dumps(planning,ensure_ascii=False,indent=2))
 text=['# Supplementary experiments','Differences are left minus right. CI uses independent map means and Student t. Exploratory, no multiplicity adjustment.','Fixed balanced fleet and default weights. Extended sizes: base/heavy only. All dynamic methods retain one drone at a station while its first-patrol queue is nonempty. This is a new feasibility guard; report separately from legacy experiments.','|size|scenario|contrast|closure difference|map 95% CI|','|---|---|---|---:|---|']
 for r in contrasts:
  if r['metric']=='closure_min':text.append(f"|{r['size']}|{r['scenario']}|{r['contrast']}|{r['difference_left_minus_right']:.3f}|[{r['ci_low']:.3f}, {r['ci_high']:.3f}]|" if r['ci_low'] is not None else str(r))
 text+=['Decision timing covers feasible-action enumeration, scoring, selection and projection; excludes outer event loop.','Planning overhead = total planning time minus solver time; includes candidate generation and postprocessing.','Timing measured with concurrent workers. All anomalies tracked to completion across shifts.','closure_min starts at shift start; discovery_to_closure_min starts at discovery.']
 (out/'RESULTS.md').write_text('\n'.join(text))
def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
 out=ROOT/('supplement_20261202_'+('smoke_' if args.smoke else 'formal_')+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
 (out/'engine_instrumented.py').write_text(PATCHED);(out/'runner.py').write_text(Path(__file__).read_text())
 manifest={'source_sha256':hashlib.sha256(SOURCE.encode()).hexdigest(),'python':sys.version,'scipy':scipy.__version__,'numpy':np.__version__,'platform':platform.platform(),'fleets':FLEETS,'weights':[2,.5,.3,1],'maps':list(range(20281201,20281201+(1 if args.smoke else 10))),'samples_per_map':2 if args.smoke else 10,'arms':ARMS,'workers':args.workers,'coverage_guard':'retain one drone at source station while its first-patrol queue is nonempty','scope':'smoke' if args.smoke else 'formal'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('OUTPUT',out,flush=True)
 if args.smoke:smoke_check()
 jobs=[(s,l,sc,manifest['samples_per_map'],s==5) for s in [5,6,8,10] for l in manifest['maps'] for sc in (list(SCENARIOS) if s==5 else ['base','heavy'])]
 rows=[];planning=[];decisions=[];began=time.perf_counter()
 with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("spawn")) as pool:
  futures={pool.submit(run_job,j):j for j in jobs}
  for index,future in enumerate(as_completed(futures),1):
   rr,pp,dd=future.result();rows.extend(rr);planning.extend(pp);decisions.extend(dd);save_csv(out/'samples.csv',rows);print('PROGRESS',index,'/',len(jobs),'rows',len(rows),'elapsed',round(time.perf_counter()-began,1),flush=True)
 save_csv(out/'decisions.csv',decisions);report(out,rows,planning,decisions)
 expected=len(jobs)*manifest['samples_per_map']*7+len(manifest['maps'])*4*manifest['samples_per_map']*2
 assert len(rows)==expected,(len(rows),expected)
 (out/'COMPLETE.json').write_text(json.dumps({'rows':len(rows),'jobs':len(jobs),'seconds':time.perf_counter()-began,'all_completed':all(r['tasks']==r['verified'] for r in rows)},indent=2))
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,out.name+'/'+f.name)
 print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
