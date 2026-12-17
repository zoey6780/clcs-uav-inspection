import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time,inspect,statistics,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
import scale_weight8_20261203 as a
s=a.s
src=inspect.getsource(a.job);prefix=src[:src.index(' search_seconds=')]
prefix=prefix.replace('def job(spec):','def chunk(spec):').replace('size,layout,sc,planning_n,evaluation_n=spec','size,layout,sc,planning_n,evaluation_n,lo,hi=spec').replace('range(1<<size)','range(lo,hi)')
prefix+="\n return best,trace,{'size':size,'layout':layout,'scenario':sc,'lo':lo,'hi':hi,'search_seconds':time.perf_counter()-search_started,'profile_seconds':search_started-started,'end_time':time.time(),'wall_seconds':time.perf_counter()-started}\n"
ns=dict(a.__dict__);exec(compile(prefix,'chunk_worker','exec'),ns);chunk_impl=ns['chunk']
def chunk(spec):return chunk_impl(spec)

def evaluate(spec):
 size,layout,sc,mask,chosen=spec;started=time.perf_counter();strict,skeleton,risk=a.profiles(size,layout,sc)
 e=s.engine('chunk_evaluation',s.PATCHED);s.setup(e,size);pts=e.make_points(layout,False);cache={}
 def fl(seq):
  if seq not in cache:cache[seq]=e.patrol([pts[i] for i in seq])
  return cache[seq]
 arms=[('conventional',risk,'local'),('risk_full_cfa',risk,'cfa_prediction'),('weight8_greedy',chosen,'cross_greedy_stay'),('proposed',chosen,'cfa_prediction')];rows=[];plans=[]
 for arm,plan,mode in arms:
  ids=[i for rr in plan for seq in rr for i in seq];assert sorted(ids)==list(range(size*20))
  assert all(pts[i].station==k and fl(seq).energy<=70+1e-7 for k,rr in enumerate(plan) for seq in rr for i in seq)
  flights=tuple(tuple(fl(seq) for seq in rr) for rr in plan);_,ins,_,ff=e.simulate(pts,flights,{},'no_reflight');base=e.Baseline(ins);base.flight_total=sum(v[1] for v in ff)
  plans.append(dict(size=size,layout=layout,scenario=sc,arm=arm,mode=mode,routes=plan,fleet=list(e.FLEET),planned_first_flight=base.flight_total,selected_mask=mask))
  for seed in [991000+(layout%100)*100+i for i in range(10)]:
   e.DECISION_TIMES=[];begin=time.perf_counter();r,ins,closed,_=e.simulate(pts,flights,e.make_cases(pts,seed,s.SCENARIOS[sc][0]),mode,base);assert r['tasks']==r['verified'] and r['max_airborne_draw']<=70+1e-7
   r.update(size=size,layout=layout,scenario=sc,arm=arm,seed=seed,fleet=list(e.FLEET),simulation_seconds=time.perf_counter()-begin,discovery_to_closure_min=statistics.mean(closed[i]-ins[i] for i in closed),planned_first_flight=base.flight_total);rows.append(r)
 return rows,plans

def restore(p):
 import ast
 r=a.read(p)
 for v in r:
  for k,x in list(v.items()):
   if not x:v[k]=None;continue
   try:v[k]=ast.literal_eval(x)
   except (ValueError,SyntaxError):pass
 return r

def main():
 import sys
 if '--check' in sys.argv:
  z=[chunk((5,20290611,'base',16,10,k,k+8)) for k in range(0,32,8)];best=min((v[0] for v in z),key=lambda b:b[:3]);rr,pp=evaluate((5,20290611,'base',best[2],best[3]));refs={int(v['seed']):v for v in a.read(a.ROOT/'dual_fixed_cohort_formal_20261202_231135'/'new_samples.csv') if v['arm']=='weight8' and v['layout']=='20290611' and v['scenario']=='base'}
  for r in rr:
   if r['arm']=='proposed':
    for m in ('closure_min','flight_min','verification_wait_min'):assert abs(r[m]-float(refs[r['seed']][m]))<1e-9
  print('CHUNK_EXACT_FIVE_MATCH_10_SAMPLES',flush=True);return
 p=a.ROOT/'scale_weight8_formal_20261203_113432';rows=restore(p/'samples.csv');plans=restore(p/'plans.csv');trace=restore(p/'planning_pool.csv');timing=restore(p/'planning_timing.csv');done={(v['size'],v['layout'],v['scenario']) for v in timing};tasks=[(10,l,sc,16,10,lo,lo+256) for l in a.MAPS for sc in a.SCENARIOS if (10,l,sc) not in done for lo in range(0,1024,256)];print('KEPT',len(rows),'CHUNKS',len(tasks),flush=True);groups={};began=time.time()
 with ProcessPoolExecutor(max_workers=min(40,len(tasks)),mp_context=get_context('spawn')) as ex:
  for idx,f in enumerate(as_completed([ex.submit(chunk,v) for v in tasks]),1):
   best,tt,tm=f.result();key=(tm['size'],tm['layout'],tm['scenario']);groups.setdefault(key,[]).append((best,tt,tm));(p/('chunk_%s_%s_%s_%s.json'%(*key,tm['lo']))).write_text(json.dumps({'best':best,'trace':tt,'timing':tm}));print('CHUNK_DONE',idx,'/',len(tasks),key,tm['lo'],round(time.time()-began,1),flush=True)
 for key,z in sorted(groups.items()):
  assert len(z)==4 and sum(len(v[1]) for v in z)==1024
  best=min((v[0] for v in z),key=lambda b:b[:3]);rr,pp=evaluate((*key,best[2],best[3]));rows.extend(rr);plans.extend(pp)
  for v in z:trace.extend(v[1])
  times=[v[2] for v in z];timing.append(dict(size=key[0],layout=key[1],scenario=key[2],total_job_seconds=sum(v['wall_seconds'] for v in times),profile_generation_seconds=statistics.mean(v['profile_seconds'] for v in times),combination_search_seconds=sum(v['search_seconds'] for v in times),combination_parallel_wall_seconds=max(v['end_time'] for v in times)-min(v['end_time']-v['wall_seconds'] for v in times),unique_combinations=1024,maximum_combinations=1024,planning_samples=16,selected_mask=best[2],parallel_chunks=4))
  for name,data in [('samples.csv',rows),('plans.csv',plans),('planning_pool.csv',trace),('planning_timing.csv',timing)]:s.save_csv(p/name,data)
 assert len(rows)==1200
 # Reuse the original aggregation and validation verbatim.
 original=inspect.getsource(a.main);section=original[original.index(' means=[];ci=[]'):original.index("if __name__") if "if __name__" in original else len(original)]
 section=section.replace('len(tasks)*en*4','1200').replace("'tasks':len(tasks)","'tasks':30")
 ns=dict(a.__dict__);ns.update(out=p,rows=rows,sizes=(6,8,10),scenarios=a.SCENARIOS,config=json.loads((p/'manifest.json').read_text()),tasks=tasks,en=10)
 exec(compile('if True:\n'+section,'original_aggregation','exec'),ns)
 print('CHUNK_FORMAL_COMPLETE',flush=True)
if __name__=='__main__':main()
