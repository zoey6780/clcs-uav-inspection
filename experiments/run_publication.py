import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
def worker(spec):
 import fresh_validation_20261203 as v
 import scale_weight8_20261203 as scale
 kind,speed,rate,size,layout,sc=spec
 old=v.s.engine
 def config(name,source):
  for x in ['2*leg+5','energy+2*leg','2*(inbound+outbound)']:
   assert source.count(x)==1
   source=source.replace(x,x.replace('2*',str(rate)+'*'))
  e=old(name,source);e.SPEED=speed*60/1000
  return e
 v.s.engine=config
 try:
  out=v.job((layout,sc,10)) if kind=='flight' else scale.job((size,layout,sc,16,10))
 finally:v.s.engine=old
 return dict(spec=spec,data=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);args=p.parse_args()
 folder=ROOT/'publication'
 specs=[]
 for speed,rate in [(14,2),(6,2),(8,2),(10,2),(12,2),(8,1.8350054539069287),(8,2.1025033461368943),(12,1.8350054539069287),(12,2.1025033461368943)]:
  specs.extend(('flight',speed,rate,5,m,s) for m in range(20291211,20291221) for s in ('base','heavy','concentrated','heavy_concentrated'))
 for size in (6,8,10):
  specs.extend(('scale',14,2,size,m,s) for m in range(20290611,20290616) for s in ('base','heavy'))
 pending=[]
 for spec in specs:
  key='_'.join(map(str,spec))
  path=folder/(key+'.json.gz')
  if not path.exists():pending.append((spec,path))
 print('pending',len(pending),'of',len(specs),flush=True)
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  futures={pool.submit(worker,spec):path for spec,path in pending}
  for i,f in enumerate(as_completed(futures),len(specs)-len(pending)+1):
   path=futures[f];data=f.result()
   tmp=path.with_suffix('.tmp')
   with gzip.open(tmp,'wt',encoding='utf-8') as z:json.dump(data,z)
   tmp.replace(path)
   print(i,len(specs),path.stem,flush=True)
if __name__=='__main__':main()
