from pathlib import Path
import sys,json,csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import supplement_20261202 as s
specs=[]
reserved=json.loads((ROOT/'reserved.json').read_text(encoding='utf-8-sig'))
for m in reserved['independent_map_ids']:
 for conc in [False,True]:specs.append(('holdout',5,m,conc,14,2))
for m in range(20291211,20291221):
 for conc in [False,True]:
  for v,eta in [(14,2),(6,2),(8,2),(10,2),(12,2),(8,1.8350054539069287),(8,2.1025033461368943),(12,1.8350054539069287),(12,2.1025033461368943)]:
   specs.append(('flight',5,m,conc,v,eta))
for size in [6,8,10]:
 for m in range(20290611,20290616):specs.append(('scale',size,m,False,14,2))
for m in range(20290611,20290621):
 for conc in [False,True]:specs.append(('original_pressure',5,m,conc,14,2))
rows=[]
for tag,size,m,conc,v,eta in specs:
 src=s.PATCHED
 for ex in ['2*leg+5','energy+2*leg','2*(inbound+outbound)']:src=src.replace(ex,ex.replace('2*',str(eta)+'*'))
 e=s.engine('local_reachability',src);s.setup(e,size);e.SPEED=v*60/1000
 pts=e.make_points(m,conc)
 mx=max(e.refly(p,p.station,p.station,4).energy for p in pts)
 assert mx<=70+1e-7
 rows.append(dict(batch=tag,size=size,layout=m,concentrated=conc,speed=v,rate=eta,max_local_verification_energy=mx,budget=70,all_reachable=True))
from zipfile import ZipFile
import run_sip
zpath=next(q for q in [ROOT.parent/'SIP_transfer.zip',ROOT.parent.parent/'补跑实验数据1214/SIP_transfer.zip'] if q.exists())
with ZipFile(zpath) as z:stations,geometry,_=run_sip.read_geometry(z)
e=s.engine('sip_reachability',s.PATCHED);s.setup(e,5);e.STATIONS=stations
pts=[e.Point(i,station,xy,1) for i,(station,xy) in geometry.items()]
mx=max(e.refly(p,p.station,p.station,4).energy for p in pts)
assert mx<=70+1e-7
rows.append(dict(batch='sip',size=5,layout=1215,concentrated=False,speed=14,rate=2,max_local_verification_energy=mx,budget=70,all_reachable=True))
with (ROOT/'local_verification_reachability.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('reachable conditions',len(rows))
