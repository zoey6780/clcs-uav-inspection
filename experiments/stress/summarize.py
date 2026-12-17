import csv,statistics as st,os
from pathlib import Path
from collections import defaultdict
from scipy.stats import t
os.chdir(Path(__file__).resolve().parent)
def read(n):
 with open(n+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,rows):
 with open(n+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(rows,metrics,prefix):
 pairs=defaultdict(dict);raw=[];summary=[];maps=[]
 for r in rows:
  k=r['scenario'],r['layout'],r['seed'],r.get('allocation','')
  assert r['forecast'] not in pairs[k]
  pairs[k][r['forecast']]=r
 for (sc,layout,seed,alloc),p in pairs.items():
  assert p['0']['n']==p['1']['n']
  raw.append(dict(scenario=sc,layout=layout,seed=seed,allocation=alloc,**{m:float(p['1'][m])-float(p['0'][m]) for m in metrics}))
 for sc in dict.fromkeys(r['scenario'] for r in rows):
  aa=[r for r in rows if r['scenario']==sc]
  layouts=sorted(set(r['layout'] for r in aa))
  assert len(layouts)==10
  for l in layouts:
   for w in ['0','1']:
    z=[r for r in aa if r['layout']==l and r['forecast']==w]
    assert len(z)==len(aa)//20
    maps.append(dict(scenario=sc,layout=l,forecast=w,**{m:st.mean(float(r[m]) for r in z) for m in metrics}))
  for m in metrics:
   a,b=[[r[m] for r in maps if r['scenario']==sc and r['forecast']==w] for w in ['0','1']]
   ds=[y-x for x,y in zip(a,b)];delta=st.mean(ds);se=st.stdev(ds)/10**.5
   h=t.ppf(.975,9)*se
   summary.append(dict(scenario=sc,metric=m,pairs=len(aa)//2,off=st.mean(a),on=st.mean(b),delta=delta,low=delta-h,high=delta+h,p=2*t.sf(abs(delta/se),9) if se else int(delta==0),maps_lower=sum(d<0 for d in ds)))
  if not prefix:print(sc,' '.join('%s:%.2f/%.2f%s'%(r['metric'],r['off'],r['on'],'*' if r['p']<.05 else '') for r in summary if r['scenario']==sc))
 for group in [False,True]:
  family=sorted([r for r in summary if (r['scenario']=='reference')==group],key=lambda r:r['p'])
  adj=0
  for i,r in enumerate(family):
   adj=max(adj,min(1,r['p']*(len(family)-i)));r['holm_p']=adj
 save(prefix+'paired',raw);save(prefix+'maps',maps);save(prefix+'summary',summary)
rows=read('runs');assert len(rows)==1400
summarize(rows,'wait response p95 late_pct shortage cross relocations C F score'.split(),'')
