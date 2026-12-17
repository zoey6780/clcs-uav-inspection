from pathlib import Path
import csv,collections,statistics as st,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
import formal_engine_scaled as e
def read(n):
 with (ROOT/'holdout'/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
pts={};d=collections.defaultdict(list)
for r in read('exogenous_samples.csv'):
 k=r['layout'],r['scenario']
 if k not in pts:pts[k]=e.make_points(int(k[0]),'concentrated' in k[1])
 if float(r['anomaly_uniform'])<e.RISK_PROBABILITY[pts[k][int(r['point'])].risk]*(1.6 if 'heavy' in k[1] else 1):
  d[k+(r['seed'],)].append(float(r['rectification_minutes']))
rows=[]
names={'A':'Baseline','C':'Risk priority + CFA','E':'ALNS + CFA','L':'CLCS'}
for r in read('runs.csv'):
 if r['arm'] not in names:continue
 C,V,F,G=map(float,[r[x] for x in ['closure_min','mean_verification_response_min','flight_min','extra_flight_min']])
 R=st.mean(d[r['layout'],r['scenario'],r['seed']])
 assert len(d[r['layout'],r['scenario'],r['seed']])==int(r['tasks'])
 rows.append(dict(layout=r['layout'],scenario=r['scenario'],seed=r['seed'],method=names[r['arm']],detection=C-R-V,rectification=R,verification_response=V,C=C,initial_F=F-G,verification_F=G,F=F))
def save(name,rs):
 with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
save('decomposition_runs.csv',rows)
summary=[dict(method=m,n=sum(r['method']==m for r in rows),**{k:st.mean(r[k] for r in rows if r['method']==m) for k in ['detection','rectification','verification_response','C','initial_F','verification_F','F']}) for m in names.values()]
save('decomposition_summary.csv',summary)
