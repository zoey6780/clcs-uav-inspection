from pathlib import Path
import csv
p=Path(__file__).resolve().parent
with (p/'ablation/runs.csv').open(encoding='utf-8-sig') as f:r=[x for x in csv.DictReader(f) if x['method']=='Full CLCS']
with (p/'forecast_reference.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['layout','scenario','seed','arm','closure_min','flight_min','tasks','verified']);w.writeheader()
 for x in r:w.writerow(dict(layout=x['layout'],scenario=x['scenario'],seed=x['seed'],arm='weight8',closure_min=x['C'],flight_min=x['F'],tasks=x['tasks'],verified=x['tasks']))
