import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from scipy.special import ndtr
from scipy.stats import t

import formal_engine as engine

RESULT = Path('formal_results')
RESULT.mkdir(exist_ok=True)
DEFAULT = (2., .5, .3, 1.)
FIXED = (2, 2, 2, 1, 1)
LAYOUTS = (20261201, 20261202, 20261203, 20261204, 20261205)
SCENARIOS = {'base': (1., False), 'heavy': (1.6, False),
             'concentrated': (1., True), 'heavy_concentrated': (1.6, True)}
METRICS = ('closure_min','patrol_delay_min','first巡_on_time','first巡_max_min',
           'reflight_in_shift','flight_min','extra_flight_min','verification_wait_min',
           'high_priority_inspection_min','high_priority_discovery_min','cross','stay','tasks')

def log(message):
    print(message, flush=True)

def save(name, rows):
    path = RESULT / (name+'.csv')
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.with_suffix('.tmp').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def write_json(name, payload):
    path = RESULT / (name+'.json')
    path.with_suffix('.tmp').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    path.with_suffix('.tmp').replace(path)

def station_layout(count):
    if count == 5:
        return [(5,5), (2.5,2.5), (2.5,7.5), (7.5,2.5), (7.5,7.5)]
    cols, rows = (3,2) if count == 6 else (4,2)
    side = math.sqrt(20*count)
    return [((i+.5)*side/cols,(j+.5)*side/rows) for j in range(rows) for i in range(cols)]

PLAN_CACHE = {}
BASE_CACHE = {}

def inputs(count, layout, concentrated, method):
    engine.STATIONS = station_layout(count)
    key = (count,layout,concentrated,method)
    if key not in PLAN_CACHE:
        points = engine.make_points(layout, concentrated)
        plans, details = engine.sortie_plan(points, method)
        PLAN_CACHE[key] = points,plans,details
    return key, PLAN_CACHE[key]

def sample(count, fleet, layout, method, mode, weights, seeds, factor=1., concentrated=False):
    key,(points,plans,details) = inputs(count,layout,concentrated,method)
    engine.FLEET = fleet
    engine.WEIGHTS = weights
    if (key,fleet) not in BASE_CACHE:
        _, baseline, _, flights = engine.simulate(points,plans,{},'no_reflight')
        cached = engine.Baseline(baseline)
        cached.flight_total = sum(x[1] for x in flights)
        BASE_CACHE[key,fleet] = cached
    baseline = BASE_CACHE[key,fleet]
    rows = []
    for seed in seeds:
        cases = engine.make_cases(points,seed,factor)
        began = perf_counter()
        out,_,_,_ = engine.simulate(points,plans,cases,mode,baseline)
        if mode!='no_reflight':
            assert out['tasks']==out['verified'] and out['max_airborne_draw']<=70+engine.EPS
        out.update(seed=seed,layout=layout,mode=mode,method=method, fleet='-'.join(map(str,fleet)),
                   simulation_seconds=perf_counter()-began)
        rows.append(out)
    return rows

def summarize(rows):
    result = {}
    for name in METRICS:
        values = [r[name] for r in rows if r.get(name) is not None]
        if values:
            result[name] = float(np.mean(values))
    recorded = sum(r['decision_states'] for r in rows)
    if recorded:
        result['decision_states'] = recorded
        for k in ('changed_choice','changed_drone','changed_destination','changed_launch_now'):
            result[k] = sum(r[k] for r in rows)
    return result

def paired(left, right, names):
    def key(row):
        return row['layout'],row['seed']
    matched = {key(r):r for r in right}
    out = {}
    for metric in names:
        diff = [r[metric]-matched[key(r)][metric] for r in left
                if r.get(metric) is not None and matched[key(r)].get(metric) is not None]
        if len(diff)<2:
            continue
        mean = float(np.mean(diff))
        half = float(t.ppf(.975,len(diff)-1)*np.std(diff,ddof=1)/math.sqrt(len(diff)))
        out[metric] = dict(n=len(diff),difference=mean,ci95=[mean-half,mean+half])
        groups = {}
        for row in left:
            other=matched[key(row)]
            if row.get(metric) is not None and other.get(metric) is not None:
                groups.setdefault(row['layout'],[]).append(row[metric]-other[metric])
        if len(groups)>1:
            group_means=[float(np.mean(v)) for v in groups.values()]
            group_half=float(t.ppf(.975,len(group_means)-1)*np.std(group_means,ddof=1)/math.sqrt(len(group_means)))
            out[metric]['layout_ci95']=[mean-group_half,mean+group_half]
    return out

def wilson(flags):
    n=len(flags)
    p=float(np.mean(flags))
    z=1.95996398454
    center=(p+z*z/(2*n))/(1+z*z/n)
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-margin),min(1.,center+margin)]

def selection(summary):
    slack=max(0.,.95-summary['first巡_on_time'])*1000 + max(0.,summary['patrol_delay_min']-15)*100
    return float(summary.get('closure_min',1e4))+slack

def configurations(count,total):
    return [f for f in itertools.product((1,2,3),repeat=count) if sum(f)==total]

def cohort(first,count):
    return tuple(range(first, first+count))

def simulate_evaluation(count,fleet,mode,weights,layouts,n,first):
    results=[]
    for j,layout in enumerate(layouts):
        results.extend(sample(count,fleet,layout,'milp',mode,weights,
                              cohort(first+j*n,n)))
    return results

def run_validation(smoke):
    n=2 if smoke else 20
    layouts=LAYOUTS[:1] if smoke else LAYOUTS
    output={}
    raw=[]
    for scenario,(factor,concentrated) in SCENARIOS.items():
        cases={}
        for mode in ('cfa_no_prediction','cfa_prediction'):
            rows=[]
            for j,layout in enumerate(layouts):
                rows.extend(sample(5,FIXED,layout,'milp',mode,DEFAULT,cohort(30000+j*n,n),factor,concentrated))
            cases[mode]=rows
            raw.extend(dict(scenario=scenario,**r) for r in rows)
        pred=cases['cfa_prediction']
        output[scenario]={'strategies':{m:summarize(r) for m,r in cases.items()},
                          'delta_full_minus_no_prediction':paired(pred,cases['cfa_no_prediction'],METRICS),
                          'patrol_on_time_ci95':{m:wilson([r['first巡_on_time'] for r in rr]) for m,rr in cases.items()}}
        log('Finished prediction comparison: '+scenario)
    save('02_prediction_samples',raw)
    write_json('02_prediction',output)

    raw=[]
    cases={}
    for mode in ('cfa_return','cfa_stay','cfa_prediction'):
        rows=simulate_evaluation(5,FIXED,mode,DEFAULT,layouts,n,30000)
        cases[mode]=rows
        raw.extend(rows)
    save('03_landing_samples',raw)
    write_json('03_landing',{'strategies':{m:summarize(r) for m,r in cases.items()},
               'delta_dynamic_minus_fixed':{m:paired(cases['cfa_prediction'],r,METRICS) for m,r in cases.items() if m!='cfa_prediction'}})
    log('Finished fixed versus adaptive landing')

    raw=[]
    cases={}
    for method in ('milp','risk','nearest'):
        rows=[]
        for j,layout in enumerate(layouts):
            rows.extend(sample(5,FIXED,layout,method,'no_reflight',DEFAULT,cohort(30000+j*n,n)))
        cases[method]=rows
        raw.extend(rows)
    save('04_first_patrol_samples',raw)
    write_json('04_first_patrol',{'strategies':{m:summarize(r) for m,r in cases.items()},
               'delta_milp_minus_heuristic':{m:paired(cases['milp'],r,METRICS) for m,r in cases.items() if m!='milp'}})
    log('Finished first-patrol methods')

def fleet_study(smoke):
    fives = configurations(5,8)
    calibration_n=2 if smoke else 12
    eval_per_layout=2 if smoke else 20
    tuning_layouts=LAYOUTS[:1] if smoke else (20261128,20261129)
    holdout_layouts=LAYOUTS[:1] if smoke else LAYOUTS
    random = Random(2417)
    weights_grid=[DEFAULT,(2.,.5,.3,.25)]+[
        tuple(round(random.uniform(lo,hi),4) for lo,hi in ((.5,4),(.1,3),(.05,1.5),(.1,4)))
        for _ in range(2 if smoke else 14)]
    legacy=FIXED
    counts=[]
    selected={}
    study=fives[:2] if smoke else fives
    for mode in ('local','cross_greedy','cfa_prediction'):
        best=None
        for index,fleet in enumerate(study):
            if smoke and index>0:
                break
            possible=weights_grid if mode=='cfa_prediction' else [DEFAULT]
            for weights in possible:
                rows=simulate_evaluation(5,fleet,mode,weights,tuning_layouts,calibration_n,16000)
                metrics=summarize(rows)
                scored=(selection(metrics),fleet,weights)
                counts.append(dict(mode=mode,fleet='-'.join(map(str,fleet)),weights=str(weights),
                                   score=scored[0],**metrics))
                if best is None or scored<best:
                    best=scored
            if (index+1)%5==0:
                log(f'5-station calibration {mode}: {index+1}/{len(study)}')
        _,fleet,weights=best
        selected[mode]=(fleet,weights)
    save('05_five_station_calibration',counts)
    write_json('05_five_station_selection',{'legal_configs':len(fives),'sampled_weight_vectors':len(weights_grid),
               'selected':selected,'calibration_layouts':tuning_layouts})

    raw=[]
    systems={}
    for name,fleet,method,mode,weights in (
          ('conventional',legacy,'risk','local',DEFAULT),
          ('cross_station',selected['cross_greedy'][0],'milp','cross_greedy',DEFAULT),
          ('proposed',selected['cfa_prediction'][0],'milp','cfa_prediction',selected['cfa_prediction'][1]),
          ('optimized_local',selected['local'][0],'milp','local',DEFAULT)):
        rows=[]
        for j,layout in enumerate(holdout_layouts):
            rows.extend(sample(5,fleet,layout,method,mode,weights,cohort(40000+j*eval_per_layout,eval_per_layout)))
        systems[name]=rows
        raw.extend(dict(system=name,**r) for r in rows)
    save('01_end_to_end_samples',raw)
    write_json('01_end_to_end',{'designs':{m:{'fleet':r[0]['fleet'],'mode':r[0]['mode'],'patrol':r[0]['method']}
                                         for m,r in systems.items()},
                  'systems':{m:summarize(r) for m,r in systems.items()},
                  'patrol_on_time_ci95':{m:wilson([r['first巡_on_time'] for r in rr]) for m,rr in systems.items()},
                  'delta_proposed_minus_baseline':{m:paired(systems['proposed'],r,METRICS)
                                                 for m,r in systems.items() if m!='proposed'}})
    log('Finished system comparisons')

def search(count, total, algorithm, seed, budget, smoke):
    rng=Random(seed)
    domain=configurations(count,total)
    domain_set=set(domain)
    warm=tuple(total//count + int(i<total%count) for i in range(count))
    known={}
    history=[]
    scales=np.array([3.5,2.9,1.45,4.])
    def random_weights():
        return tuple(round(rng.uniform(lo,hi),4) for lo,hi in ((.5,4),(.1,3),(.05,1.5),(.1,4)))
    def random_neighbor(x):
        fleet,weights=x
        result=list(fleet)
        i,j=rng.sample(range(count),2)
        result[i]-=1
        result[j]+=1
        if tuple(result) in domain_set:
            fleet=tuple(result)
        if rng.random()<.5:
            k=rng.randrange(4)
            lo,hi=((.5,4),(.1,3),(.05,1.5),(.1,4))[k]
            w=list(weights)
            w[k]=round(min(hi,max(lo,w[k]+rng.gauss(0,.15*(hi-lo)))),4)
            weights=tuple(w)
        return fleet,weights
    def features(candidates):
        return np.array([(*np.array(f,dtype=float)/2,*np.array(w)/scales)
                         for f,w in candidates])
    def kernel(left,right):
        a=np.abs(left[:,None,:]-right[None,:,:])
        return np.exp(-a[:,:,:count].mean(axis=-1)*5-2*np.sum(a[:,:,count:]**2,axis=-1))
    incumbent=(warm,DEFAULT)
    n=2 if smoke else 10
    for iteration in range(budget):
        if iteration==0:
            candidate=incumbent
        elif algorithm=='random' or iteration<=2:
            candidate=(rng.choice(domain),random_weights())
        elif algorithm=='local':
            candidate=random_neighbor(incumbent)
        else:
            candidates=list(dict.fromkeys(
                [(rng.choice(domain),random_weights()) for _ in range(96)]+
                [random_neighbor(incumbent) for _ in range(64)]))
            candidates=[x for x in candidates if x not in known]
            train=features(list(known))
            test=features(candidates)
            scores=np.array(list(known.values()))
            average=scores.mean()
            spread=max(scores.std(),1e-3)
            chol=np.linalg.cholesky(kernel(train,train)+np.eye(len(train))*1e-4)
            covariance=kernel(train,test)
            alpha=np.linalg.solve(chol.T,np.linalg.solve(chol,(scores-average)/spread))
            mean=covariance.T@alpha
            variance=np.maximum(1.-np.sum(np.linalg.solve(chol,covariance)**2,axis=0),1e-9)
            deviation=np.sqrt(variance)
            improvement=(scores.min()-average)/spread-mean
            z=improvement/deviation
            ei=improvement*ndtr(z)+deviation*np.exp(-.5*z*z)/math.sqrt(2*math.pi)
            candidate=candidates[int(np.argmax(ei))]
        while candidate in known:
            candidate=(rng.choice(domain),random_weights()) if algorithm!='local' else random_neighbor(incumbent)
        fleet,weights=candidate
        # Common tuning cases across all methods and search repetitions.
        rows=simulate_evaluation(count,fleet,'cfa_prediction',weights,(20261127,),n,18000)
        metrics=summarize(rows)
        known[candidate]=selection(metrics)
        incumbent=min(known,key=known.get)
        history.append(dict(evaluation=iteration+1,objective=known[candidate],
                            best_so_far=known[incumbent], fleet='-'.join(map(str,fleet)),
                            weights=str(weights),**metrics))
    return incumbent,history

def extension(smoke):
    output={}
    history=[]
    rows=[]
    budgets=4 if smoke else 24
    for size,total in ((6,10),(8,13)):
        comparisons={}
        for algorithm in ('bo','random','local'):
            tests=[]
            for rep in range(1 if smoke else 3):
                began=perf_counter()
                selected, trace=search(size,total,algorithm,9431+rep,budgets,smoke)
                fleet,weights=selected
                execution=perf_counter()-began
                metrics=simulate_evaluation(size,fleet,'cfa_prediction',weights,
                                            LAYOUTS[:1] if smoke else LAYOUTS,
                                            2 if smoke else 10,50000)
                history.extend(dict(stations=size,algorithm=algorithm,rep=rep,**r) for r in trace)
                rows.extend(dict(stations=size,algorithm=algorithm,rep=rep,**r) for r in metrics)
                tests.append(dict(fleet=fleet,weights=weights,tuning_objective=trace[-1]['best_so_far'],
                                  seconds=execution,metrics=summarize(metrics)))
            comparisons[algorithm]=tests
            log(f'Finished {size}-station {algorithm}: {len(tests)} searches')
        output[size]={'legal_configurations':len(configurations(size,total)),
                      'drones':total,'budget':budgets,'methods':comparisons}
        save('05_extension_search_trace',history)
        save('05_extension_holdout_samples',rows)
        write_json('05_extension',output)

def compact():
    for file,key in (('01_end_to_end','systems'),('03_landing','strategies'),('04_first_patrol','strategies')):
        data=json.loads((RESULT/(file+'.json')).read_text())
        log(file)
        for label,d in data[key].items():
            chosen={k:round(d[k],3) for k in ('closure_min','patrol_delay_min','first巡_on_time',
                    'first巡_max_min','extra_flight_min','verification_wait_min','high_priority_discovery_min')
                    if k in d}
            log(f'{label}: {chosen}')
    data=json.loads((RESULT/'02_prediction.json').read_text())
    log('02_prediction')
    for label,d in data.items():
        measures=d['delta_full_minus_no_prediction']['closure_min']
        decisions=d['strategies']['cfa_prediction']
        log(f"{label}: delta={measures['difference']:.3f}, CI={measures['ci95']}, switched={decisions.get('changed_choice')}/{decisions.get('decision_states')}")
    data=json.loads((RESULT/'05_extension.json').read_text())
    log('05_extension')
    for label,d in data.items():
        log(f"{label} stations: "+str({algorithm:round(float(np.mean([r['metrics']['closure_min'] for r in reps])),3)
                                        for algorithm,reps in d['methods'].items()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--summary',action='store_true')
    args=parser.parse_args()
    if args.smoke:
        RESULT=Path('smoke_results')
        RESULT.mkdir(exist_ok=True)
    if not args.summary:
        started=perf_counter()
        run_validation(args.smoke)
        fleet_study(args.smoke)
        extension(args.smoke)
        log(f'All five experiments completed in {perf_counter()-started:.2f}s')
    compact()
