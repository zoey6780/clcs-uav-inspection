from dataclasses import dataclass
from pathlib import Path
from math import dist, atan2, log, erfc, sqrt, floor, ceil
import argparse
import csv
import json
import random
import os
import statistics
import time

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.stats import t as student_t

STATIONS = [(5,5), (2.5,2.5), (2.5,7.5), (7.5,2.5), (7.5,7.5)]
FLEET = (2,2,2,1,1)
CAPACITY = 3
MAP_SIDE = 10.
HORIZON = 60
WEIGHTS = (2., .5, .3, 1.)
DAY = 1440
SHIFT = 600
SPEED = 14 * 60 / 1000
EPS = 1e-7
RISK_PROBABILITY = {3:.30, 2:.15, 1:.05}
MODES = ('no_reflight','local','cross_greedy','cfa_no_prediction','cfa_prediction')

def travel(a,b):
    return dist(a,b)/SPEED

def operating(t):
    day = floor(t/DAY)
    return day*SHIFT + min(t-day*DAY, SHIFT)

def start_at(t,duration):
    day = floor(t/DAY)
    if t+duration <= day*DAY+SHIFT+EPS:
        return t
    return (day+1)*DAY

@dataclass(frozen=True)
class Point:
    id: int
    station: int
    xy: tuple
    risk: int

@dataclass(frozen=True)
class Flight:
    dest: int
    flight: float
    energy: float
    marks: tuple = ()

    @property
    def ready_after(self):
        return self.flight + self.energy*32/70

@dataclass
class Drone:
    station: int
    ready: float = 0.

def make_points(seed, concentrated=False):
    rng=random.Random(seed)
    points=[]
    for station in range(len(STATIONS)):
        if len(STATIONS)==5 and concentrated:
            highs=(1,2,1,8,8)[station]
        else:
            highs=4
        risks=[3]*highs+[2]*6+[1]*(14-highs)
        rng.shuffle(risks)
        for risk in risks:
            while True:
                xy=(MAP_SIDE*rng.random(),MAP_SIDE*rng.random())
                if min(range(len(STATIONS)),key=lambda k:dist(xy,STATIONS[k]))==station:
                    break
            points.append(Point(len(points),station,xy,risk))
    return points

def patrol(points):
    station=points[0].station
    current=STATIONS[station]
    flight=energy=0.
    marks=[]
    for p in points:
        leg=travel(current,p.xy)
        flight+=leg+2
        energy+=2*leg+5
        marks.append((p.id,flight))
        current=p.xy
    leg=travel(current,STATIONS[station])
    return Flight(station,flight+leg,energy+2*leg,tuple(marks))

def sortie_plan(points, method='milp'):
    plans=[]
    details=[]
    for station, origin in enumerate(STATIONS):
        local=[p for p in points if p.station==station]
        if method!='milp':
            routes=[]
            remaining=local.copy()
            while remaining:
                route=[]
                current=origin
                for _ in range(len(remaining)):
                    key=(lambda p:(-p.risk,dist(p.xy,current),p.id)) if method=='risk' else (lambda p:(dist(p.xy,current),p.id))
                    feasible=[p for p in remaining if patrol(route+[p]).energy<=70+EPS]
                    if not feasible:
                        break
                    chosen=min(feasible,key=key)
                    route.append(chosen)
                    remaining.remove(chosen)
                    current=chosen.xy
                assert route
                routes.append(patrol(route))
            plans.append(tuple(routes))
            details.append({'station':station+1,'sorties':len(routes)})
            continue
        _candidate_begin=time.perf_counter()
        order=sorted(local,key=lambda p:atan2(p.xy[1]-origin[1],p.xy[0]-origin[0]))
        forward=order+order
        reverse=order[::-1]*2
        sequences=[forward,reverse]
        for first in local:
            path=[first]
            other=[p for p in local if p!=first]
            while other:
                current=path[-1]
                chosen=min(other,key=lambda p:dist(p.xy,current.xy))
                path.append(chosen)
                other.remove(chosen)
            sequences.append(path)
        sequences.append(sorted(local,key=lambda p:(-p.risk,dist(p.xy,origin))))
        best={}
        by_id={p.id:p for p in local}
        for seq in sequences:
            for left in range(min(len(seq),len(local))):
                for right in range(left+1,min(len(seq),left+len(local))+1):
                    fl=patrol(seq[left:right])
                    if fl.energy>70+EPS:
                        break
                    key=frozenset(pid for pid,_ in fl.marks)
                    objective=8*fl.ready_after+sum(by_id[pid].risk*t for pid,t in fl.marks)
                    if key not in best or objective<best[key][0]:
                        best[key]=(objective,fl)
        cols=list(best.values())
        matrix=np.array([[float(p.id in key) for key in best] for p in local])
        CANDIDATE_TIMES.append(time.perf_counter()-_candidate_begin)
        opt=milp([x[0] for x in cols],integrality=np.ones(len(cols)),
                 bounds=Bounds(0,1),constraints=LinearConstraint(matrix,1,1),
                 options={'time_limit':15})
        if opt.x is None or opt.status not in (0,1):
            raise RuntimeError(f'Route MILP station {station} status {opt.status}')
        routes=[f for x,(_,f) in zip(opt.x,cols) if x>.5]
        ids=[pid for f in routes for pid,_ in f.marks]
        assert sorted(ids)==sorted(by_id)
        plans.append(tuple(sorted(routes,key=lambda f:
            -sum(by_id[pid].risk for pid,_ in f.marks)/f.ready_after)))
        details.append({'station':station+1,'candidate_routes':len(cols),'sorties':len(routes),'solver_status':int(opt.status)})
    return plans,details

def make_cases(points,seed,load_factor=1.):
    rng=random.Random(seed)
    cases={}
    for p in points:
        chance=rng.random()
        severe=rng.random()<.30
        median,sigma=(180,.40) if severe else (75,.35)
        duration=rng.lognormvariate(log(median),sigma)
        hover=rng.uniform(3,4)
        if chance < min(1.,load_factor*RISK_PROBABILITY[p.risk]):
            cases[p.id]=(severe,duration,hover)
    return cases

def refly(p,src,dest,hover):
    inbound=travel(STATIONS[src],p.xy)
    outbound=travel(p.xy,STATIONS[dest])
    return Flight(dest,inbound+hover+outbound,2*(inbound+outbound)+2.5*hover,
                  ((p.id,inbound+hover),))

def completion_probability(age,window,severe):
    median,sigma=(180,.40) if severe else (75,.35)
    def survival(x):
        return 1. if x<=0 else .5*erfc(log(x/median)/(sigma*sqrt(2)))
    return max(0.,min(1.,1-survival(age+window)/max(1e-300,survival(age))))

def simulate(points,plans,cases,mode,baseline=None):
    drones=[Drone(s) for s,n in enumerate(FLEET) for _ in range(n)]
    queues=[list(p) for p in plans]
    discovered={}
    closed={}
    inspected={}
    reserved=set()
    flights=[]
    now=0.
    pending=[]
    audit={'cross':0,'stay':0,'max_airborne_draw':0.,'decision_states':0,'changed_choice':0,'changed_drone':0,'changed_destination':0,'changed_launch_now':0}

    def launch(k,fl,tag):
        d=drones[k]
        src=d.station
        assert d.ready<=now+EPS and fl.energy<=70+EPS
        assert start_at(now,fl.flight)<=now+EPS
        if fl.dest!=src:
            assert sum(other.station==fl.dest for other in drones)<CAPACITY
        d.station=fl.dest
        d.ready=now+fl.ready_after
        flights.append((now,fl.flight,tag,src,fl.dest,fl.energy))
        audit['max_airborne_draw']=max(audit['max_airborne_draw'],fl.energy)
        if tag=='survey':
            pending.extend((now+when,'survey',pid) for pid,when in fl.marks)
        else:
            pending.extend((now+when,'closed',pid) for pid,when in fl.marks)
            reserved.update(pid for pid,_ in fl.marks)

    def project(state,other,forecast_routes=True):
        sim=[Drone(s,r) for s,r in state]
        finish={}
        survey={}
        for pid in other:
            p=points[pid]
            options=[]
            for k,d in enumerate(sim):
                if d.station==p.station:
                    fl=refly(p,p.station,p.station,cases[pid][2])
                    if fl.energy<=70+EPS:
                        begin=start_at(max(now,d.ready),fl.flight)
                        options.append((begin+fl.marks[0][1],k,begin+fl.ready_after))
            if options:
                end,k,newready=min(options)
                finish[pid]=end
                sim[k].ready=newready
            else:
                finish[pid]=now+DAY
        for s,routes in enumerate(queues):
            for fl in routes:
                options=[(start_at(max(now,d.ready),fl.flight),k)
                         for k,d in enumerate(sim) if d.station==s]
                if options:
                    begin,k=min(options)
                    sim[k].ready=begin+fl.ready_after
                else:
                    begin=now+DAY
                survey.update((pid,begin+at) for pid,at in fl.marks)
        capacity=[0.]*len(STATIONS)
        for d in sim:
            left=max(now,d.ready)
            if left<now+HORIZON:
                capacity[d.station]+=operating(now+HORIZON)-operating(left)
        return finish,survey,capacity

    while True:
        due=[r for r in pending if r[0]<=now+EPS]
        pending=[r for r in pending if r[0]>now+EPS]
        for when,kind,pid in sorted(due):
            if kind=='survey':
                assert pid not in inspected
                inspected[pid]=when
                if mode!='no_reflight' and pid in cases:
                    discovered[pid]=when
            else:
                assert pid not in closed and when>=discovered[pid]+cases[pid][1]-EPS
                closed[pid]=when
        if len(inspected)==len(points) and (mode=='no_reflight' or len(closed)==len(cases)):
            break
        if now>14*DAY:
            raise RuntimeError(f'Unfinished jobs: {mode}, inspections={len(inspected)}, closed={len(closed)}')

        released=[i for i,d in discovered.items() if i not in reserved and d+cases[i][1]<=now+EPS]
        released.sort(key=lambda i:operating(discovered[i]+cases[i][1])+(60 if cases[i][0] else 120))
        did_launch=False
        for pid in released:
            p=points[pid]
            _decision_begin=time.perf_counter()
            choices=[]
            for k,d in enumerate(drones):
                if mode=='local' and d.station!=p.station:
                    continue
                if d.station!=p.station and d.ready>now+EPS:
                    continue
                destinations=[d.station]
                if mode in ('cfa_prediction','cfa_no_prediction','cfa_stay','cross_greedy_stay') and d.station!=p.station:
                    if sum(o.station==p.station for o in drones)<CAPACITY:
                        destinations = [p.station] if mode=='cfa_stay' else destinations+[p.station]
                for dest in destinations:
                    if dest!=d.station and queues[d.station] and sum(o.station==d.station for o in drones)<=1:
                        continue
                    fl=refly(p,d.station,dest,cases[pid][2])
                    if fl.energy>70+EPS:
                        continue
                    begin=start_at(max(now,d.ready),fl.flight)
                    choices.append((k,begin,fl))
            if not choices:
                continue
            if mode.startswith('cfa'):
                other=[i for i in released if i!=pid]
                current=[(d.station,d.ready) for d in drones]
                _,plan_before,_=project(current,[])
                demand=[0.]*len(STATIONS)
                if mode in ('cfa_prediction','cfa_return','cfa_stay'):
                    for j,found in discovered.items():
                        if j in reserved or j in released or j in closed:
                            continue
                        pj=points[j]
                        probability=completion_probability(now-found,HORIZON,cases[j][0])
                        demand[pj.station]+=probability*refly(pj,pj.station,pj.station,3.5).ready_after
                def score(choice):
                    k,begin,fl=choice
                    end=begin+fl.marks[0][1]
                    updated=current.copy()
                    updated[k]=(fl.dest,begin+fl.ready_after)
                    predicted,survey,capacity=project(updated,other)
                    predicted[pid]=end
                    tardiness=sum(max(0.,operating(ct)-operating(discovered[j]+cases[j][1])
                                      -(60 if cases[j][0] else 120)) for j,ct in predicted.items())
                    tardiness+=sum(max(0.,ct-240) for ct in survey.values())
                    delay=sum(max(0.,min(ct,240)-plan_before[j]) for j,ct in survey.items())
                    gap=sum(max(0.,x-y) for x,y in zip(demand,capacity))
                    penalty,delay_weight,flight_weight,gap_weight=WEIGHTS
                    base=end-(discovered[pid]+cases[pid][1])+penalty*tardiness+delay_weight*delay+flight_weight*fl.flight
                    return base, gap_weight*gap
            else:
                def score(choice):
                    _,begin,fl=choice
                    return begin+fl.marks[0][1]
            if mode.startswith('cfa'):
                scored=[(c,*score(c)) for c in choices]
                chosen=min(scored,key=lambda z:(z[1]+z[2],z[0][1],z[0][0],z[0][2].dest))[0]
                if mode=='cfa_prediction':
                    shadow=min(scored,key=lambda z:(z[1],z[0][1],z[0][0],z[0][2].dest))[0]
                    audit['decision_states']+=1
                    audit['changed_choice']+=int(chosen!=shadow)
                    audit['changed_drone']+=int(chosen[0]!=shadow[0])
                    audit['changed_destination']+=int(chosen[2].dest!=shadow[2].dest)
                    audit['changed_launch_now']+=int((chosen[1]<=now+EPS)!=(shadow[1]<=now+EPS))
                k,begin,fl=chosen
            else:
                k,begin,fl=min(choices,key=lambda c:(score(c),c[1],c[0],c[2].dest))
            DECISION_TIMES.append(time.perf_counter()-_decision_begin)
            if begin<=now+EPS:
                if drones[k].station!=p.station:
                    audit['cross']+=1
                    audit['stay']+=int(fl.dest==p.station)
                launch(k,fl,'verify')
                did_launch=True
                break
        if did_launch:
            continue

        for k,d in enumerate(drones):
            if d.ready<=now+EPS and queues[d.station]:
                fl=queues[d.station][0]
                if start_at(now,fl.flight)<=now+EPS:
                    launch(k,queues[d.station].pop(0),'survey')
                    did_launch=True
        if did_launch:
            continue
        events=[when for when,_,_ in pending if when>now+EPS]
        events.extend(d.ready for d in drones if d.ready>now+EPS)
        events.extend(d+cases[i][1] for i,d in discovered.items()
                      if i not in reserved and d+cases[i][1]>now+EPS)
        events.append((floor(now/DAY)+1)*DAY)
        now=min(events)

    flight_total=sum(fl[1] for fl in flights)
    comparison={'closure_min':statistics.mean(closed.values()) if closed else None,
                'first巡_max_min':max(inspected.values()),
                'first巡_on_time':int(max(inspected.values())<=240),
                'patrol_delay_min':statistics.mean(max(0.,v-baseline[i]) for i,v in inspected.items()) if baseline else 0.,
                'reflight_in_shift':sum(v<=600 for v in closed.values())/len(cases) if closed else None,
                'flight_min':flight_total,'verification_wait_min':statistics.mean(closed[i]-discovered[i]-cases[i][1] for i in closed) if closed else None,
                'high_priority_inspection_min':statistics.mean(inspected[p.id] for p in points if p.risk==3),
                'high_priority_discovery_min':statistics.mean(inspected[i] for i in cases if points[i].risk==3) if any(points[i].risk==3 for i in cases) else None,
                'tasks':len(cases),'verified':len(closed),**audit}
    if baseline is not None:
        comparison['extra_flight_min']=flight_total-baseline.flight_total
    return comparison,inspected,closed,flights

class Baseline(dict):
    pass

