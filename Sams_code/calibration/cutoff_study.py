"""
cutoff_study.py - how the noise rule (machines.DEFAULT / DEFAULT_COMMON) was chosen.

Run from the Sams_code folder:   PYTHONPATH=. python calibration/cutoff_study.py
(about two minutes; it re-reads the .CPR files like run.py does.)

Method: 10-fold cross-validation by TRIAL (3 shuffles).  For each candidate rule, learn the arrows on
nine tenths of the recordings and score the held-out tenth: the mean of -log P(next | last) in nats per
event, where P comes from the kept arrows' training counts and 2% of the probability is spread
uniformly (so an arrow the rule wrongly removed costs log(1/0.02) instead of infinity).

Part 1  share cutoff x minimum number of recordings (the old 5% rule was one point on this grid).
Part 2  the per-node COVERAGE rule used for the common machines: keep a node's commonest exits until
        they account for X% of its departures.
Part 3  an order-2 Markov reference (last two behaviours), to show how much memory beyond one act matters.

Findings (see the write-up): any share cutoff made held-out prediction worse and the number of
recordings (1..10) hardly mattered; 99% coverage per node explains 99.5% (male) and 99.8% (female) of
held-out transitions.
"""
import os, random, math, itertools
from collections import Counter, defaultdict
from lfish.cpr import load_unique_sessions
from lfish.traces import build_traces
from lfish.machines import project
s,_=load_unique_sessions(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..",".."));tr,_=build_traces(s)
EPS=0.02
def arrows(T, theta, r):
    c=Counter();arr=Counter();dep=Counter();rec=defaultdict(set)
    for i,t in enumerate(T):
        for a,b in zip(t.symbols,t.symbols[1:]):
            c[(a,b)]+=1;arr[b]+=1;dep[a]+=1;rec[(a,b)].add(i)
    keep={k:n for k,n in c.items() if len(rec[k])>=r and max(n/arr[k[1]],n/dep[k[0]])>=theta}
    return keep,c
def score(T,keep,alph):
    out=Counter()
    for (a,b),n in keep.items(): out[a]+=n
    ll=0;N=0
    for t in T:
        for a,b in zip(t.symbols,t.symbols[1:]):
            u=1/len(alph)
            p=(1-EPS)*(keep.get((a,b),0)/out[a] if out[a] else u)+EPS*u
            ll+=-math.log(p);N+=1
    return ll,N
THETAS=[0,.01,.02,.03,.05,.08,.10]; RS=[1,2,3,5,10,20]
res={}
for role in "FM":
    T=project(tr,role); alph=sorted({x for t in T for x in t.symbols})
    tot=defaultdict(lambda:[0,0,0])
    for rep in range(3):
        idx=list(range(len(T)));random.Random(rep).shuffle(idx)
        folds=[idx[i::10] for i in range(10)]
        for f in folds:
            test=[T[i] for i in f]; train=[T[i] for i in idx if i not in set(f)]
            for th in THETAS:
                for r in RS:
                    keep,_=arrows(train,th,r)
                    ll,N=score(test,keep,alph)
                    x=tot[(th,r)];x[0]+=ll;x[1]+=N;x[2]+=len(keep)
    res[role]={k:(v[0]/v[1],v[2]/30) for k,v in tot.items()}
    print(role)
    print("theta\\r "+" ".join(f"{r:>12}" for r in RS))
    for th in THETAS:
        print(f"{th:>6.0%} "+" ".join(f"{res[role][(th,r)][0]:.4f}/{res[role][(th,r)][1]:4.0f}" for r in RS))
    b=min(res[role],key=lambda k:res[role][k][0]);print("best",b,res[role][b])


print('\n--- Part 2: per-node coverage ---')
def cover_keep(T, cov, r):
    c=Counter();rec=defaultdict(set)
    for i,t in enumerate(T):
        for a,b in zip(t.symbols,t.symbols[1:]):
            c[(a,b)]+=1;rec[(a,b)].add(i)
    by=defaultdict(list)
    for (a,b),n in c.items():
        if len(rec[(a,b)])>=r: by[a].append((n,b))
    keep={}
    for a,l in by.items():
        l.sort(reverse=True);tot=sum(n for n,_ in l);cum=0
        for n,b in l:
            if cum/tot>=cov: break
            keep[(a,b)]=n;cum+=n
    return keep
for role in "FM":
    T=project(tr,role);alph=sorted({x for t in T for x in t.symbols})
    tot=defaultdict(lambda:[0,0,0,0])
    for rep in range(3):
        idx=list(range(len(T)));random.Random(rep).shuffle(idx)
        for f in [idx[i::10] for i in range(10)]:
            fs=set(f);test=[T[i] for i in f];train=[T[i] for i in idx if i not in fs]
            for cov in (.80,.90,.95,.98,.99,.995,1.0):
                keep=cover_keep(train,cov,3);ll,N=score(test,keep,alph)
                hit=sum((a,b) in keep for t in test for a,b in zip(t.symbols,t.symbols[1:]))
                x=tot[cov];x[0]+=ll;x[1]+=N;x[2]+=len(keep);x[3]+=hit
    print(role,"coverage-per-node rule (r>=3): cov, heldout nats, arrows, heldout transitions explained")
    for cov,x in sorted(tot.items()):print(f"  {cov:.3f} {x[0]/x[1]:.4f} {x[2]/30:5.1f} {x[3]/x[1]:.4f}")
    # reference: share>=5% rule coverage
    T2=T
    keep,_=arrows(T2,.05,2)
    allc=Counter((a,b) for t in T2 for a,b in zip(t.symbols,t.symbols[1:]))
    print("  5% rule in-sample transitions explained:",round(sum(n for k,n in allc.items() if k in keep)/sum(allc.values()),4),"arrows",len(keep))


print('\n--- Part 3: order-2 Markov reference ---')
for role in "FM":
    T=project(tr,role);alph=sorted({x for t in T for x in t.symbols});u=1/len(alph)
    tot=[0,0,0,0]
    for rep in range(3):
        idx=list(range(len(T)));random.Random(rep).shuffle(idx)
        for f in [idx[i::10] for i in range(10)]:
            fs=set(f);test=[T[i] for i in f];train=[T[i] for i in idx if i not in fs]
            c1=Counter();o1=Counter();c2=Counter();o2=Counter()
            for t in train:
                s=t.symbols
                for a,b in zip(s,s[1:]):c1[(a,b)]+=1;o1[a]+=1
                for a,b,c in zip(s,s[1:],s[2:]):c2[(a,b,c)]+=1;o2[(a,b)]+=1
            for t in test:
                s=t.symbols
                for k,(a,b) in enumerate(zip(s,s[1:])):
                    p1=(1-EPS)*(c1[(a,b)]/o1[a] if o1[a] else u)+EPS*u
                    tot[0]+=-math.log(p1);tot[1]+=1
                    if k>=1:
                        z=s[k-1]
                        p2=(1-EPS)*(c2[(z,a,b)]/o2[(z,a)] if o2[(z,a)] else (c1[(a,b)]/o1[a] if o1[a] else u))+EPS*u
                        tot[2]+=-math.log(p2);tot[3]+=1
    # fair comparison: order-1 over same events as order-2 (k>=1) -> recompute simply report both
    print(role,"order-1",round(tot[0]/tot[1],4),"order-2 (events with 2 behaviours of history)",round(tot[2]/tot[3],4))
