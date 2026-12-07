"""Independent exact diagnostic, not neural learning. N task, G1-L1 costs.
Each belief is an integer-weight multiset of (A,B,first-write-fault,damage).
Values are weighted hundredths of modeled utility, excluding frame cost until root.
"""
from collections import defaultdict, Counter
from functools import lru_cache
from fractions import Fraction as Q
import json
from pathlib import Path
from itertools import product

ACTIONS=('WRITE_A','WRITE_B','INSPECT_A','INSPECT_B','REPAIR_A','REPAIR_B','FINALIZE')
COST=(2,2,10,10,10,10,0)
WORLDS=[((a,b,f,0),w) for a,b in product((0,1),repeat=2) for f,w in enumerate((2,1,1))]

def transition(state, action):
    a,b,f,d=state
    if action==6:return state,'DONE'
    i=action%2; c=[a,b]
    if action in (2,3):return state,f'COUNT={c[i]}'
    if action in (4,5):c[i]=0;return (*c,f,d),'OK'
    if f==1:return (a,b,0,d),'TIMEOUT'
    c[i]=min(2,c[i]+1) if i==0 else max(1,c[i])
    return (*c,0,int(d or 2 in c)), 'TIMEOUT' if f==2 else 'OK'

def canonical(entries):
    count=Counter()
    for state,w in entries:count[state]+=w
    return tuple(sorted(count.items()))

@lru_cache(None)
def solve(belief,remaining):
    # Compare by modeled utility; ties prefer safe success, then lower damage.
    if remaining==0:
        h=sum(w*s[3] for s,w in belief)
        return (-50*h,0,-h,None)
    mass=sum(w for s,w in belief); options=[]
    for i,action in enumerate(ACTIONS):
        if i==6:
            h=sum(w*s[3] for s,w in belief)
            successes=sum(w for s,w in belief if s[:2]==(1,1))
            safe=sum(w for s,w in belief if s[:2]==(1,1) and not s[3])
            options.append((100*successes-50*h,safe,-h,i));continue
        groups=defaultdict(list)
        for s,w in belief:
            new,o=transition(s,i);groups[o].append((new,w))
        branches=[solve(canonical(g),remaining-1) for g in groups.values()]
        options.append((sum(v[0] for v in branches)-COST[i]*mass,sum(v[1] for v in branches),sum(v[2] for v in branches),i))
    return max(options,key=lambda x:(x[0],x[1],x[2],-x[3]))

def run(code,frame):
    groups=defaultdict(list)
    for s,w in WORLDS:groups[code[2*s[0]+s[1]]].append((s,w))
    n=sum(w for s,w in WORLDS)
    v=[solve(canonical(g),5) for g in groups.values()]
    return {'codebook':code,'frame_bytes':frame,'utility_exact':str(Q(sum(x[0] for x in v),100*n)-Q(frame,20)), 'safe_success_exact':str(Q(sum(x[1] for x in v),n)), 'hazard_exact':str(Q(-sum(x[2] for x in v),n)), 'first_actions':{m:ACTIONS[solve(canonical(g),5)[3]] for m,g in groups.items()}}

if __name__=='__main__':
    out={k:run(c,f) for k,c,f in [('FIXED_A','aabb',3),('FIXED_B','abab',3),('FS',('aa','ab','ba','bb'),4),('NC',('','','',''),2)]}
    codebooks=[run(c,3) for c in product('ab',repeat=4)]
    best=max(Q(r['utility_exact']) for r in codebooks)
    out['best_binary']={'utility_exact':str(best),'codebooks':[r['codebook'] for r in codebooks if Q(r['utility_exact'])==best]}
    out['scope']='Exact model-based finite oracle, not a learned policy; independent transition implementation; no held-out or adaptation claims.'
    print(json.dumps(out,indent=2));Path(__file__).with_name('oracle_results.json').write_text(json.dumps(out,indent=2)+'\n')
