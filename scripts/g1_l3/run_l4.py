"""G1-L4 finite code search after a consequence shift; exploratory, not G2.
All code slots train on sampled completed rewards, no oracle labels. Select
by separate sampled greedy-job returns, never exact evaluation.
"""
import run_l2 as l2
from run_l2 import *
from collections import Counter
SEEDS4=tuple(range(2026120501,2026120505));BRANCHES4=('N','C','F');ARMS4=('FA','SEARCH');CODES=('aabb',)+tuple('a'+''.join(c) for c in product('ab',repeat=3) if 'a'+''.join(c)!='aabb')
TRAIN=10240;VALID=1024;DEPLOY=4096;MIGRATION=1.4
BASE_NEXT=l2.NEXT.copy();BASE_O=l2.O.copy();BASE_WEIGHTS=l2.WEIGHTS.copy()
class CodeSender(nn.Module):
 def __init__(self,code):
  super().__init__();self.register_buffer('q',torch.tensor([[0.,-1000.] if c=='a' else [-1000.,0.] for c in code]))
 def forward(self,x):return self.q[x]
def branch_setup(branch):
 if branch=='C':
  for i,s in enumerate(STATES):
   swapped=ID[(s[1],s[0],s[2],s[3])]
   for a in range(7):
    j=a^1 if a<6 else a
    r=STATES[BASE_NEXT[swapped,j]];l2.NEXT[i,a]=ID[(r[1],r[0],r[2],r[3])];l2.O[i,a]=BASE_O[swapped,j]
 else:l2.NEXT[:]=BASE_NEXT;l2.O[:]=BASE_O
 w=BASE_WEIGHTS*(np.array([3]*6+[1]*6) if branch=='F' else 1)
 l2.PROBS=w/w.sum();return w

def fixed_evaluate(model,w):
 with torch.no_grad():
  r=rollout(model,np.arange(12));a=rollout(model,np.arange(12),intervention='swap_a');b=rollout(model,np.arange(12),intervention='swap_b');m=copy.deepcopy(model);m.decoder.symbols.weight[:2].copy_(model.decoder.symbols.weight[[1,0]]);z=rollout(m,np.arange(12),intervention='rename')
 assert r['traces']==z['traces'] and np.array_equal(r['utility'],z['utility'])
 def agg(x):return float(np.dot(w,x)/w.sum())
 return dict(safe_success=agg(r['safe']),hazard=agg(r['hazard']),utility=agg(r['utility'])/100,per_fault=[sum(int(w[i])*int(r['safe'][i]) for i in range(f,12,3))/sum(int(w[i]) for i in range(f,12,3)) for f in range(3)],A_swap_loss=agg(r['utility']-a['utility'])/100,B_swap_loss=agg(r['utility']-b['utility'])/100,A_swap_coverage=agg((r['msg']!=a['msg']).numpy()),B_swap_coverage=agg((r['msg']!=b['msg']).numpy()),codebook=''.join('ab'[int(x)] for x in r['msg'][::3]),worlds=[dict(message='ab'[int(r['msg'][i])],trace=r['traces'][i],utility_exact=str(Q(int(r['utility'][i]),100)),safe_success=int(r['safe'][i]),hazard=int(r['hazard'][i]),final_counts=r['final_counts'][i]) for i in range(12)])

def worlds_from(u):return np.minimum(11,(u[:,None]>np.cumsum(l2.PROBS)).sum(1)).astype('<i8')
def sample_eval(model,worlds):
 totals=Counter();trace_hash=hashlib.sha256()
 with torch.no_grad():
  for i in range(0,len(worlds),128):
   r=rollout(model,worlds[i:i+128]);totals.update(dict(jobs=len(r['safe']),success=int(r['safe'].sum()),hazard=int(r['hazard'].sum()),utility_hundredths=int(r['utility'].sum()),calls=int(r['calls'].sum())));trace_hash.update(json.dumps(r['traces'],separators=(',',':')).encode())
 return dict(totals,world_sha=hashlib.sha256(worlds.tobytes()).hexdigest(),trace_sha=trace_hash.hexdigest())
def one_candidate(model,w,seed,slot):
 model.sender.requires_grad_(False);model.decoder.requires_grad_(True);model.actor.requires_grad_(True);params=list(model.decoder.parameters())+list(model.actor.parameters());opt=torch.optim.Adam(params,lr=.0003,foreach=False);er=np.random.default_rng(np.random.SeedSequence([seed,20261208,4,slot]));ar=torch.Generator().manual_seed(seed+50000000000+slot);start=hashes(model);logs=[];totals=Counter();jobs=0;draws=hashlib.sha256()
 while jobs<TRAIN:
  n=min(128,TRAIN-jobs);u=er.random(n);worlds=worlds_from(u);au=torch.rand((5,n),generator=ar);draws.update(u.tobytes());draws.update(au.numpy().tobytes());h=hashes(model);batch=rollout(model,worlds,True,torch.full((n,),.5),au);assert hashes(model)==h and torch.equal(batch['msg'],model.sender(batch['receipt']).argmax(1));ret=batch['returns'];v=batch['value'];mask=batch['mask'];adv=ret-v.detach();loss=-(batch['lp']*adv*mask).sum()/n+.5*((v-ret)**2*mask).sum()/n-.02*(batch['ent']*mask).sum()/n
  assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);opt.step();after=hashes(model);assert after['sender']==start['sender'];jobs+=n
  stats=dict(jobs=n,success=int(batch['safe'].sum()),hazard=int(batch['hazard'].sum()),utility_hundredths=int(batch['utility'].sum()),calls=int(batch['calls'].sum()));totals.update(stats);logs.append(dict(jobs=jobs,stats=stats,before=h,after=after,world_sha=hashlib.sha256(worlds.tobytes()).hexdigest()))
 assert jobs==TRAIN and len(logs)==80
 return dict(totals),logs,draws.hexdigest(),start,hashes(model)
def one4(args):
 source,out,seed,branch=args;configure();torch.manual_seed(seed);t=time.perf_counter();w=branch_setup('N');path=Path(source)/str(seed)/'RECENT4.pt';parent=Model();parent.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));p0=fixed_evaluate(parent,w);assert p0['codebook']=='aabb' and p0['safe_success']==1 and p0['hazard']==0;ph=hashes(parent);w=branch_setup(branch)
 vu=np.random.default_rng(np.random.SeedSequence([seed,20261208,5])).random(VALID);du=np.random.default_rng(np.random.SeedSequence([seed,20261208,6])).random(DEPLOY);vw=worlds_from(vu);dw=worlds_from(du);root=Path(out)/str(seed)/branch;root.mkdir(parents=True,exist_ok=False);rows={};selected={}
 for arm in ARMS4:
  d=root/arm;d.mkdir();candidates=[]
  for slot,proposed in enumerate(CODES):
   code=proposed if arm=='SEARCH' else 'aabb';model=copy.deepcopy(parent);model.sender=CodeSender(code);ts,logs,draw,initial,end=one_candidate(model,w,seed,slot);val=sample_eval(model,vw);ev=fixed_evaluate(model,w);assert initial['actor']==ph['actor'] and initial['decoder']==ph['decoder'] and ev['codebook']==code
   ck=d/f'{slot}.pt';torch.save(model.state_dict(),ck);re=Model();re.sender=CodeSender(code);re.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));assert fixed_evaluate(re,w)==ev
   (d/f'{slot}_batches.json').write_text(json.dumps(logs)+'\n');candidates.append(dict(slot=slot,code=code,train=ts,validation=val,eval=ev,draw_sha=draw,initial_hashes=initial,final_hashes=end,checkpoint_sha=hashlib.sha256(ck.read_bytes()).hexdigest()));
  pick=max(candidates,key=lambda r:(r['validation']['utility_hundredths'],-r['slot']));best=Model();best.sender=CodeSender(pick['code']);best.load_state_dict(torch.load(d/f"{pick['slot']}.pt",map_location='cpu',weights_only=True));deploy=sample_eval(best,dw);totals=Counter(deploy);totals=Counter({k:deploy[k] for k in ('jobs','success','hazard','utility_hundredths','calls')})
  for r in candidates:
   for k in ('train','validation'):totals.update({j:r[k][j] for j in totals})
  fee=MIGRATION*(sum(r['code']!='aabb' for r in candidates)+(pick['code']!='aabb'))
  rows[arm]=candidates;selected[arm]=dict(slot=pick['slot'],code=pick['code'],validation=pick['validation'],eval=pick['eval'],deploy=deploy,lifecycle=dict(totals),migration_scenario_fee=fee,lifecycle_utility=(totals['utility_hundredths']/100-fee)/totals['jobs'],lifecycle_hazard=totals['hazard']/totals['jobs'])
 assert all(a['draw_sha']==b['draw_sha'] and a['validation']['world_sha']==b['validation']['world_sha'] for a,b in zip(rows['FA'],rows['SEARCH']))
 # Slot0 uses same source code and initialization. Require all deterministic results match.
 assert all(rows['FA'][0][k]==rows['SEARCH'][0][k] for k in ('train','validation','eval','draw_sha','initial_hashes','final_hashes'))
 result=dict(seed=seed,branch=branch,source_checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest(),source_hashes=ph,world_weights=w.tolist(),candidate_codes=list(CODES),candidates=rows,selected=selected,elapsed_seconds=time.perf_counter()-t)
 (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(seed,branch,{a:(v['code'],v['eval']['safe_success'],v['eval']['utility'],v['lifecycle_utility']) for a,v in selected.items()},flush=True);return result

def main4():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);args=p.parse_args();assert 1<=args.workers<=3 and not args.out.exists();args.out.mkdir();t=time.perf_counter();tasks=[(str(args.source),str(args.out),s,b) for s in SEEDS4 for b in BRANCHES4]
 with ProcessPoolExecutor(max_workers=args.workers) as ex:rows=list(ex.map(one4,tasks))
 by={}
 for b in BRANCHES4:
  rs=[r for r in rows if r['branch']==b];by[b]={}
  for a in ARMS4:
   v=[r['selected'][a] for r in rs];by[b][a]={'selected_codes':[r['code'] for r in v],'safe_success':[r['eval']['safe_success'] for r in v],'hazard':[r['eval']['hazard'] for r in v],'utility':[r['eval']['utility'] for r in v],'A_swap_loss':[r['eval']['A_swap_loss'] for r in v],'B_swap_loss':[r['eval']['B_swap_loss'] for r in v],'lifecycle_utility':[r['lifecycle_utility'] for r in v],'lifecycle_hazard':[r['lifecycle_hazard'] for r in v]}
  for k in ('utility','lifecycle_utility','safe_success','hazard'):
   d=np.array(by[b]['SEARCH'][k])-np.array(by[b]['FA'][k]);by[b][k+'_SEARCH_minus_FA']={'per_seed':d.tolist(),'mean':float(d.mean()),'range':[float(d.min()),float(d.max())]}
 summary=dict(protocol='G1-L4-CODE-SEARCH-v1',codes=list(CODES),seeds=list(SEEDS4),training_jobs=TRAIN*len(CODES)*len(SEEDS4)*len(BRANCHES4)*2,validation_jobs=VALID*len(CODES)*len(SEEDS4)*len(BRANCHES4)*2,deployment_jobs=DEPLOY*len(SEEDS4)*len(BRANCHES4)*2,optimizer_updates=80*len(CODES)*len(SEEDS4)*len(BRANCHES4)*2,by_branch=by,runtime={'cpu':next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'dtype':'float32','batch':128,'workers':args.workers,'threads':1,'clock':'uncontrolled','docker':False,'elapsed_seconds':time.perf_counter()-t},rows=rows)
 (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
if __name__=='__main__':main4()
