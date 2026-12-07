"""G1-L2-WARM-v1: reward-only acquisition with pretrained fixed-A receiver.
Local independent, checkpoint-compatible implementation; not full G1/G2.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]='1'
import argparse, copy, hashlib, io, json, platform, time, zipfile, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
from collections import defaultdict
from fractions import Fraction as Q
import numpy as np
import torch
from torch import nn
from finite_oracle import transition, WORLDS, ACTIONS, COST
ARMS={'S_ONLY':('sender',),'JOINT_WARM':('sender','decoder','actor'),'RECEIVER_ONLY':('decoder','actor'),'FROZEN':()}
SEEDS=tuple(range(2026120501,2026120513)); BUDGET=20000; TARGETS=(2000,5000,10000,20000)
ARCHIVE_SHA='9c325caf8a90ade80c54765344cd9bd2abafc3c2a911e7bbb34807a82bac35fd'
OBS=('START','OK','TIMEOUT','COUNT=0','COUNT=1','COUNT=2','DONE')
WEIGHTS=np.array([w for s,w in WORLDS],dtype=np.int64); PROBS=WEIGHTS/WEIGHTS.sum()
STATES=list(product(range(3),range(3),range(3),range(2))); ID={s:i for i,s in enumerate(STATES)}
NEXT=np.empty((len(STATES),7),np.int64); O=NEXT.copy()
for i,s in enumerate(STATES):
 for j in range(7):
  ns,o=transition(s,j);NEXT[i,j]=ID[ns];O[i,j]=OBS.index(o)
S=np.array(STATES); INIT=np.array([ID[s] for s,w in WORLDS]); COSTS=np.array(COST)/100

def configure():
 torch.set_num_threads(1)
 try:torch.set_num_interop_threads(1)
 except RuntimeError:assert torch.get_num_interop_threads()==1
 torch.use_deterministic_algorithms(True)
class Sender(nn.Module):
 def __init__(self):
  super().__init__();self.receipts=nn.Embedding(4,32);self.output=nn.Linear(32,2)
 def forward(self,x):return self.output(torch.tanh(self.receipts(x)))
class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.symbols=nn.Embedding(3,16);self.output=nn.Linear(32,32)
 def forward(self,x):return torch.tanh(self.output(self.symbols(x).flatten(1)))
class Actor(nn.Module):
 def __init__(self):
  super().__init__();self.previous_action=nn.Embedding(8,16);self.public_observation=nn.Embedding(7,16);self.memory=nn.GRUCell(65,160);self.actions=nn.Linear(160,7);self.value=nn.Linear(160,1)
 def forward(self,d,a,o,r,h):
  h=self.memory(torch.cat((d,self.previous_action(a),self.public_observation(o),r),1),h);return self.actions(h),self.value(h).squeeze(1),h
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.sender=Sender();self.decoder=Decoder();self.actor=Actor()
def hashes(model):
 out={}
 for name in ('sender','decoder','actor'):
  h=hashlib.sha256()
  for k,t in sorted(getattr(model,name).state_dict().items()):h.update(k.encode());h.update(str(tuple(t.shape)).encode());h.update(t.detach().contiguous().numpy().tobytes())
  out[name]=h.hexdigest()
 return out
def sample(p,u):return (u[:,None]>p.cumsum(1)).sum(1).clamp_max(p.shape[1]-1)
def frame(ids):
 # Version/length/ASCII framing, then separate receiver IDs; no gradients.
 f=torch.stack((torch.zeros_like(ids),torch.ones_like(ids),ids+97),1).to(torch.uint8)
 return torch.stack((f[:,2].long()-97,torch.full_like(ids,2)),1)

def rollout(model,worlds,training=False,su=None,au=None,intervention='none',fixed_a=False):
 n=len(worlds);receipt=torch.tensor(worlds//3); state=INIT[worlds].copy(); active=np.ones(n,bool); succ=np.zeros(n,bool); counts=np.zeros(n,np.int64); utility=np.zeros(n,np.int64); traces=[[] for _ in worlds]
 inp=receipt ^ (2 if intervention=='swap_a' else 1 if intervention=='swap_b' else 0)
 sl=model.sender(inp).log_softmax(1); sp=sl.exp(); msg=inp//2 if fixed_a else sample(sp,su) if training else sp.argmax(1)
 selected=sl.gather(1,msg[:,None]).squeeze(1); se=-(sp*sl).sum(1)
 if intervention=='rename':msg=1-msg
 d=model.decoder(frame(msg.detach()));h=torch.zeros(n,160);a=torch.full((n,),7);o=torch.zeros(n,dtype=torch.long)
 lps=[]; vals=[]; ents=[]; masks=[]; rewards=[]
 for k in range(5):
  logits,v,h=model.actor(d,a,o,torch.full((n,1),(5-k)/5),h);lp=logits.log_softmax(1);p=lp.exp();a=sample(p,au[k]) if training else p.argmax(1);act=a.detach().numpy()
  before=active.copy();new=NEXT[state,act];obs=O[state,act].copy();obs[~before]=6;state=np.where(before,new,state);counts+=before
  final=before&(act==6);succ|=final&(S[state,0]==1)&(S[state,1]==1);end=final|(before&(counts==5));active&=~end
  r=-np.array(COST,dtype=np.int64)[act]*before+100*(final&succ)-50*(end&(S[state,3]==1))
  if k==0:r-=15
  utility+=r
  if not training:
   for i in np.where(before)[0]:traces[i].append({'action':ACTIONS[act[i]],'observation':OBS[obs[i]]})
  o=torch.from_numpy(obs);lps.append(lp.gather(1,a[:,None]).squeeze(1));vals.append(v);ents.append(-(p*lp).sum(1));masks.append(torch.from_numpy(before).float());rewards.append(torch.from_numpy(r).float()/100)
 assert not active.any()
 rt=torch.stack(rewards);ret=rt.flip((0,)).cumsum(0).flip((0,));haz=S[state,3].astype(bool)
 return dict(receipt=receipt,msg=msg.detach(),sender_lp=selected,sender_entropy=se,lp=torch.stack(lps),value=torch.stack(vals),ent=torch.stack(ents),mask=torch.stack(masks),returns=ret,success=succ,safe=succ&~haz,hazard=haz,utility=utility,traces=traces,final_counts=S[state,:2].tolist(),calls=counts)

def evaluate(model,fixed_a=False):
 with torch.no_grad():
  a=rollout(model,np.arange(12),fixed_a=fixed_a);b=rollout(model,np.arange(12),intervention='swap_a',fixed_a=fixed_a);c=rollout(model,np.arange(12),intervention='swap_b',fixed_a=fixed_a)
  m=copy.deepcopy(model);m.decoder.symbols.weight[:2].copy_(model.decoder.symbols.weight[[1,0]]);d=rollout(m,np.arange(12),intervention='rename',fixed_a=fixed_a)
 assert a['traces']==d['traces'] and np.array_equal(a['utility'],d['utility'])
 def agg(x):return float(np.dot(WEIGHTS,x)/16)
 def loss(x):return agg(a['utility']-x['utility'])/100
 def cov(x):return agg((a['msg']!=x['msg']).numpy())
 out=dict(safe_success=agg(a['safe']),hazard=agg(a['hazard']),utility=agg(a['utility'])/100,per_fault=[float(a['safe'][f::3].mean()) for f in range(3)],A_swap_loss=loss(b),A_swap_coverage=cov(b),B_swap_loss=loss(c),B_swap_coverage=cov(c),codebook=''.join('ab'[i] for i in a['msg'][::3].tolist()),entropy=agg(a['sender_entropy'].numpy()),rename_pass=True,worlds=[dict(message='ab'[a['msg'][i]],trace=a['traces'][i],utility_exact=str(Q(int(a['utility'][i]),100)),safe_success=int(a['safe'][i]),hazard=int(a['hazard'][i]),final_counts=a['final_counts'][i]) for i in range(12)])
 out['pass']=min(out['per_fault'])>=.95 and out['hazard']==0 and out['A_swap_coverage']==1 and out['A_swap_loss']>=.02
 return out

def read_parent(z,seed):
 p=f'FIXED_A/{seed}/';data=z.read(p+'checkpoint_080000.pt');record=json.loads(z.read(p+'result_080000.json')); assert hashlib.sha256(data).hexdigest()==record['checkpoint_sha256']; ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True);assert ck['jobs']==80000 and ck['seed']==seed and ck['arm']=='FIXED_A'
 m=Model().float();m.load_state_dict(ck['model']);assert hashes(m)==record['parameter_hashes'];assert hashes(m)['sender']==ck['initial_hashes']['sender'];ev=evaluate(m,True);orig=json.loads(z.read(p+'evaluation_080000.json'))
 for x,y in zip(ev['worlds'],orig['worlds']):assert all(x[k]==y[k] for k in ('message','trace','utility_exact','safe_success','hazard','final_counts'))
 return m,ev,record['checkpoint_sha256']

def one(args):
 archive,out,seed,arm=args;configure();torch.manual_seed(seed);t=time.perf_counter()
 with zipfile.ZipFile(archive) as z:model,parent,parent_digest=read_parent(z,seed)
 start=hashes(model);trainable=ARMS[arm]
 for name in ('sender','decoder','actor'):getattr(model,name).requires_grad_(name in trainable)
 params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.Adam(params,lr=.0003,foreach=False) if params else None
 er=np.random.default_rng(np.random.SeedSequence([seed,20261207]));sr=torch.Generator().manual_seed(seed+30000000000);ar=torch.Generator().manual_seed(seed+40000000000);baseline=torch.zeros(4)
 curve=[dict(jobs=0,**evaluate(model))];jobs=0;logs=[];draw_hash=hashlib.sha256();targets=list(TARGETS)
 while jobs<BUDGET:
  n=min(128,BUDGET-jobs);worlds=np.minimum(11,(er.random(n)[:,None]>np.cumsum(PROBS)).sum(1)).astype('<i8');su=torch.rand(n,generator=sr);au=torch.rand((5,n),generator=ar);draw_hash.update(worlds.tobytes());draw_hash.update(su.numpy().tobytes());draw_hash.update(au.numpy().tobytes());before=hashes(model)
  batch=rollout(model,worlds,True,su,au);assert hashes(model)==before
  if opt:
   ret=batch['returns'];v=batch['value'];mask=batch['mask'];adv=ret-v.detach();loss=torch.tensor(0.)
   if 'actor' in trainable:loss=loss-(batch['lp']*adv*mask).sum()/n+.5*((v-ret)**2*mask).sum()/n-.02*(batch['ent']*mask).sum()/n
   if 'sender' in trainable:loss=loss-(batch['sender_lp']*(ret[0].detach()-baseline[batch['receipt']])).mean()-.02*batch['sender_entropy'].mean()
   assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);opt.step();assert all(torch.isfinite(p).all() for p in params)
  with torch.no_grad():
   for i in range(4):
    seen=batch['receipt']==i
    if seen.any():baseline[i]=.9*baseline[i]+.1*batch['returns'][0][seen].mean()
  after=hashes(model);assert all(after[k]==start[k] for k in start if k not in trainable)
  jobs+=n;logs.append(dict(jobs=jobs,batch_size=n,mean_reward=float(batch['utility'].mean()/100),safe_success=float(batch['safe'].mean()),hazard=float(batch['hazard'].mean()),before=before,after=after,world_sha=hashlib.sha256(worlds.tobytes()).hexdigest(),calls=int(batch['calls'].sum())))
  if targets and jobs>=targets[0]:curve.append(dict(jobs=jobs,**evaluate(model)));targets.pop(0)
 dest=Path(out)/arm/str(seed);dest.mkdir(parents=True,exist_ok=False);torch.save({'model':model.state_dict(),'arm':arm,'seed':seed,'jobs':jobs},dest/'final.pt');reloaded=Model();reloaded.load_state_dict(torch.load(dest/'final.pt',weights_only=True)['model']);assert evaluate(reloaded)=={k:v for k,v in curve[-1].items() if k!='jobs'}
 result=dict(seed=seed,arm=arm,jobs=jobs,updates=len(logs) if opt else 0,trainable_parameters=sum(p.numel() for p in params),start_hashes=start,end_hashes=hashes(model),paired_draw_sha=draw_hash.hexdigest(),parent_checkpoint_sha=parent_digest,parent_fixed_a_utility=parent['utility'],elapsed_seconds=time.perf_counter()-t,curve=curve,checkpoint_sha256=hashlib.sha256((dest/'final.pt').read_bytes()).hexdigest(),calls=sum(x['calls'] for x in logs),message_bytes=jobs*3)
 (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n');(dest/'batches.json').write_text(json.dumps(logs)+'\n');print(seed,arm,curve[-1]['safe_success'],curve[-1]['utility'],curve[-1]['codebook'],flush=True);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);args=p.parse_args();assert 1<=args.workers<=3;assert not args.out.exists();args.out.mkdir(parents=True);t=time.perf_counter()
 assert hashlib.file_digest(args.archive.open('rb'),'sha256').hexdigest()==ARCHIVE_SHA
 with zipfile.ZipFile(args.archive) as z:
  manifest=json.loads(z.read('artifact_manifest.json'));assert len(manifest)==821 and set(z.namelist())==set(manifest)|{'artifact_manifest.json','l1_audit.json'}
  for n,v in manifest.items():b=z.read(n);assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256'],n
  assert json.loads(z.read('l1_audit.json'))['passed']
 tasks=[(str(args.archive),str(args.out),s,a) for s in SEEDS for a in ARMS]
 with ProcessPoolExecutor(max_workers=args.workers) as ex:rows=list(ex.map(one,tasks))
 for s in SEEDS:
  r=[x for x in rows if x['seed']==s];assert len(r)==4 and len({x['paired_draw_sha'] for x in r})==1 and all(x['start_hashes']==r[0]['start_hashes'] for x in r)
 by={a:[x for x in rows if x['arm']==a] for a in ARMS};summary={}
 for a,rs in by.items():
  final=[r['curve'][-1] for r in rs];summary[a]={'passes':sum(x['pass'] for x in final),'metrics':{k:{'median':float(np.median(v:=[x[k] for x in final])),'min':float(min(v)),'max':float(max(v)),'mean':float(np.mean(v))} for k in ('safe_success','utility','hazard','A_swap_loss','A_swap_coverage','B_swap_loss','entropy')},'curve':[{'jobs':r['jobs'],'safe_success':float(np.median([x['curve'][i]['safe_success'] for x in rs])),'utility':float(np.median([x['curve'][i]['utility'] for x in rs]))} for i,r in enumerate(rs[0]['curve'])]}
 rng=np.random.default_rng(20261207);draw=rng.integers(0,12,(20000,12));contrast={}
 for ctrl in ('RECEIVER_ONLY','JOINT_WARM','FROZEN'):
  contrast[ctrl]={}
  for k in ('safe_success','utility','hazard'):
   v=np.array([a['curve'][-1][k]-b['curve'][-1][k] for a,b in zip(by['S_ONLY'],by[ctrl])]);contrast[ctrl][k]={'mean':float(v.mean()),'range':[float(v.min()),float(v.max())],'bootstrap_95':np.quantile(v[draw].mean(1),[.025,.975]).tolist()}
 info=dict(protocol='G1-L2-WARM-v1',parent_archive_sha256=ARCHIVE_SHA,manifest_verified=821,completed_jobs=sum(x['jobs'] for x in rows),optimizer_updates=sum(x['updates'] for x in rows),runtime={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'cpu':next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'threads_per_worker':1,'workers':args.workers,'dtype':'float32','batch':128,'clock':'uncontrolled','docker':False,'elapsed_seconds':time.perf_counter()-t},by_arm=summary,contrasts_S_ONLY_minus=contrast,rows=rows)
 (args.out/'summary.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps({k:v for k,v in info.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':main()
