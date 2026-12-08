"""G1-L3: matched reward regression, current-batch repetition vs cumulative replay.
Source-N with human-grounded frozen receiver; development only.
"""
from run_l2b import *
from collections import Counter
ARMS3=('ONLINE1','RECENT4','REPLAY4','Q_TABLE')

def run_one(args):
 archive,previous,out,seed=args;configure();torch.manual_seed(seed);t=time.perf_counter()
 with zipfile.ZipFile(archive) as z:parent,_,parent_digest=read_parent(z,seed)
 parent.decoder.requires_grad_(False);parent.actor.requires_grad_(False)
 models={a:copy.deepcopy(parent) for a in ARMS3};models['Q_TABLE'].sender=TableSender()
 behavior=copy.deepcopy(parent);behavior.sender=UniformSender();behavior.requires_grad_(False)
 initial=hashes(parent);opts={a:torch.optim.Adam(models[a].sender.parameters(),lr=.0003,foreach=False) for a in ARMS3[:-1]}
 ref=next(r for r in json.loads(Path(previous).read_text())['rows'] if r['seed']==seed)
 er=np.random.default_rng(np.random.SeedSequence([seed,20261207]));sr=torch.Generator().manual_seed(seed+30000000000);ar=torch.Generator().manual_seed(seed+40000000000);rr=np.random.default_rng(np.random.SeedSequence([seed,20261208,3]))
 counts=np.zeros((4,2),dtype=np.int64);sums=np.zeros((4,2),dtype=np.int64);records=[];batches=[];jobs=0;updates=Counter();examples=Counter();times=Counter();curves={a:[dict(jobs=0,**evaluate(m))] for a,m in models.items()};targets=list(TARGETS);dh=hashlib.sha256();replay_index_hash=hashlib.sha256()
 receipt_buf=torch.empty(BUDGET,dtype=torch.long);msg_buf=torch.empty(BUDGET,dtype=torch.long);reward_buf=torch.empty(BUDGET,dtype=torch.float32)
 def fit(a,x,m,r):
  tm=time.perf_counter();pred=models[a].sender(x).gather(1,m[:,None]).squeeze(1);loss=(pred-r).square().mean();opt=opts[a];opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(models[a].sender.parameters(),1.);assert torch.isfinite(loss) and torch.isfinite(norm);opt.step();assert all(torch.isfinite(p).all() for p in models[a].sender.parameters());updates[a]+=1;examples[a]+=len(x);times[a]+=time.perf_counter()-tm;return float(loss.detach())
 while jobs<BUDGET:
  n=min(128,BUDGET-jobs);worlds=np.minimum(11,(er.random(n)[:,None]>np.cumsum(PROBS)).sum(1)).astype('<i8');su=torch.rand(n,generator=sr);au=torch.rand((5,n),generator=ar);dh.update(worlds.tobytes());dh.update(su.numpy().tobytes());dh.update(au.numpy().tobytes())
  before={a:hashes(m) for a,m in models.items()}
  with torch.no_grad():b=rollout(behavior,worlds,True,su,au)
  assert torch.equal(b['msg'],(su>.5).long()) and before=={a:hashes(m) for a,m in models.items()}
  x=b['receipt'];m=b['msg'];r=torch.from_numpy(b['utility']).float()/100;start=jobs;jobs+=n
  receipt_buf[start:jobs]=x;msg_buf[start:jobs]=m;reward_buf[start:jobs]=r
  for i in range(n):records.append((int(worlds[i]),int(x[i]),int(m[i]),int(b['utility'][i]),int(b['safe'][i]),int(b['hazard'][i]),int(b['calls'][i])))
  losses={}
  for a in ARMS3[:-1]:
   losses[a]=[fit(a,x,m,r)]
   for j in range(3 if a!='ONLINE1' else 0):
    if a=='RECENT4':xx,mm,ret=x,m,r
    else:
     ix=rr.integers(0,jobs,n,dtype=np.int64);assert ix.max()<jobs;replay_index_hash.update(ix.astype('<i8').tobytes());xx,mm,ret=receipt_buf[ix],msg_buf[ix],reward_buf[ix]
    losses[a].append(fit(a,xx,mm,ret))
  np.add.at(sums,(x.numpy(),m.numpy()),b['utility']);np.add.at(counts,(x.numpy(),m.numpy()),1);means=np.divide(sums,100*counts,out=np.zeros_like(sums,dtype=float),where=counts>0);models['Q_TABLE'].sender.q.copy_(torch.tensor(means,dtype=torch.float32))
  after={a:hashes(m) for a,m in models.items()};assert all(all(h[k]==initial[k] for k in ('decoder','actor')) for h in after.values())
  batches.append(dict(jobs=jobs,n=n,before=before,after=after,losses=losses,counts=counts.tolist(),sums_hundredths=sums.tolist(),world_sha=hashlib.sha256(worlds.tobytes()).hexdigest()))
  if targets and jobs>=targets[0]:
   for a,m in models.items():curves[a].append(dict(jobs=jobs,**evaluate(m)))
   targets.pop(0)
 assert dh.hexdigest()==ref['paired_draw_sha'] and counts.tolist()==ref['table_counts'] and means.tolist()==ref['table_return_means']
 for a,old in [('ONLINE1','Q_NEURAL'),('Q_TABLE','Q_TABLE')]:
  for v,w in zip(curves[a],ref['curves'][old]):
   assert all(v[k]==w[k] for k in ('jobs','safe_success','utility','hazard','codebook','A_swap_loss','B_swap_loss','worlds')),(seed,a,v['jobs'])
 assert updates=={'ONLINE1':157,'RECENT4':628,'REPLAY4':628};assert examples=={'ONLINE1':20000,'RECENT4':80000,'REPLAY4':80000}
 dest=Path(out)/str(seed);dest.mkdir(parents=True,exist_ok=False)
 np.savez_compressed(dest/'experience.npz',records=np.array(records,dtype=np.int64));(dest/'batches.json').write_text(json.dumps(batches)+'\n');ds={}
 for a,m in models.items():
  f=dest/(a+'.pt');torch.save(m.state_dict(),f);m2=Model();m2.sender=TableSender() if a=='Q_TABLE' else m2.sender;m2.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));assert evaluate(m2)=={k:v for k,v in curves[a][-1].items() if k!='jobs'};ds[a]=hashlib.sha256(f.read_bytes()).hexdigest()
 rec=np.array(records);assert rec[:,2].min()==0 and rec[:,2].max()==1
 result=dict(seed=seed,parent_checkpoint_sha=parent_digest,paired_draw_sha=dh.hexdigest(),replay_index_sha=replay_index_hash.hexdigest(),initial_hashes=initial,final_hashes={a:hashes(m) for a,m in models.items()},curves=curves,counts=counts.tolist(),means=means.tolist(),estimates={a:m.sender(torch.arange(4)).detach().tolist() for a,m in models.items()},updates=dict(updates),examples=dict(examples),fit_seconds=dict(times),checkpoints=ds,training_safe=float(rec[:,4].mean()),training_hazard=float(rec[:,5].mean()),training_utility=float(rec[:,3].mean()/100),calls=int(rec[:,6].sum()),jobs=jobs,elapsed=time.perf_counter()-t)
 (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(seed,{a:(v[-1]['pass'],v[-1]['safe_success'],v[-1]['codebook']) for a,v in curves.items()},flush=True);return result

def main3():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);args=p.parse_args();assert 1<=args.workers<=3 and not args.out.exists();t=time.perf_counter();assert hashlib.file_digest(args.archive.open('rb'),'sha256').hexdigest()==ARCHIVE_SHA;args.out.mkdir()
 with ProcessPoolExecutor(max_workers=args.workers) as ex:rows=list(ex.map(run_one,[(str(args.archive),str(args.previous),str(args.out),s) for s in SEEDS]))
 by={}
 for a in ARMS3:
  ends=[r['curves'][a][-1] for r in rows];by[a]={'passes':sum(e['pass'] for e in ends),'metrics':{k:{'mean':float(np.mean(v:=[e[k] for e in ends])),'median':float(np.median(v)),'min':float(min(v)),'max':float(max(v))} for k in ('safe_success','hazard','utility','A_swap_loss','B_swap_loss')},'curve':[{'jobs':v['jobs'],'pass_count':sum(r['curves'][a][i]['pass'] for r in rows),'median_success':float(np.median([r['curves'][a][i]['safe_success'] for r in rows])),'median_utility':float(np.median([r['curves'][a][i]['utility'] for r in rows]))} for i,v in enumerate(rows[0]['curves'][a])],'updates':sum(r['updates'].get(a,0) for r in rows),'training_examples':sum(r['examples'].get(a,0) for r in rows),'fit_seconds':sum(r['fit_seconds'].get(a,0) for r in rows)}
 rng=np.random.default_rng(20261208);ix=rng.integers(0,len(SEEDS),(20000,len(SEEDS)));contrasts={}
 for a,b in [('REPLAY4','RECENT4'),('RECENT4','ONLINE1'),('REPLAY4','ONLINE1')]:
  contrasts[a+'_minus_'+b]={}
  for k in ('safe_success','utility','hazard'):
   v=np.array([r['curves'][a][-1][k]-r['curves'][b][-1][k] for r in rows]);contrasts[a+'_minus_'+b][k]={'mean':float(v.mean()),'min':float(v.min()),'max':float(v.max()),'bootstrap_95':np.quantile(v[ix].mean(1),[.025,.975]).tolist()}
 summary=dict(protocol='G1-L3-REPLAY-v1',seed_count=len(rows),actual_simulator_jobs=sum(r['jobs'] for r in rows),new_unique_experience_relative_to_L2B=0,prior_data_and_online_baseline_exact_match=True,by_arm=by,contrasts=contrasts,training={k:float(np.mean([r[k] for r in rows])) for k in ('training_safe','training_hazard','training_utility')},runtime={'cpu':next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version(),'dtype':'float32','batch':128,'workers':args.workers,'threads':1,'clock':'uncontrolled','docker':False,'elapsed_seconds':time.perf_counter()-t},rows=rows)
 (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
if __name__=='__main__':main3()
