"""G1-L2B-UNIFORM-Q-v1. Shared uniformly sampled completed-job reward stream."""
from run_l2 import *
class UniformSender(nn.Module):
 def forward(self,x): return torch.zeros(len(x),2)
class TableSender(nn.Module):
 def __init__(self): super().__init__();self.register_buffer('q',torch.zeros(4,2))
 def forward(self,x): return self.q[x]

def one_q(args):
 archive,out,seed=args;configure();torch.manual_seed(seed);t=time.perf_counter()
 with zipfile.ZipFile(archive) as z:model,parent,parent_digest=read_parent(z,seed)
 model.decoder.requires_grad_(False);model.actor.requires_grad_(False);n_model=model;q_model=copy.deepcopy(model);q_model.sender=TableSender();behavior=copy.deepcopy(model);behavior.sender=UniformSender();behavior.requires_grad_(False);r_hash={k:v for k,v in hashes(model).items() if k!='sender'}
 opt=torch.optim.Adam(n_model.sender.parameters(),lr=.0003,foreach=False);sums=np.zeros((4,2));counts=np.zeros((4,2),int)
 er=np.random.default_rng(np.random.SeedSequence([seed,20261207]));sr=torch.Generator().manual_seed(seed+30000000000);ar=torch.Generator().manual_seed(seed+40000000000)
 curves={name:[dict(jobs=0,**evaluate(m))] for name,m in [('Q_NEURAL',n_model),('Q_TABLE',q_model)]};jobs=0;targets=list(TARGETS);logs=[];draw_hash=hashlib.sha256()
 while jobs<BUDGET:
  n=min(128,BUDGET-jobs);worlds=np.minimum(11,(er.random(n)[:,None]>np.cumsum(PROBS)).sum(1)).astype('<i8');su=torch.rand(n,generator=sr);au=torch.rand((5,n),generator=ar);draw_hash.update(worlds.tobytes());draw_hash.update(su.numpy().tobytes());draw_hash.update(au.numpy().tobytes())
  with torch.no_grad(): b=rollout(behavior,worlds,True,su,au);assert torch.equal(b['msg'],(su>.5).long());r=torch.from_numpy(b['utility']).float()/100;receipt=b['receipt'];msg=b['msg']
  # Only the observed, completed return is a target. No counterfactual or label.
  pred=n_model.sender(receipt).gather(1,msg[:,None]).squeeze(1);loss=(pred-r).square().mean();opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(n_model.sender.parameters(),1.);assert torch.isfinite(norm) and torch.isfinite(loss);opt.step()
  np.add.at(sums,(receipt.numpy(),msg.numpy()),b['utility']);np.add.at(counts,(receipt.numpy(),msg.numpy()),1);means=np.divide(sums,100*counts,out=np.zeros_like(sums),where=counts>0);q_model.sender.q.copy_(torch.tensor(means,dtype=torch.float32));jobs+=n
  assert all(all(hashes(m)[k]==v for k,v in r_hash.items()) for m in (n_model,q_model,behavior))
  logs.append(dict(jobs=jobs,n=n,utility_sum_hundredths=int(b['utility'].sum()),safe_count=int(b['safe'].sum()),hazard_count=int(b['hazard'].sum()),counts=counts.tolist(),reward_sums_hundredths=sums.tolist(),neural_loss=float(loss.detach()),world_sha=hashlib.sha256(worlds.tobytes()).hexdigest(),calls=int(b['calls'].sum())))
  if targets and jobs>=targets[0]:
   for name,m in [('Q_NEURAL',n_model),('Q_TABLE',q_model)]:curves[name].append(dict(jobs=jobs,**evaluate(m)))
   targets.pop(0)
 dest=Path(out)/str(seed);dest.mkdir(parents=True,exist_ok=False)
 torch.save(n_model.state_dict(),dest/'neural.pt');torch.save(q_model.state_dict(),dest/'table.pt');n2=Model();n2.load_state_dict(torch.load(dest/'neural.pt',weights_only=True));q2=Model();q2.sender=TableSender();q2.load_state_dict(torch.load(dest/'table.pt',weights_only=True))
 for name,m in [('Q_NEURAL',n2),('Q_TABLE',q2)]:assert evaluate(m)=={k:v for k,v in curves[name][-1].items() if k!='jobs'}
 result=dict(seed=seed,jobs=jobs,updates=len(logs),receiver_hashes=r_hash,parent_checkpoint_sha=parent_digest,paired_draw_sha=draw_hash.hexdigest(),curves=curves,table_counts=counts.tolist(),table_return_means=means.tolist(),neural_return_estimates=n_model.sender(torch.arange(4)).detach().tolist(),training_mean_utility=sum(x['utility_sum_hundredths'] for x in logs)/(100*jobs),training_safe_success=sum(x['safe_count'] for x in logs)/jobs,training_hazard=sum(x['hazard_count'] for x in logs)/jobs,training_calls=sum(x['calls'] for x in logs),elapsed_seconds=time.perf_counter()-t,checkpoint_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.pt')})
 (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n');(dest/'batches.json').write_text(json.dumps(logs)+'\n');print(seed,[(k,v[-1]['safe_success'],v[-1]['codebook']) for k,v in curves.items()],flush=True);return result

def main_q():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--warm-summary',type=Path,required=True);p.add_argument('--workers',type=int,default=3);args=p.parse_args();assert 1<=args.workers<=3 and not args.out.exists();args.out.mkdir(parents=True);t=time.perf_counter();assert hashlib.file_digest(args.archive.open('rb'),'sha256').hexdigest()==ARCHIVE_SHA
 with ProcessPoolExecutor(max_workers=args.workers) as ex:rows=list(ex.map(one_q,[(str(args.archive),str(args.out),s) for s in SEEDS]))
 prior=json.loads(args.warm_summary.read_text());old={r['seed']:r for r in prior['rows'] if r['arm']=='S_ONLY'};assert all(r['paired_draw_sha']==old[r['seed']]['paired_draw_sha'] for r in rows)
 by={}
 for a in ('Q_NEURAL','Q_TABLE'):
  v=[r['curves'][a][-1] for r in rows];by[a]={'passes':sum(x['pass'] for x in v),'metrics':{k:{'median':float(np.median(w:=[x[k] for x in v])),'min':float(min(w)),'max':float(max(w)),'mean':float(np.mean(w))} for k in ('safe_success','utility','hazard','A_swap_loss','A_swap_coverage','B_swap_loss')},'curve':[{'jobs':r['jobs'],'safe_success':float(np.median([x['curves'][a][i]['safe_success'] for x in rows])),'utility':float(np.median([x['curves'][a][i]['utility'] for x in rows]))} for i,r in enumerate(rows[0]['curves'][a])]}
 info=dict(protocol='G1-L2B-UNIFORM-Q-v1',parent_archive_sha256=ARCHIVE_SHA,simulator_jobs=sum(r['jobs'] for r in rows),method_job_exposures=2*sum(r['jobs'] for r in rows),neural_updates=sum(r['updates'] for r in rows),uniform_training={k:float(np.mean([x[k] for x in rows])) for k in ('training_mean_utility','training_safe_success','training_hazard')},runtime={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'cpu':next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'threads_per_worker':1,'workers':args.workers,'dtype':'float32','batch':128,'clock':'uncontrolled','docker':False,'elapsed_seconds':time.perf_counter()-t},by_arm=by,rows=rows)
 (args.out/'summary.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps({k:v for k,v in info.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':main_q()
