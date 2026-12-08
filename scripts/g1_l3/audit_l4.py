from pathlib import Path
from collections import defaultdict
from fractions import Fraction as Q
import hashlib,json,sqlite3,sys,statistics,csv
import numpy as np
root=Path(__file__).parent
s=json.loads((root/'cohort4/summary.json').read_text());checks=defaultdict(int)
def ck(b,key):
 if not b:raise AssertionError(key)
 checks[key]+=1
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Different environment implementation: actual SQLite rows, commit before ACK loss.
def replay(i,w,branch):
 a,b=i//6,(i//3)%2;fault=i%3;damage=False;finished=False;cost=15;db=sqlite3.connect(':memory:');db.execute('create table records (name text, seq integer, primary key(name,seq))');db.executemany('insert into records values (?,1)',[(name,) for name,have in [('A',a),('B',b)] if have]);db.commit()
 def count(name):return db.execute('select count(*) from records where name=?',(name,)).fetchone()[0]
 for n,event in enumerate(w['trace']):
  ck(not finished,'no_post_final_action');act=event['action'];name=act[-1]
  if act=='FINALIZE':finished=True;o='DONE'
  elif act.startswith('WRITE_'):
   cost+=2
   if fault==1:o='TIMEOUT'
   else:
    with db:
     old=count(name)
     if name==('B' if branch=='C' else 'A'):
      db.execute('insert or ignore into records values (?,?)',(name,min(2,old+1)));damage|=old>=1
     else:db.execute('insert or ignore into records values (?,1)',(name,))
    o='TIMEOUT' if fault==2 else 'OK'
   fault=0
  elif act.startswith('INSPECT_'):cost+=10;o='COUNT='+str(count(name))
  elif act.startswith('REPAIR_'):
   cost+=10
   with db:db.execute('delete from records where name=?',(name,))
   o='OK'
  else:raise AssertionError(act)
  ck(o==event['observation'],'public_observation')
 vals=[count('A'),count('B')];db.close();success=finished and vals==[1,1];safe=success and not damage;u=Q(100*success-cost-50*damage,100)
 ck(finished or len(w['trace'])==5,'horizon');ck(len(w['trace'])<=5,'call_limit');ck(vals==w['final_counts'],'final_counts');ck(damage==w['hazard'] and safe==w['safe_success'],'outcomes');ck(u==Q(w['utility_exact']),'utility');checks['replay_jobs']+=1;return u,int(safe),int(damage)
def check_eval(ev,weights,branch,code):
 totals=[Q(0)]*3;faults=defaultdict(Q);mass=defaultdict(Q);total=sum(weights)
 ck(ev['codebook']==code,'code');ck(len(ev['worlds'])==12,'eval_world_count')
 for i,w in enumerate(ev['worlds']):
  p=Q(weights[i],total);ck(w['message']==code[i//3],'frame_message')
  for k,v in enumerate(replay(i,w,branch)):totals[k]+=p*v
  faults[i%3]+=p*w['safe_success'];mass[i%3]+=p
 ck(all(abs(float(x)-v)<1e-12 for x,v in zip(totals,[ev['utility'],ev['safe_success'],ev['hazard']])),'aggregate_exact')
 ck(all(abs(float(faults[k]/mass[k])-v)<1e-12 for k,v in enumerate(ev['per_fault'])),'fault_breakdown')
 # Independently use stored normal traces and exogenous random uniforms to
 # reconstruct validation and deployment logs, not the training transition code.

def sampled_stats(ev,weights,u):
 ps=np.cumsum(np.array(weights)/sum(weights));worlds=np.minimum(11,(u[:,None]>ps).sum(1)).astype('<i8');ws=ev['worlds'];trace_hash=hashlib.sha256()
 for i in range(0,len(worlds),128):trace_hash.update(json.dumps([ws[j]['trace'] for j in worlds[i:i+128]],separators=(',',':')).encode())
 return dict(jobs=len(worlds),success=sum(ws[i]['safe_success'] for i in worlds),hazard=sum(ws[i]['hazard'] for i in worlds),utility_hundredths=sum(int(Q(ws[i]['utility_exact'])*100) for i in worlds),calls=sum(len(ws[i]['trace']) for i in worlds),world_sha=hashlib.sha256(worlds.tobytes()).hexdigest(),trace_sha=trace_hash.hexdigest())
from collections import Counter
codes=['aabb','aaaa','aaab','aaba','abaa','abab','abba','abbb'];seeds=list(range(2026120501,2026120505));branches=['N','C','F'];arms=['FA','SEARCH'];train=10240;valid=1024;deploy=4096
ck(len(s['rows'])==12 and {(r['seed'],r['branch']) for r in s['rows']}=={(n,b) for n in seeds for b in branches},'cohort_inventory')
for r in s['rows']:
 seed=r['seed'];branch=r['branch'];d=root/'cohort4'/str(seed)/branch;ck(json.loads((d/'result.json').read_text())==r,'summary_row');ck(h(root/'cohort'/str(seed)/'RECENT4.pt')==r['source_checkpoint_sha'],'source_digest');weights=r['world_weights'];ck(weights==([6,3,3,6,3,3,2,1,1,2,1,1] if branch=='F' else [2,1,1]*4),'world_marginal');ck(r['candidate_codes']==codes,'candidate_set')
 vu=np.random.default_rng(np.random.SeedSequence([seed,20261208,5])).random(valid);du=np.random.default_rng(np.random.SeedSequence([seed,20261208,6])).random(deploy)
 for arm in arms:
  cand=r['candidates'][arm];ck(len(cand)==8,'candidate_budget');total=Counter()
  for slot,c in enumerate(cand):
   code=codes[slot] if arm=='SEARCH' else 'aabb';ck(c['slot']==slot and c['code']==code,'slot_code');ck(h(d/arm/f'{slot}.pt')==c['checkpoint_sha'],'checkpoint_digest');ck(all(c['initial_hashes'][k]==r['source_hashes'][k] for k in ('decoder','actor')),'matched_init')
   logs=json.loads((d/arm/f'{slot}_batches.json').read_text());ck(len(logs)==80,'optimizer_updates');prev=c['initial_hashes'];tot=Counter();er=np.random.default_rng(np.random.SeedSequence([seed,20261208,4,slot]));ps=np.cumsum(np.array(weights)/sum(weights))
   for i,l in enumerate(logs):
    ck(l['jobs']==128*(i+1) and l['stats']['jobs']==128,'batch_budget');ck(l['before']==prev and l['after']['sender']==c['initial_hashes']['sender'],'hash_chain_freeze');prev=l['after'];u=er.random(128);worlds=np.minimum(11,(u[:,None]>ps).sum(1)).astype('<i8');ck(hashlib.sha256(worlds.tobytes()).hexdigest()==l['world_sha'],'world_draw_hash');tot.update(l['stats'])
   ck(dict(tot)==c['train'] and prev==c['final_hashes'],'train_aggregate');check_eval(c['eval'],weights,branch,code);ck(sampled_stats(c['eval'],weights,vu)==c['validation'],'selection_samples_exact');total.update(c['train']);total.update({k:c['validation'][k] for k in total})
  pick=max(cand,key=lambda x:(x['validation']['utility_hundredths'],-x['slot']));sel=r['selected'][arm];ck(all(sel[k]==pick[k] for k in ('slot','code','validation','eval')),'selection_rule');ck(sampled_stats(sel['eval'],weights,du)==sel['deploy'],'fresh_deploy_samples');total.update({k:sel['deploy'][k] for k in total});ck(dict(total)==sel['lifecycle'],'all_jobs_costs');fee=1.4*(sum(c['code']!='aabb' for c in cand)+(sel['code']!='aabb'));ck(abs(fee-sel['migration_scenario_fee'])<1e-10,'scenario_fee');ck(abs((total['utility_hundredths']/100-fee)/total['jobs']-sel['lifecycle_utility'])<1e-12,'lifecycle_utility');ck(total['hazard']/total['jobs']==sel['lifecycle_hazard'],'lifecycle_hazard')
 ck(all(a['draw_sha']==b['draw_sha'] and a['validation']['world_sha']==b['validation']['world_sha'] for a,b in zip(r['candidates']['FA'],r['candidates']['SEARCH'])),'paired_arms');ck(all(r['candidates']['FA'][0][k]==r['candidates']['SEARCH'][0][k] for k in ('train','validation','eval','draw_sha','initial_hashes','final_hashes')),'slot0_exact')
for seed in seeds:
 rr={r['branch']:r for r in s['rows'] if r['seed']==seed}
 for arm in arms:
  ck(all(a['draw_sha']==b['draw_sha']==c['draw_sha'] for a,b,c in zip(rr['N']['candidates'][arm],rr['C']['candidates'][arm],rr['F']['candidates'][arm])),'paired_branches')
for branch in branches:
 rs=[r for r in s['rows'] if r['branch']==branch]
 for k in ('utility','safe_success','hazard','lifecycle_utility'):
  ds=[(r['selected']['SEARCH']['eval'][k]-r['selected']['FA']['eval'][k]) if k!='lifecycle_utility' else r['selected']['SEARCH'][k]-r['selected']['FA'][k] for r in rs];ck(ds==s['by_branch'][branch][k+'_SEARCH_minus_FA']['per_seed'],'contrast')
report=dict(passed=True,checks_by_type=dict(checks),total_checks=sum(checks.values()),scope='Independent SQLite replay of all candidate normal traces; selection and deployment samples reconstructed exactly; batch totals, draws, frozen code, parent/checkpoint hashes and lifecycle costs. Training trajectories not independently replayed, interventions checked in runner. No new independent training.')
(root/'audit_l4.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
with (root/'l4_per_candidate.csv').open('w',newline='') as f:
 fields=['seed','branch','arm','slot','code','selected','train_utility','train_hazard','validation_utility','safe_success','hazard','utility','A_swap_loss','B_swap_loss','A_swap_coverage','B_swap_coverage'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
 for r in s['rows']:
  for a,cands in r['candidates'].items():
   for c in cands:writer.writerow(dict(seed=r['seed'],branch=r['branch'],arm=a,slot=c['slot'],code=c['code'],selected=c['slot']==r['selected'][a]['slot'],train_utility=c['train']['utility_hundredths']/100/train,train_hazard=c['train']['hazard']/train,validation_utility=c['validation']['utility_hundredths']/100/valid,**{k:c['eval'][k] for k in fields[9:]}))
(root/'l4_aggregate.json').write_text(json.dumps({k:v for k,v in s.items() if k!='rows'},indent=2)+'\n')
