from pathlib import Path
from collections import defaultdict
from fractions import Fraction as Q
import hashlib,json,sqlite3,sys,statistics,csv
import numpy as np
root=Path(__file__).parent
s=json.loads((root/'cohort/summary.json').read_text());prior=json.loads((root/'summary.json').read_text());checks=defaultdict(int)
def ck(b,key):
 if not b:raise AssertionError(key)
 checks[key]+=1
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Different environment implementation: actual SQLite rows, commit before ACK loss.
def replay(i,w):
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
     if name=='A':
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
weights=[Q(1,8),Q(1,16),Q(1,16)]*4
def evcheck(ev):
 totals=[Q(0)]*3;faults=[0]*3
 for i,w in enumerate(ev['worlds']):
  for k,v in enumerate(replay(i,w)):totals[k]+=weights[i]*v
  faults[i%3]+=w['safe_success']
 ck([float(x) for x in totals]==[ev['utility'],ev['safe_success'],ev['hazard']],'aggregate_exact') if float(totals[0])==ev['utility'] else ck(abs(float(totals[0])-ev['utility'])<1e-12 and float(totals[1])==ev['safe_success'] and float(totals[2])==ev['hazard'],'aggregate_exact')
 ck([x/4 for x in faults]==ev['per_fault'],'fault_breakdown');ck(ev['pass']==(min(ev['per_fault'])>=.95 and ev['hazard']==0 and ev['A_swap_loss']>=.02 and ev['A_swap_coverage']==1),'gate')
for r in s['rows']:
 d=root/'cohort'/str(r['seed']);ck(json.loads((d/'result.json').read_text())==r,'summary_row')
 prior_r=next(x for x in prior['rows'] if x['seed']==r['seed']);ck(prior_r['paired_draw_sha']==r['paired_draw_sha'],'paired_draws')
 for a,sha in r['checkpoints'].items():ck(h(d/(a+'.pt'))==sha,'checkpoint_digest')
 logs=json.loads((d/'batches.json').read_text());ck(len(logs)==157 and sum(x['n'] for x in logs)==20000,'batch_budget')
 rec=np.load(d/'experience.npz',allow_pickle=False)['records'];ck(rec.shape==(20000,7),'experience_shape');ck(np.all(rec[:,0]//3==rec[:,1]) and set(rec[:,2])=={0,1},'receipt_symbol')
 counts=np.zeros((4,2),int);sums=np.zeros((4,2),int);start=0;prev=None
 for l in logs:
  n=l['n'];batch=rec[start:start+n];start+=n;ck(l['jobs']==start,'job_boundary');ck(hashlib.sha256(batch[:,0].astype('<i8').tobytes()).hexdigest()==l['world_sha'],'world_batch_hash');np.add.at(counts,(batch[:,1],batch[:,2]),1);np.add.at(sums,(batch[:,1],batch[:,2]),batch[:,3]);ck(counts.tolist()==l['counts'] and sums.tolist()==l['sums_hundredths'],'cumulative_data');ck(all(len(l['losses'][a])==v for a,v in [('ONLINE1',1),('RECENT4',4),('REPLAY4',4)]),'update_budget');ck(all(all(v[k]==r['initial_hashes'][k] for k in ('decoder','actor')) for v in l['after'].values()),'frozen_receiver');ck(prev is None or prev==l['before'],'hash_chain');prev=l['after']
 ck(prev==r['final_hashes'],'final_hashes');ck(counts.tolist()==r['counts'] and (sums/(100*counts)).tolist()==r['means']==prior_r['table_return_means'],'empirical_means');ck(float(rec[:,4].mean())==r['training_safe'] and float(rec[:,5].mean())==r['training_hazard'] and float(rec[:,3].mean()/100)==r['training_utility'],'training_outcomes');ck(int(rec[:,6].sum())==r['calls'],'calls');ck(r['updates']=={'ONLINE1':157,'RECENT4':628,'REPLAY4':628} and r['examples']=={'ONLINE1':20000,'RECENT4':80000,'REPLAY4':80000},'matched_fit_budget')
 for a,curve in r['curves'].items():
  for e in curve:evcheck(e)
 for a,old in [('ONLINE1','Q_NEURAL'),('Q_TABLE','Q_TABLE')]:
  for e,p in zip(r['curves'][a],prior_r['curves'][old]):ck(all(e[k]==p[k] for k in ('jobs','safe_success','utility','hazard','codebook','A_swap_loss','B_swap_loss','worlds')),'exact_L2B_match')
for a,v in s['by_arm'].items():ck(v['passes']==sum(r['curves'][a][-1]['pass'] for r in s['rows']),'passes')
report={'passed':True,'checks_by_type':dict(checks),'total_checks':sum(checks.values()),'scope':'Independent SQLite replay of normal traces; saved completed experience, hashes, budgets, frozen receiver and baseline agreement. No new independent training. Intervention aggregates and checkpoint reload verified in runner; no claim of per-training-job SQLite replay.'}
(root/'audit_l3.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
with (root/'per_seed.csv').open('w',newline='') as f:
 fields=['seed','arm','jobs','safe_success','hazard','utility','A_swap_loss','A_swap_coverage','B_swap_loss','B_swap_coverage','codebook','pass'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in s['rows']:
  for a,curve in r['curves'].items():
   for e in curve:w.writerow(dict(seed=r['seed'],arm=a,**{k:e[k] for k in fields[2:]}))
(root/'aggregate.json').write_text(json.dumps({k:v for k,v in s.items() if k!='rows'},indent=2)+'\n')
