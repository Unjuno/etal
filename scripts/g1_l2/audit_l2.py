"""Recompute saved normal traces via independent SQLite row operations and audit cohorts."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as Q
import hashlib,json,sqlite3,sys,statistics
root=Path(__file__).parent
s=json.loads((root/'cohort/summary.json').read_text());q=json.loads((root/'cohort_q/summary.json').read_text());checks=defaultdict(int)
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
 d=root/'cohort'/r['arm']/str(r['seed']);ck(h(d/'final.pt')==r['checkpoint_sha256'],'checkpoint_digest');ck(json.loads((d/'result.json').read_text())==r,'summary_row');logs=json.loads((d/'batches.json').read_text());ck(len(logs)==157 and sum(x['batch_size'] for x in logs)==20000,'batch_budget')
 prev=r['start_hashes'];fixed={'S_ONLY':('decoder','actor'),'JOINT_WARM':(),'RECEIVER_ONLY':('sender',),'FROZEN':('sender','decoder','actor')}[r['arm']]
 for b in logs:
  ck(b['before']==prev,'hash_chain');prev=b['after'];ck(all(prev[k]==r['start_hashes'][k] for k in fixed),'frozen_modules')
 ck(prev==r['end_hashes'],'last_hash');ck(sum(x['calls'] for x in logs)==r['calls'],'calls');ck(r['message_bytes']==60000,'bytes');ck(r['updates']==(0 if r['arm']=='FROZEN' else 157),'update_budget')
 for e in r['curve']:evcheck(e)
for r in q['rows']:
 d=root/'cohort_q'/str(r['seed']);ck(json.loads((d/'result.json').read_text())==r,'q_summary_row')
 for name,sha in r['checkpoint_sha256'].items():ck(h(d/name)==sha,'checkpoint_digest')
 logs=json.loads((d/'batches.json').read_text());ck(len(logs)==157 and sum(x['n'] for x in logs)==20000,'q_batch_budget')
 ck(sum(map(sum,r['table_counts']))==20000,'q_table_counts');ck(logs[-1]['counts']==r['table_counts'],'q_final_counts');ck(all(n>0 for v in r['table_counts'] for n in v),'q_all_receipt_symbol_pairs_visited')
 for i in range(4):
  for m in range(2):ck(abs(logs[-1]['reward_sums_hundredths'][i][m]/(100*r['table_counts'][i][m])-r['table_return_means'][i][m])<1e-12,'q_table_mean')
 ck(sum(x['hazard_count'] for x in logs)/20000==r['training_hazard'],'q_training_hazard');ck(sum(x['safe_count'] for x in logs)/20000==r['training_safe_success'],'q_training_success')
 for arr in r['curves'].values():
  for e in arr:evcheck(e)
for seed in range(2026120501,2026120513):
 rs=[r for r in s['rows'] if r['seed']==seed];qq=next(x for x in q['rows'] if x['seed']==seed);ck(len({r['paired_draw_sha'] for r in rs}|{qq['paired_draw_sha']})==1,'paired_draws');ck(all(r['start_hashes']==rs[0]['start_hashes'] for r in rs),'paired_initial')
 ck(all(qq['receiver_hashes'][k]==rs[0]['start_hashes'][k] for k in qq['receiver_hashes']),'q_parent_receiver')
report={'passed':True,'checks_by_type':dict(checks),'total_checks':sum(checks.values()),'scope':'Independent SQLite in-memory replay of saved normal traces; batch/weight/digest, budget, table value and paired RNG audit. No fresh independent training. All source evaluations and counterfactual aggregate tests were rerun by the training scripts; only normal traces saved here.'}
(root/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
