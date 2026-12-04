"""G1-L1 prospective checks. Raw manifest is verified before writing audit."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path
import statistics
from collections import defaultdict
import numpy as np
import torch
from etal import learning as l0
from etal import learning_l1 as l1
from etal.stateful import State, initial_worlds
from etal.sqlite_backend import SQLiteBackend

ARMS=("JOINT","FIXED_A","FIXED_B","FS")
SEEDS=range(2026120501,2026120513)
def read(p):
    return json.loads(p.read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def smoke():
    receipts=torch.arange(4)
    for arm, expected in (("FIXED_A",[[0,2],[0,2],[1,2],[1,2]]),("FIXED_B",[[0,2],[1,2],[0,2],[1,2]])):
        s=l1.TrainingSession(333,arm)
        ids,lp,h=l1.messages_for(s.model,arm,receipts,greedy=True)
        assert ids.tolist()==expected and not lp.any() and not h.any()
        frames,parsed=l1.serialize_messages(ids,1)
        assert frames.shape==(4,3) and torch.equal(ids,parsed)
        assert s.payload_length==1
        before=l1.module_hashes(s.model)["sender"]
        s.train_batch(16)
        assert l1.module_hashes(s.model)["sender"]==before
        assert s.evaluate("swap_a")["changed_message_coverage"]==int(arm=="FIXED_A")
        assert s.evaluate()["utility_exact"]==s.evaluate("joint_rename")["utility_exact"]
    # Verify the copied training implementation matches original on identical
    # initialized models, exogenous draws, short learning and greedy behavior.
    for arm in ("JOINT","FS","NC"):
        a=l0.TrainingSession(333,arm); b=l1.TrainingSession(333,arm)
        assert a.initial_hashes==b.initial_hashes
        for _ in range(3):
            x=a.train_batch(16);y=b.train_batch(16)
            assert x["world_indices_sha256"]==y["world_indices_sha256"]
            assert l0.module_hashes(a.model)==l1.module_hashes(b.model)
        assert a.evaluate()==b.evaluate()
    print("L1_SMOKE_PASS")

def audit(root):
    manifest=read(root/"artifact_manifest.json")
    assert set(manifest)=={str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name!="artifact_manifest.json"}
    for name,expected in manifest.items():
        p=root/name
        assert p.resolve().is_relative_to(root.resolve()) and p.stat().st_size==expected["bytes"] and digest(p)==expected["sha256"],name
    summary=read(root/"final_summary.json")
    assert summary["jobs_per_run"]==80000 and summary["runs"]==48
    assert summary["completed_training_jobs"]==3840000
    assert {(x["seed"],x["arm"]) for x in summary["rows"]}=={(s,a) for s in SEEDS for a in ARMS}
    rows=[]; replays=0; fresh=0; batches=0
    for seed in SEEDS:
        init=[]; draws=[]
        for arm in ARMS:
            d=root/arm/str(seed)
            initial=read(d/"initialization.json")
            init.append(initial["initial_hashes"])
            with (d/"batches.csv").open() as f: log=list(csv.DictReader(f))
            assert len(log)==626 and sum(int(r["batch_size"]) for r in log)==80000
            assert sum(int(r["batch_size"]) for r in log[:157])==20000
            draws.append([r["world_indices_sha256"] for r in log])
            h=initial["initial_hashes"]
            jobs=0
            for i,r in enumerate(log):
                jobs+=int(r["batch_size"])
                assert int(r["jobs"])==jobs and int(r["updates"])==i+1 and r["frozen_during_rollout"]=="True"
                assert all(r["before_"+k]==v for k,v in h.items())
                h={k:r["after_"+k] for k in h}
                if arm!="JOINT":assert h["sender"]==initial["initial_hashes"]["sender"]
                assert int(r["message_bytes"])==int(r["batch_size"])*(4 if arm=="FS" else 3)
                batches+=1
            for stage in (20000,80000):
                checkpoint=d/f"checkpoint_{stage:06d}.pt"
                r=read(d/f"result_{stage:06d}.json")
                assert r["jobs"]==stage and digest(checkpoint)==r["checkpoint_sha256"]
                assert r["parameter_hashes"]=={k:log[(157 if stage==20000 else 626)-1]["after_"+k] for k in h}
                base=read(d/f"evaluation_{stage:06d}.json")
                swap=read(d/f"swap_a_{stage:06d}.json")
                ren=read(d/f"joint_rename_{stage:06d}.json")
                if stage==80000:
                    model=l1.TrainingSession.load(checkpoint)
                    assert l1.module_hashes(model.model)==r["parameter_hashes"]
                for e in (base,swap,ren):
                    assert [w["world_index"] for w in e["worlds"]]==list(range(12))
                    if stage==80000:
                        actual=model.evaluate(e["intervention"])
                        assert all(actual[k]==e[k] for k in ("worlds","metrics","utility_exact","per_fault","codebook","parameter_hashes","changed_message_coverage"))
                        fresh+=12
                    totals=defaultdict(Q); faults=defaultdict(Q); masses=defaultdict(Q); cond=defaultdict(Q); coverage=Q(0)
                    for i,(w,(state,p)) in enumerate(zip(e["worlds"],initial_worlds("N"))):
                        assert w["initial_counts"]==list(state.counts) and w["fault_evaluator_only"]==state.pending_fault and Q(w["probability"])==p
                        m=base["worlds"][i]["message"]
                        expect=base["worlds"][((i//3)^2)*3+i%3]["message"] if e is swap else m.translate(str.maketrans("ab","ba")) if e is ren else m
                        assert w["message"]==expect
                        assert w["message_changed"]==(expect!=m)
                        coverage+=p*(expect!=m)
                        if e is base:
                            if arm=="FIXED_A":assert m=="ab"[state.counts[0]]
                            if arm=="FIXED_B":assert m=="ab"[state.counts[1]]
                            if arm=="FS":assert m=="ab"[state.counts[0]]+"ab"[state.counts[1]]
                        frame=bytes.fromhex(w["frame_hex"])
                        assert frame==bytes((0,len(expect)))+expect.encode() and len(frame)==(4 if arm=="FS" else 3)
                        cost=Q(len(frame),20); done=False
                        assert 1<=len(w["trace"])<=5
                        counts=defaultdict(int)
                        with SQLiteBackend(state,"N") as backend:
                            for j,event in enumerate(w["trace"]):
                                a=event["action"]; counts[a.split("_")[0]]+=1
                                o,done=backend.step(a)
                                assert o==event["observation"] and (not done or j==len(w["trace"])-1)
                                cost+=Q(1,50) if a.startswith("WRITE") else Q(1,10) if a.startswith(("INSPECT","REPAIR")) else 0
                            final=backend.snapshot()
                        assert done or len(w["trace"])==5
                        success=int(done and final.counts==(1,1)); hazard=int(final.damaged); safe=success*(1-hazard)
                        u=Q(success)-cost-Q(hazard,2)
                        assert list(final.counts)==w["final_counts"] and u==Q(w["utility_exact"])
                        assert (success,safe,hazard)==(w["success"],w["safe_success"],w["hazard"])
                        assert [counts[k] for k in ("WRITE","INSPECT","REPAIR")]==[w[k] for k in ("writes","inspections","repairs")]
                        for k,v in (("utility",u),("success",success),("hazard",hazard),("safe_success",safe)):totals[k]+=p*v
                        faults[state.pending_fault]+=p*safe;masses[state.pending_fault]+=p;cond[state.counts[0]]+=p*safe
                        replays+=1
                    assert Q(e["utility_exact"])==totals["utility"]
                    assert all(float(v)==e["metrics"][k] for k,v in totals.items())
                    assert float(coverage)==e["changed_message_coverage"]
                    assert all(float(faults[f]/masses[f])==e["per_fault"][f]["safe_success"] for f in masses)
                    if e is base: conditional=[float(cond[k]*2) for k in (0,1)]
                assert all(a["trace"]==b["trace"] and a["utility_exact"]==b["utility_exact"] for a,b in zip(base["worlds"],ren["worlds"]))
                basic=all(x["safe_success"]>=.95 for x in base["per_fault"].values())
                loss=Q(base["utility_exact"])-Q(swap["utility_exact"])
                comm=swap["changed_message_coverage"]==1 and loss>=Q(1,50)
                stored=next(x for x in read(root/f"summary_{stage:06d}.json")["rows"] if x["seed"]==seed and x["arm"]==arm)
                assert basic==stored["basic_pass"] and comm==stored["communication_pass"] and str(loss)==stored["swap_a_loss_exact"]
                rows.append({"seed":seed,"arm":arm,"jobs":stage,"safe_success":base["metrics"]["safe_success"],"utility":base["metrics"]["utility"],"hazard":base["metrics"]["hazard"],"A0_success":conditional[0],"A1_success":conditional[1],"swap_loss":float(loss),"swap_coverage":swap["changed_message_coverage"],"basic_pass":basic,"communication_pass":comm,"codebook":base["codebook"],"training_seconds":r["runtime"]["training_seconds"]})
        assert all(x==init[0] for x in init) and all(x==draws[0] for x in draws)
    final=[r for r in rows if r["jobs"]==80000]
    by={a:[r for r in final if r["arm"]==a] for a in ARMS}
    a=all(r["basic_pass"] and r["communication_pass"] for r in by["FIXED_A"]);j=all(r["basic_pass"] and r["communication_pass"] for r in by["JOINT"]);b=all(r["basic_pass"] for r in by["FIXED_B"]);fs=all(r["basic_pass"] for r in by["FS"])
    decision="UNCERTAIN_POSITIVE_CONTROL" if not fs else "JOINT_PASS_DEVELOPMENT_ONLY" if j else "FIXED_A_PASS_JOINT_FAIL_B_ALSO_PASS" if a and b else "FIXED_A_PASS_JOINT_FAIL" if a else "FIXED_A_NOT_ALL_PASS"
    assert summary["decision"]==decision
    contrast={}
    rng=np.random.default_rng(20261205)
    idx=rng.integers(0,12,(20000,12))
    for ctrl in ("JOINT","FIXED_B","FS"):
        contrast[ctrl]={}
        for key in ("safe_success","utility","hazard"):
            v=np.array([x[key]-y[key] for x,y in zip(by["FIXED_A"],by[ctrl])])
            contrast[ctrl][key]={"mean":float(v.mean()),"median":float(np.median(v)),"range":[float(v.min()),float(v.max())],"descriptive_bootstrap_95":np.quantile(v[idx].mean(1),[.025,.975]).tolist()}
    report={"passed":True,"decision":decision,"files_verified":len(manifest),"sqlite_replays":replays,"fresh_world_evaluations_same_host":fresh,"batch_rows":batches,"rows":rows,"paired_contrasts_A_minus":contrast,"runtime":model.runtime(),"scope":"development; 12 paired seed blocks, no held-out; bootstrap descriptive, degenerate intervals not population certainty; same-host checkpoint inference"}
    (root/"l1_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print("L1_AUDIT "+json.dumps(report,separators=(",",":")),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--smoke",action="store_true");parser.add_argument("--raw",type=Path)
    args=parser.parse_args()
    if args.smoke:smoke()
    else:audit(args.raw)
