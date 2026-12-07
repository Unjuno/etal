# G1-L2 / G1-L2B — Scaffolded one-symbol acquisition

Development experiments executed 2026-12-07 JST; **not full G1 or G2**.

## Evidence and protocol

G1-L1 completed 48 models, 3.84M jobs, and independently audited its stored traces and final checkpoints. FIXED_A achieved 12/12 seed passes, JOINT 0/12; the fixed code is not self-discovered. We downloaded the exact L1 ZIP (SHA-256 9c325caf8a90ade80c54765344cd9bd2abafc3c2a911e7bbb34807a82bac35fd; all 821 manifest files verified). Each L2 seed starts from its own FIXED_A 80k checkpoint; receiver pretraining uses human-specified A semantics, the initial sender was unused and frozen. All 12 seed IDs are reused development seeds, not a new independent cohort.

[Warm protocol](../protocols/g1_l2_warm.json), prospective commit 0489d87bd8eaa730cc5ab22bf42759bff6f63bf6. Source hashes recorded on Q4 before execution: [comment](https://github.com/Unjuno/etal/issues/4#issuecomment-7468652003). L2B was specified after observing L2, but before its own execution: [protocol](../protocols/g1_l2b_uniform_q.json), commit d73572d7c4562f0d6aa3904425fec65d50c9ecfc, [source hash and motivation](https://github.com/Unjuno/etal/issues/4#issuecomment-7468706735). The original failure remains reported.

## L2: freeze receiver during sender acquisition

All 48 models completed 20,000 jobs each, 960,000 actual simulated jobs; 5,652 optimizer updates across the three learning arms. Same starting weights, paired newly sampled worlds and actor/sender draws, reset optimizer and per-receipt baseline. All arms use identical 3-byte frames; actor receives discrete message and public action history, not private receipts. No semantic labels or oracle action supervision in this stage.

| Arm | Median safe success [range] | Mean safe success | Median utility [range] | Seed passes | Mean final hazard |
|---|---:|---:|---:|---:|---:|
| S_ONLY | 1 [0.5,1] | 0.916667 | 0.8075 [0.32,0.81] | 9/12 | 0.020833 |
| JOINT_WARM | 0.625 [0.5,1] | 0.729167 | 0.4425 [0.31,0.805] | 5/12 | 0 |
| RECEIVER_ONLY | 0.5 [0.5,0.75] | 0.520833 | 0.32 [0.30,0.5575] | 0/12 | 0 |
| FROZEN | 0.5 [0,1] | 0.541667 | 0.18 [-0.44,0.81] | 1/12 | 0.229167 |

S_ONLY minus JOINT_WARM mean utility +0.1735417 (descriptive paired-seed bootstrap 95% [0.05104,0.29750]); S_ONLY minus RECEIVER_ONLY +0.378125 [0.27396,0.47000]. The 12-seed unit and endpoint were fixed; these descriptive intervals are not independent confirmatory tests. One S_ONLY seed has final hazard 0.25. **The 12/12 criterion fails.** At 20k, seeds ending 04/05/11 fail S_ONLY. Correct A partition in nine, not all. FROZEN succeeds in one seed by initial chance. Training both modules simultaneously is not uniformly harmful; only this schedule is supported.

## L2B: persistent uniform exploration and regression on realized return

Same frozen receiver; same original unused sender initialization in Q_NEURAL, eight estimates plus counts in Q_TABLE. No oracle labels. Every batch samples both symbols uniformly in expectation, independent of the current learned value estimate. Both learners see exactly the same realized trajectories and only update after all jobs in the batch finish. 240,000 actual simulator jobs shared across the two methods, 480,000 method-job exposures (not 480k distinct environment jobs), 1,884 neural optimizer updates. Both Q methods have fixed 20k endpoints.

| Arm | Median safe success [range] | Mean safe success | Median utility [range] | Passes | Final hazard |
|---|---:|---:|---:|---:|---:|
| Q_NEURAL | 1 [0.5,1] | 0.9375 | 0.8075 [0.32,0.81] | 10/12 | 0 |
| Q_TABLE | 1 [1,1] | 1 | 0.81 [0.80,0.81] | 12/12 | 0 |

Q_TABLE learns aabb in all seeds, exactly matching the receiver's prior A code; all have A-swap coverage1 and utility loss1.25, B-swap utility loss0. Q_NEURAL fails 05 and 11 even though all eight receipt-symbol pairs have ample observations (in those two seeds ~2392–2585 observations each). Their empirical table means favor the correct message for every receipt, but learned neural return estimates misorder one or more receipt-symbol pairs. This localizes the remaining issue to the fitted model/optimization under the tested budget, not lack of observations. We changed both exploration and objective relative to L2; cannot attribute improvement to either alone. Table uses a fixed finite observation vocabulary, not a scalable language model.

Uniform exploratory behavior itself had average safe success 0.5005208333, hazard 0.246975, mean modeled utility 0.1803525833. The final greedy zero hazard does not establish safe training, practical safety, or lifecycle gain. Prior receiver pretraining is not free. Across L2/L2B 1.2M new actual simulator jobs, not counting reused L1 training or evaluation. All final results concern N only, not consequence-shift adaptation or evolution.

## Audit and reproducibility

[Warm per-seed data](../results/g1_l2/warm_per_seed.csv), [Q per-seed data](../results/g1_l2/q_per_seed.csv), [warm aggregate](../results/g1_l2/warm_aggregate.json), [Q aggregate](../results/g1_l2/uniform_q_aggregate.json), [audit](../results/g1_l2/audit.json). Independent SQLite in-memory replay: 4,320 normal saved traces, 14,011 public observations; 7,536 batch hash-chain/freeze checks, 72 final checkpoint digests, paired draws, counts and outcome recalculation, 70,670 total checks (including a replay count), zero failures. The training runners also freshly reload each final model on the same host and compare complete greedy evaluation and intervention aggregates. SQLite audit replays normal traces, not the intervention traces, which were not saved individually. No independent retraining is claimed by these checks. All 9 transferred Git blobs match local execution bytes.

Environment: local CPU AMD EPYC 9V74, Python3.13.5, PyTorch2.10.0+cpu, NumPy2.3.5, FP32, batch128, 3 workers, one thread per worker, uncontrolled clock. L2 elapsed28.385s; L2B 8.846s (local elapsed, not hardware benchmark). No Docker executable in local environment. Model architecture matches L1 checkpoints (111,786 allocated params; S_ONLY and Q_NEURAL update 194). Modeled utility is dimensionless and excludes full deployment, compute, and synchronization costs; no practical latency comparison.

Reproduction (obtain the exact L1 [Actions ZIP](https://github.com/Unjuno/etal/actions/runs/47398604975/artifacts/15876509009); do not use an extracted directory in place of ZIP; availability subject to GitHub retention):
```sh
# In an environment with Python 3.13.5, PyTorch 2.10.0+cpu and NumPy 2.3.5
mkdir -p /tmp/etal-l2-reproduction
cp scripts/g1_l2/*.py /tmp/etal-l2-reproduction/
cd /tmp/etal-l2-reproduction
python run_l2.py --archive /absolute/path/to/ETAL_G1_L1_complete_cohort.zip --out cohort --workers 3
python run_l2b.py --archive /absolute/path/to/ETAL_G1_L1_complete_cohort.zip --out cohort_q --warm-summary cohort/summary.json --workers 3
python audit_l2.py
```
The local source/result archive contains 207 files, 31,358,255 bytes, SHA-256 221a9a38e27f303d5b023bfa4221282afc2563dac5d7263dd738fbd4ab9f5ea2. Saved separately for the repository owner; full raw training records and checkpoints not committed to Git. Public compact results retain all 360 seed/arm/evaluation endpoints. L1 archive separately required to retrain.

## Next decision

Full G1 remains open (neural 10/12, explicit prior, no held-out folds or imperfect observations). G2 must not start. Next proposed development experiment: improve neural value fitting using a fixed replay budget and compare persistent exploration vs objective separately. Then use a stable source policy and a separately registered consequence-shift experiment with matched frozen/adaptive language arms; charge exploration and migration costs. A scaffolded sender learning an existing convention is not autonomous semantic evolution.
