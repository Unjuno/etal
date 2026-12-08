# ETAL G1-L3 / G1-L4 development experiments — 2026-12-08

**Status: L3 scaffolded source acquisition PASS; L4 consequence-shift code-search criterion FAIL. Full G1 and G2 not passed.**

## Prior reproduction

G1-L2/L2B container rerun [47728524515](https://github.com/Unjuno/etal/actions/runs/47728524515), job 146332271273, completed with 2,880 endpoint comparisons and zero mismatches. Same training seeds, not independent statistical replication. Reproduction artifact 16020229837, SHA-256 `56583edb5d9c9a4a48937300c18ad2ac8d1fd80991e0ebbdf0c96edace3d3dd8` (subject to retention).

## L3 — extra regression steps versus experience replay

Prospective protocol [fc7dc3e](https://github.com/Unjuno/etal/commit/fc7dc3e48f9f2618716cebcc6d04eb2077631333). The 12 L1 fixed-A receivers are held fixed. All methods receive the same uniformly sampled 20k completed rewards per seed, regenerated from L2B. No new unique experiences relative to L2B; 240k actual simulator reruns. Draw hashes, counts, empirical returns and all ONLINE1/Q_TABLE normal traces and specified intervention aggregates at all checkpoints exactly match the archived L2B run. Same 194 trainable sender parameters and identical initial weights for all neural arms; Adam learning rate 0.0003, clip 1, batch 128, MSE of observed return. RECENT4 repeats the current batch three more times; REPLAY4 draws three additional minibatches from completed experience only. Both use four times the optimizer work, not four times the simulator jobs. Q_TABLE has eight estimates/counts, not matched neural capacity.

| Arm | Passes / 12 | Mean safe success | Median utility [range] | Mean utility | Final hazard | Neural updates (total) | Fit examples (total) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ONLINE1 | 10 | .9375 | .8075 [.32,.81] | .745833 | 0 | 1884 | 240000 |
| RECENT4 | 12 | 1 | .81 [.80,.81] | .807083 | 0 | 7536 | 960000 |
| REPLAY4 | 12 | 1 | .81 [.80,.81] | .807083 | 0 | 7536 | 960000 |
| Q_TABLE | 12 | 1 | .81 [.80,.81] | .807083 | 0 | 0 | n/a |

RECENT4 and REPLAY4 achieve all twelve passes by 10,112 observed jobs; Q_TABLE by 2,048. Both neural four-update arms have exactly the same endpoint utility for every seed; neither demonstrates a replay-specific gain. Their mean improvement over ONLINE1 is .06125, descriptive paired-seed bootstrap 95% [0,.1429167]. Intervals are exploratory; the all-zero contrast does not establish population equivalence. Both improve the two previously failed seeds without extra environment data. The frozen receiver was trained with explicitly supplied A semantics; this is scaffolded acquisition, not spontaneous joint language learning. Training behavior's mean safe success .5005208, hazard .246975, utility .1803526; safe greedy policies do not make exploration safe. Compute is higher; no full lifecycle efficiency claim. No new held-out task or independent seed.

L3 audit: 48,462 checks, zero failures; 2,880 saved normal traces independently replayed using SQLite, 1,884 batch entries audited, 48 final weights reloaded in runner. Saved completed reward rows, training budgets, frozen modules, and exact L2B baseline agreement checked. No independent replay of every training trajectory or actual network measurement.

## L4 — empirical finite partition selection after consequence shift

Prospective protocol [7f156ac](https://github.com/Unjuno/etal/commit/7f156acc6a54108adab93bc468e007a54f94d4eb). First four prior seed IDs in numeric order; source RECENT4 models had exact aabb partition and 100% safe success. In N, A append/B idempotent; C swaps these transition semantics without changing initial-state or fault frequencies; F raises initial A-absent frequency to .75 without changing transitions. Both arms learn decoder+actor (111,592 trainable parameters) with the same 80 reward-only actor-critic updates per slot, from identical source weights and slot-specific paired exogenous draws. FA has eight fixed-aabb clones; SEARCH eight candidate partitions (first symbol canonical a, no complements tested). The candidate code is fixed during each slot's learning. Selection uses sampled greedy reward on 1,024 fresh jobs per slot, tie lowest slot. The exact finite evaluator is not used for selection. Selected policy then frozen for 4,096 fresh deployment jobs. All slots and trial costs count; no discarded failures. One-shot finite candidate selection, not a recurrent self-modifying neural language or unrestricted evolution. No learned B semantics imposed; candidate list itself is engineered.

4 paired seeds x 3 branches x 2 arms x 8 slots = 192 candidates; 1,966,080 training, 196,608 selection and 98,304 deployment jobs; 15,360 actor optimizer updates. Equal job/update budgets, not strict FLOP identity. Each arm per seed/branch: 94,208 actual modeled jobs. Exact utility and safety refer to weighted finite worlds, not sampled deployment scores. All lifecycle jobs (including failed trials and selection) charged their simulated costs; migration scenario charges 1.4 normalized utility per changed trial code and final installation if changed. Actual sync time, compute, distributed network not priced into this utility; inherited pretraining not free.

| Branch | FA final utility | SEARCH final utility | SEARCH-FA final difference | FA all-job utility | SEARCH all-job utility | SEARCH-FA all-job difference |
|---|---:|---:|---:|---:|---:|---:|
| N | .810000 | .806250 | -.003750 | .799206 | .357881 | -.441325 |
| C | .132500 | .249375 | +.116875 | .043467 | .033843 | -.009623 |
| F | .803750 | .801250 | -.002500 | .793981 | .435983 | -.357998 |

In C, FA safe success .5 and hazard .375 in all seeds. SEARCH averages .515625 safe success, .1875 hazard. Its selected codes were aabb, aaba, abbb, aabb; final utility differences [0,.3225,.145,0], lifecycle differences [-.0221081,.00991763,-.00561056,-.0206921]. Two changed codes have positive B-swap utility loss (.46875,.21875) and zero final hazard, but one reduces safe success; no selected code is optimal B-only abab. All four abab candidates have final utility .07, safe success .4375, hazard .375: merely changing the code does not solve action adaptation. N/F retain aabb, yet unconditional candidate testing costs heavily in both. Lifecycle hazard averages: N FA .0005095 vs SEARCH .180831; C .447268 vs .430335; F .0005785 vs .118939. No real-world safety or latency claim.

**Decision: FAIL for the preregistered L4 exploratory joint criterion** (B partition not selected, all-job utility difference negative); terminal improvement and partial consequence-dependent change observed, not a positive overall efficiency demonstration. Four reused development seeds; no confirmatory inference. The stronger learned sufficient-information FS comparison is absent from this pilot (G0 oracle is not an empirical substitute); no conclusion about universal advantage. The final benefit may reflect receiver adaptation to a candidate, not optimal language. No claim of independent discovery of the entire candidate vocabulary, evolution at the level of strings, or LLM tokenization/chunking. Full G1 still needs independent development seeds, held-out composition and imperfect observations; do not start G2.

L4 audit: 78,529 checks, zero failures; 2,304 normal traces independently replayed in SQLite, 15,360 batch records, selection and deployment sample totals and trace hashes reconstructed from exact world traces, parent/checkpoint hashes, paired draws, frozen code and lifecycle ledger checked. All 192 final candidate checkpoints freshly reloaded in the runner. This is independent evaluator verification, not independent retraining or replay of every training action. No per-training-job trace stored in L4 (batch summaries preserved).

## Environment and reproduction

Local CPU AMD EPYC 9V74, Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, float32, batch128, 3 workers, 1 thread each, uncontrolled clock. No local Docker executable. L3 elapsed 13.1843 s, L4 71.2632 s on this host (single observed cohort wall times, not benchmark speed comparison). L4 uses the same sequential finite tool model as G0, not real tool/network failure measurements. See raw archive and compact per-seed/candidate data. Repository source hashes recorded in the prospective protocol; audit scripts added after execution. All failures retained.

From an extracted reproducibility archive (make a fresh directory rather than overwrite saved outputs), copy the seven Python scripts and the original L2B `summary.json` into it. Download the exact parent L1 ZIP (SHA256 `9c325caf8a90ade80c54765344cd9bd2abafc3c2a911e7bbb34807a82bac35fd`) from [Actions artifact](https://github.com/Unjuno/etal/actions/runs/47398604975/artifacts/15876509009). Execute:

```sh
python run_l3.py --archive /absolute/path/to/ETAL_G1_L1_complete_cohort.zip --previous summary.json --out cohort --workers 3
python audit_l3.py
python run_l4.py --source cohort --out cohort4 --workers 3
python audit_l4.py
```

`summary.json` is the original L2B data (included in raw archive, not required for the scientific evaluation of L4 once source checkpoints have been generated). Old outputs cannot be overwritten by the training runners. Audits also run against saved outputs. All results with all seeds, not just winners, are available in the reproducibility archive.

## Next decision

Avoid unconditional global code search. Investigate a trigger based only on completed job outcomes, compare against no-search actor adaptation and matched fixed full information, retain the old code while learning a candidate on replay or simulator experience, and account for acquisition/retention/synchronization cost. The C B-only candidates all failed with warm actor at 10,240 jobs; a separately registered diagnostic needs to isolate actor adaptation under fixed B code and longer matched budgets, or staged exploration, before any G2 claim. Do not tune on C outcomes and then call the same seeds confirmation.
