# G1-L1: independent finite oracle (development note, not learning evidence)

Registered neural cohort: [67d411f](https://github.com/Unjuno/etal/commit/67d411f5d224fff534965a14dacc168ca5e33897). The oracle was computed separately after protocol registration, and does not alter the learner, reward or stopping rule.

| Code | Frame bytes | Optimal modeled utility | Safe success | Hazard |
|---|---:|---:|---:|---:|
| FIXED_A | 3 | 81/100 | 1 | 0 |
| FIXED_B | 3 | 18/25 | 1 | 0 |
| FS | 4 | 77/100 | 1 | 0 |
| NC | 2 | 19/25 | 1 | 0 |

The independent pure-Python integer-weight belief-state dynamic program enumerates seven legal actions and all possible observations for up to five calls, including explicit finalization. At a terminal or exhausted horizon, it includes the irreversible damage penalty; only explicit successful finalization earns success reward. Integer weights are 2,1,1 for none, pre and ack per receipt pair (total16); utility is accumulated in exact hundredths and frame cost is charged once. Ties favor safe success then lower hazard. There are only two utility-maximizing binary codes among all sixteen: aabb and bbaa. Each of the sixteen computed exact values agrees with the prior G0-1 N, inspect_cost=1/10 rows of [codec_metrics.csv](../results/g01/codec_metrics.csv) after subtracting 3/20 framing cost. FS and NC agree after their corresponding framing cost.

Run: python results/g1_l1/oracle/finite_oracle.py

[Exact results](../results/g1_l1/oracle/oracle_results.json). FIXED_A can write B first, retry B after TIMEOUT, then write A only if necessary; this avoids ambiguous first-write outcomes on non-idempotent A. FIXED_B and NC can inspect A at a cost. Thus one-symbol learning failure is not a capacity-based impossibility. FIXED_B is a control without direct A information, **not** a completely task-irrelevant message: B receipts can have value in selecting efficient actions. This clarifies the wording in the registered protocol without editing it after launch. No claim of generalization, adaptation, novelty priority or neural learning follows from this computation.
