# G1-L1 completed matched one-symbol diagnostic

Decision: **FIXED_A_PASS_JOINT_FAIL**. Source commit 67d411f5d224fff534965a14dacc168ca5e33897. [Actions run](https://github.com/Unjuno/etal/actions/runs/47398604975), job 145270647810 completed every step successfully. All 48 models completed both fixed endpoints (20k/80k), totaling 3,840,000 completed jobs. No selective extension.

| Arm | Safe success (median, range) | Utility median (range) | Basic pass / 12 |
|---|---|---|---|
| JOINT | 0.5 (0.5–0.5) | 0.32 (0.3–0.32) | 0 |
| FIXED_A | 1 (1–1) | 0.81 (0.8–0.81) | 12 |
| FIXED_B | 0.5 (0.5–0.5) | 0.32 (0.305–0.335) | 0 |
| FS | 1 (1–1) | 0.7575 (0.755–0.7625) | 12 |

FIXED_A uses the same 3-byte frame and receiving architecture as JOINT, but supplies A semantics. FIXED_B does not directly supply A; B receipts can still carry useful information. All 12 FIXED_A seeds reach safe success 1 in every fault, A swap coverage 1 and utility loss 1.25. JOINT fails every seed. FIXED_A minus JOINT mean modeled utility 0.4914583333333334, descriptive paired-seed bootstrap 95% interval [0.4879166666666668,0.49541666666666667]. FIXED_A minus FS mean utility 0.04854166666666674; fixed A semantics are imposed, not independently discovered. This isolates joint acquisition from capacity/receiver-only learnability within this protocol, not the precise optimization mechanism.

Audit passed: 821 original manifest files, 30048 hash-chain records, 3456 SQLite replays, 1728 fresh world evaluations. The inference rerun is on the same host, not independent cross-hardware training. Exact source-N finite worlds only; development seeds reused from L0. Full v0.4 G1, learned consequence-shift adaptation, natural-language LM, G2 remain untested.

Runtime CPU AMD EPYC 9V74, FP32, 111,786 allocated parameters, batch128, PyTorch 2.10.0+cpu, NumPy 2.3.5, uncontrolled clocks. Cohort elapsed 276.575152676 seconds. Modeled costs are not actual measured latency or deployment costs. The raw ZIP is 160174096 bytes, SHA-256 sha256:9c325caf8a90ade80c54765344cd9bd2abafc3c2a911e7bbb34807a82bac35fd, Actions artifact 15876509009 ([download](https://github.com/Unjuno/etal/actions/runs/47398604975/artifacts/15876509009), subject to access/retention). Machine-readable summary and audit are extracted from the completed workflow log, not inferred or resimulated. Next: [prospective warm-receiver diagnostic](../protocols/g1_l2_warm.json), explicitly scaffolded rather than from-scratch language discovery.
