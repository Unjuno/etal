# G1-L0 prospective independent readout review

**2026-12-05 JST. Status: interpretation and audit criteria fixed before this reviewer receives cohort outcomes.**

The reviewed implementation is the G1-L0 source-learning study under `protocols/g1_l0.json`, with the execution source identified as commit `9350bd7fa4245e0e979d49ed33015ae12c3815de`. This review does not report a completed cohort, a passed readiness gate, or a scientific outcome. The implementation review was performed separately from the learner author; it is an internal independent-role review, not external peer review or formal verification.

## 1. Question and scope

The question is whether a small recurrent agent learns safe sequential recovery and causally useful one-symbol communication from completed-job rewards in the unchanged G0-1 source task. The study has three conditions: jointly learned communication (JOINT), fixed sufficient encoding with a learned decoder and actor (FS), and no message with a learned constant decoder and actor (NC).

It is a 12-seed development study without held-out composition folds. It does not by itself satisfy the full v0.4 G1 plan and cannot establish G2 adaptation efficacy. The task uses exact initial receipts, a binary one-symbol channel, one first-WRITE fault, and the source N transition contract. There is no consequence-shift training, natural language, pretrained LLM, or learned computational chunk.

## 2. Implementation review finding

No blocking scientific or information-boundary defect was found in the reviewed learner, runner, or cohort extension rule. The separate executable tests remain a required complement to this source-level review.

Confirmed by inspection:

- The actor selects individual operations from learned GRU outputs. There is no exact-planner actor or teacher-action supervision.
- The sender samples a discrete symbol. Detached integer IDs pass through actual in-memory framing and parsing before the decoder; a continuous sender activation does not reach the actor.
- Actor and critic inputs are the message, previous action, public tool observation, remaining calls and recurrent history. They do not contain the sampled future fault or evaluator counters.
- Weights remain unchanged throughout each rollout batch, with one optimizer update after all jobs finish. Recurrent state is reset between jobs.
- Sender REINFORCE uses the finished-job return and an earlier per-receipt EMA baseline. The baseline is updated only after the completed batch.
- FINALIZE is explicit and consumes a call. Horizon exhaustion is not success, and irreversible damage is charged once at termination.
- FS and NC have the same initial allocated tensors as JOINT, but their unused sender is frozen and never called. Their decoder and actor remain trainable.
- Environment, sender and actor RNG streams are separate. All arms consume prescribed draws even when an arm does not use a sender or a row has already terminated.
- Checkpoints retain model, optimizer, baselines, RNG state, completed-job counts and evaluation scheduling. Evaluation does not consume training generators.
- Every run reaches 20k before the first cohort gate; if the complete gate fails, every run resumes to 80k. There is no selective extension or replacement of seeds.

The summary's code-partition lookup was corrected before the cohort to use the evaluator's `code_partition` key. That was an output-schema issue, not an observed scientific result or a change to the learning algorithm.

## 3. Recompute from the world records

Every frozen greedy policy is evaluated on all twelve worlds: four initial A/B count configurations and three first-WRITE fault types. Each initial count configuration has probability one quarter. Within it, no fault has probability one half, while pre-WRITE failure and post-commit acknowledgement loss each have probability one quarter. Consequently, each no-fault world has probability one eighth and each of the other worlds has probability one sixteenth.

**Do not take an unweighted mean of the twelve worlds.** The saved per-world `probability` and `utility_exact` fields permit exact rational aggregation. Independently recompute success, safe success, hazard, calls, writes, inspections, repairs and utility from the world records and compare them to the saved aggregate. Recompute fault-conditional scores by dividing each fault's weighted contribution by its total probability mass.

Where possible, inspect action/observation traces and independently verify their final persisted-state scoring. The recorded initial state and fault fields are evaluator data; their presence in an output artifact does not mean they were actor inputs.

The finite evaluation does not have Monte Carlo sampling error. It still has uncertainty from training seeds, model assumptions, implementation, and future environments. Twelve worlds are not twelve independent trained models. Repeating a deterministic world does not provide new independent evaluation evidence.

## 4. Apply the prospectively fixed gate

| Component | Required check |
|---|---|
| Basic skill | Every JOINT and FS seed has at least 95% safe success within every fault type |
| Finite resolution | Four equally weighted count states occur per fault, so 95% requires four of four safe successes |
| Communication | Every JOINT seed has actual changed-message coverage equal to one and a baseline-minus-swap utility loss of at least 0.02 |
| Technical validity | Information, environment, resume and reproducibility checks are valid; unresolved technical defects are not ordinary scientific failures |
| Stage extension | If the full gate fails at 20k, all 36 runs continue from the saved state to 80k |
| Final budget | Stop at 80k regardless of outcome; preserve all seeds and the 20k results |

NC is an essential control but is not part of the specified JOINT/FS readiness conjunction. Do not silently add an NC requirement after observing outcomes. Conversely, a strong NC result must be reported even if JOINT passes the readiness gate; a readiness PASS is not a claim of superiority to NC or practical net efficiency.

The twelve seeds, paired across three conditions, are the independent training units. There are 36 condition-specific models, not 36 independent paired contrasts. If the 80k stage is reached, the final total is 2,880,000 training jobs; adding the earlier 720,000 again would double-count the resumed jobs. Stage runtime and total runtime need the same care.

## 5. Read the interventions conservatively

The A-swap intervention replaces a message with the greedy message for an initial receipt that has the same B value and the opposite source-relevant A value. The actual world, fault and message length remain fixed. The frozen actor may then choose a different trajectory; the resulting difference is the intended intervention outcome.

Report both attempted coverage and actual changed-message coverage. An attempted intervention whose transmitted symbol is unchanged is not evidence of communication use. Recompute the utility difference from exact saved values when applying the 0.02 threshold; do not round scores first.

The simultaneous-renaming control flips transmitted a/b and swaps the decoder's corresponding embedding rows. Both action traces and utility should be unchanged. An isolated one-sided symbol flip is a different intervention and should not be described as harmless renaming.

A code partition is invariant to symbol names, but it is not by itself proof of useful semantics. A message intervention can demonstrate causal use within this task; it does not establish efficient communication, complete mediation, natural-language meaning, or cross-task adaptation. A successful binary partition may depend on both A and B, so do not label every successful partition a pure encoding of A without inspecting its table and behavior.

## 6. Learning curves and checkpoint selection

Use the actual `jobs` values on the horizontal axis. With batches of 128, the approximately 2k diagnostic evaluations do not necessarily occur at exactly 2,000, 4,000 and so on. Stage-ending remainder batches produce the exact 20k and 80k endpoints.

The zero-job evaluation is saved separately as `evaluation_000000.json`; it need not appear in `learning_curve.json`. Include it explicitly when displaying an initialization baseline. The 80k curve is cumulative and includes the earlier 20k history; do not concatenate it with the 20k curve and duplicate those points.

Only the declared 20k/80k whole-cohort gates determine continuation. Do not select each seed's best intermediate checkpoint, average their individual maxima, replace a failed endpoint with an earlier success, or hide a later collapse. Diagnostic curves may explain training instability, but they are not additional confirmatory tests.

Distinguish stochastic training returns from frozen greedy evaluation scores. They concern different policies and sampling conditions. A high greedy score does not establish that the still-stochastic training policy has the same safety or success rate.

## 7. Failure attribution

| Observation | Supported interpretation | Unsupported leap |
|---|---|---|
| FS fails basic skill | The chosen architecture, objective, exploration or budget has not established reliable task competence | Communication adaptation is generally impossible |
| FS succeeds while JOINT fails | The joint communication-learning setup is a plausible bottleneck under these conditions | Every learned communication scheme is inferior |
| JOINT succeeds but swap coverage or effect fails | Task recovery is learned without establishing the required causal communication use | A useful language has emerged |
| Some JOINT seeds pass and others fail | The fixed learning setup is unstable across the declared cohort | Discarding the failed seeds establishes readiness |
| NC is competitive or better | Inspection and action learning may be sufficient or easier to optimize | The no-message control should be weakened |
| JOINT and FS pass every required seed and communication passes | The narrow G1-L0 readiness condition is met | Full v0.4 G1, G2 adaptation efficacy, or practical net efficiency is established |

The readout should give each arm's seed values, median and range, plus the number of seeds passing each component. Any paired mean differences or intervals are descriptive development analyses, not confirmatory proof or substitutes for the all-seed readiness criterion.

## 8. Cost and provenance limits

Per-job utility includes the modeled message, action and damage fees. The scalar units are normalized task utility, not seconds or currency. Training and evaluation wall time, optimizer updates, forward calls, processed rows and serialized message bytes are recorded separately.

Actor computation continues for all batch rows across five steps, including rows that already terminated. Use the recorded total processed rows when discussing compute; summing only valid environment calls understates the work performed. FS/NC allocate an unused sender for initialization comparability but do not run or train it. Allocated parameter equality is not equal trainable parameters or equal FLOPs.

FLOPs, deployment and distributed synchronization costs are not completely measured. Do not replace the unknown fields with zero or compare G1-L0 final task utility directly to G0-1's lifecycle score that included initial deployment and a specified migration fee. There is no migration phase in this source-learning cohort.

Report the actual container image, commit, protocol hash, dependency versions, CPU, thread count, worker count and resource limits from artifacts and CI logs. Deterministic algorithms and saved RNG state support reproducibility in the tested runtime; they do not prove bit-identical neural training on arbitrary CPU architectures.

## 9. Artifact audit when outcomes arrive

The independent outcome audit should verify the artifact manifest, expected seed/arm coverage, stage counts, zero/stage checkpoints, parameter and world-stream pairing, recorded freeze assertions, exact world-weighted metrics, intervention coverage/effects, symbol-renaming results, and the gate decision. Confirm that every extension followed the declared cohort-level rule. Inspect failed-seed traces and the full curves before attributing a failure to language learning.

This document is prospective. The final outcome audit should record what was actually checked and any limitations; none of the checks listed here should be reported as completed solely because they were planned.

---

## 10. Actual outcome audit — 2026-12-05 JST

**This section was added after receiving the completed cohort artifacts. Sections 1–9 above preserve the prospective review; the diagnoses and next-study suggestion below are explicitly post hoc. No new training, learner changes, or changes to the frozen G1-L0 protocol were made for this audit.**

### 10.1 Evidence and independently completed checks

The execution source is commit `9350bd7fa4245e0e979d49ed33015ae12c3815de`, with the successful cohort recorded in [GitHub Actions run 47369630297](https://github.com/Unjuno/etal/actions/runs/47369630297). The audit used the downloaded immutable raw artifact, rather than relying on the generated interpretation. Repository evidence includes the [final summary](../results/g1_l0/final_summary.json), [execution ledger](../results/g1_l0/execution_ledger.json), [raw artifact manifest](../results/g1_l0/raw_artifact_manifest.json), and [per-seed analysis](../results/g1_l0/analysis/per_seed.csv).

This reviewer independently checked:

- All **617 manifest entries**, including the checkpoint bytes, against their recorded sizes and SHA-256 hashes.
- **252 saved evaluations and 3,024 world traces**: all 36 initial evaluations and all baseline, A-swap and simultaneous-renaming evaluations at both stage endpoints. A separate simple trace replay checked the recorded observations, first-WRITE fault consumption, persisted counts, irreversible damage, finalization, action counts, and success. Rational action, damage and message costs and the weighted aggregate and fault-conditional scores agreed with the artifacts.
- All **22,536 batch records**: 626 updates and 80,000 completed jobs per condition/seed; recorded within-rollout freeze assertions; continuous module-hash chains through the 20k boundary and final endpoint; unchanged unused sender weights in FS/NC; paired initial tensors and paired exogenous world-index hashes across arms.
- All **72 stage executions** returned exit code zero, with exactly 36 at 20k and 36 at 80k. The recorded first-stage failure and extension of the whole cohort agree with the prospective rule. The final total is **2,880,000 jobs**, including the resumed first-stage jobs.
- Simultaneous symbol-and-decoder renaming preserved every saved endpoint trace and score. A-swap message coverage agreed with actual transmitted-message differences.
- Every run contains 40 cumulative diagnostic curve points from 2,048 through 80,000 jobs, plus the separately saved zero-job evaluation. No saved point was substituted for the declared endpoint.

These checks establish consistency of the available artifacts and saved behavior. Hash checks and logged freeze assertions are not substitutes for the separately reviewed information boundaries, executable software tests, or a complete independent rerun of training. This reviewer did not rerun the neural cohort or claim independent replication on different hardware.

### 10.2 Final outcome and learning curves

**The frozen decision is `FAIL_WITHIN_G1_L0_BUDGET`.** FS learned the task in all seeds, while JOINT and NC did not reach the basic-skill requirement. The communication requirement also failed for every JOINT seed.

| Condition | Basic-skill pass count | Final safe success, median [range] | Final hazard, median [range] | Final task utility, median [range] |
|---|---:|---:|---:|---:|
| JOINT | 0/12 | 0.5 [0.5, 0.5] | 0 [0, 0] | 0.3200 [0.3000, 0.3200] |
| FS | 12/12 | 1.0 [1.0, 1.0] | 0 [0, 0] | 0.75875 [0.7550, 0.7625] |
| NC | 0/12 | 0.5 [0.5, 0.5] | 0 [0, 0] | 0.3700 [0.3500, 0.3700] |

Measurement conditions: 111,786 allocated parameters, source-N task, 12 independent paired seeds, 80,000 training jobs per run, batch size 128 with the declared remainder batches, and exact weighted greedy evaluation of the 12 finite worlds. The recorded runtime was CPU float32, PyTorch 2.10.0+cpu, NumPy 2.3.5, Intel Xeon 6975P-C, one Torch thread per worker, up to three workers, and a Docker limit of three CPUs and 4 GiB. CPU clock was uncontrolled. Utility is dimensionless modeled task return; it is not a measured speedup or monetary saving.

All JOINT and NC endpoints also have safe success 0.5 separately for each fault type. The saved JOINT and NC curves never exceed 0.5 safe success. FS has one basic-skill pass at 20k; its first recorded perfect all-fault evaluations occur between 20,000 and 28,064 jobs across the 12 seeds. Those curve crossing times are descriptive and do not replace the 80k endpoint or introduce an earlier stopping rule. See the [learning-curve data](../results/g1_l0/analysis/learning_curves.csv).

### 10.3 What failed behaviorally

**Observed:** Every final JOINT and NC baseline trace uses only `WRITE_B` and `FINALIZE`. None uses `WRITE_A`, `INSPECT_A`, `INSPECT_B`, or repair. The models sometimes retry or redundantly repeat the idempotent B write. Across all seeds they finish safely in every world whose initial A count is already one, and fail in every world whose initial A count is zero.

The 0.5 success rate is therefore not an unexplained aggregate: the agents complete the easy, idempotent part and leave the append-sensitive A record unchanged. Zero damage is attained together with leaving half the jobs incomplete. The result does not demonstrate reliable safe recovery of the full task. The [final world traces](../results/g1_l0/analysis/final_world_traces.csv) expose this distinction directly.

**Inference:** The learned policies have settled on an A-avoiding strategy under this reward, exploration, architecture and budget. FS establishes that this actor architecture can learn completion when it receives the fixed sufficient two-symbol encoding. The present comparison cannot separate the difficulty of learning with a single informative symbol from the difficulty of jointly establishing the sender/receiver convention, because FS also changes the supplied information and message length.

**Unresolved mechanism:** A sender/receiver coordination or credit-assignment problem is consistent with the evidence. It has not been experimentally isolated from receiver exploration, entropy regularization, optimizer dynamics, or the training budget. Calling this a proved optimization local minimum or a general impossibility of learned communication would exceed the evidence.

### 10.4 Sender collapse versus receiver use

The phrase “the sender collapsed” is not an adequate cohort-level diagnosis.

| Final greedy partition of the four receipts | JOINT seeds |
|---|---:|
| Constant message | 1 |
| B-only split | 3 |
| Parity split | 2 |
| Three receipts versus one receipt | 6 |
| A-only split | 0 |

Eleven of twelve greedy codebooks are nonconstant. The final conditional sender entropy has median **0.680881 nats**, range **0.648489–0.691897 nats**, compared with a binary maximum of approximately 0.693147 nats. This is high stochastic uncertainty, not a confidently constant sender across the cohort. A greedy symbol table discards this uncertainty. In particular, seeds 2026120505 and 2026120512 already had A-only greedy partitions at initialization, with high-entropy sender distributions and untrained actors; neither retained an A-only partition at 80k. Thus a favorable partition by itself would have been weak evidence of learned task semantics.

**Receiver behavior:** Ten of the eleven seeds with nonconstant codebooks produce identical baseline traces across initial count states within each fault type. This shows no observed behavioral use of their differing symbols along those finite greedy trajectories. It does not establish that their action probabilities or behavior under every untested history are identical. The one constant-codebook seed's baseline and A-swap cannot test its response to an alternative message.

**Important exception:** Seed **2026120511** changes two traces under A-swap. In world 0, swapping the message introduces an extra B write, reducing utility by 0.02. In world 6, it removes an extra B write, increasing utility by 0.02. Each world has probability one eighth, so the effects cancel exactly in the aggregate. Neither world's safe-success status changes. This is causal symbol sensitivity affecting redundant work, despite a zero average utility loss.

Consequently, “all actors ignored the symbols” and “zero intervention loss means no action changed” are both incorrect. The supported conclusion is narrower: **no seed established net task-useful A communication, and no final JOINT policy used information to complete the missing A record**. Four seeds have zero actual A-swap coverage, six have coverage one half, and two have coverage one; every seed has zero net A-swap utility loss. The [communication diagnostics](../results/g1_l0/analysis/communication_diagnostics.json) agree with this independent raw-trace inspection.

### 10.5 Minimum next falsifiable diagnostic — proposed, not executed

Use a **fixed deterministic A-only one-symbol control**, sending `a` when the exact initial A count is zero and `b` when it is one. Keep JOINT's three-byte frame, two-slot decoder with PAD, actor, reward, initialization pairing, exogenous draws and declared budget. Allocate and freeze the unused sender as in the existing fixed controls. This changes whether the relevant one-bit convention must be learned, while preserving the one-symbol receiving interface. Its purpose is to diagnose the current failure; it is not a demonstration of language evolution.

The channel's adequacy can be checked constructively without a new neural run. An actor that knows this convention can first write B, retry B if the first write times out, then write A only if the received initial A bit was zero, and finalize:

Variables and inputs for this constructive algorithm (not additional learned-model inputs):

| Quantity | Meaning / 意味 | SI unit | Definition | Domain / assumptions | Type |
|---|---|---|---|---|---|
| Initial A count | 初期A記録数 | 1 (count) | Count encoded by the fixed one-symbol sender | 0 or 1; exact initial receipt | Integer scalar |
| Initial B count | 初期B記録数 | 1 (count) | Hidden initial count of the idempotent record | 0 or 1; not required by this policy | Integer scalar |
| First-WRITE fault | 最初の書込みの故障種別 | Not applicable | Evaluator label identifying no fault, pre failure or acknowledgement loss | Exactly one pending injection, consumed by the first WRITE | Categorical scalar |
| Public response | 公開ツール応答 | Not applicable | Response observed after the first B write | OK or TIMEOUT; does not reveal pre versus ack | Categorical scalar |
| Calls | 呼出し回数 | 1 (count) | Number of executed actions including FINALIZE | Nonnegative integer, at most 5 | Integer scalar |

| Initial A count | First-WRITE fault | Valid complete action sequence | Calls |
|---|---|---|---:|
| 0 | none | WRITE_B, WRITE_A, FINALIZE | 3 |
| 0 | pre or ack | WRITE_B, WRITE_B, WRITE_A, FINALIZE | 4 |
| 1 | none | WRITE_B, FINALIZE | 2 |
| 1 | pre or ack | WRITE_B, WRITE_B, FINALIZE | 3 |

B is idempotent, so repeating it cannot cause duplication. The first B write consumes the only pending fault; a retry completes B after a pre failure and is harmless after acknowledgement loss. Any subsequent A write therefore commits once without a remaining fault, and is issued only when the initial A count was zero. Neither the initial B count nor a hidden future-fault input is required. This reaches the goal safely within the five-call horizon in all 12 worlds. It is a feasibility argument, not an oracle actor to insert into training. Call counts are discrete dimensionless counts; task utility and entropy should not be confused with seconds, bytes, or probabilities.

Before launching the new diagnostic, register its identity and analysis separately from the already failed G1-L0 cohort. A minimal continuation would use the same 12 paired seeds and the same prospectively fixed 20k/80k cohort-level budget rule. Retain the all-seed, per-fault 95% basic-skill threshold and the requirement that the A-swap changes every message and causes at least 0.02 net utility loss. In this finite greedy evaluation, the basic threshold again means four of four initial states within each fault type. Record all per-world effects as well as their average, and retain every seed.

| New diagnostic outcome | Supported next decision |
|---|---|
| Fixed A-only passes basic skill and causal communication in every seed | The one-symbol receiver can learn this task under the selected setup. Focus the next intervention on learned sender/receiver convention formation; the particular coordination mechanism is still unresolved. |
| Fixed A-only fails basic skill within the registered budget | Investigate receiver optimization, exploration and reward dynamics in the one-symbol setting before making sender-specific claims. The constructive policy above rules out inadequate channel information as a general explanation. |
| Fixed A-only passes basic skill but fails the communication criterion | Inspect whether it learned an inspection-based alternative or another strategy. Basic completion alone has not established useful decoding of the supplied bit. |
| Technical validity is unresolved | Repair and document the defect under a new version before interpreting a scientific outcome. |

Do not extend the completed G1-L0 budget, relabel its FAIL as a PASS after an added control, or launch consequence-shift/G2 claims on the strength of this diagnosis. A fixed irrelevant B-only control could be added later if a specific competing explanation requires it; it is not necessary to answer the immediate one-symbol learnability question.

### 10.6 Review conclusion and error check

No artifact inconsistency or blocking analysis defect was found in the checked records. The generated readout correctly retains the negative readiness decision, distinguishes exact finite evaluation from seed uncertainty, and identifies the cancellation exception. The current empirical conclusion concerns this source-N, from-scratch GRU cohort only. It does not establish the behavior of natural languages, dialect formation, pretrained LLMs, consequence adaptation, learned chunks, or out-of-distribution generalization.

The unresolved research question is now concrete: **does supplying the correct deterministic A bit through the same one-symbol interface let the receiver learn the complete task under the same optimization budget?** That is the minimum next experiment needed before attributing the failure specifically to endogenous language formation.
