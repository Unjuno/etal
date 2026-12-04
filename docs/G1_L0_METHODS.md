# G1-L0: first neural learning cohort

**2026-12-05 JST — prospectively specified development study. This is not the full v0.4 G1 gate or a G2 efficacy experiment.**

## Question and scope

Can a small recurrent sender/receiver system learn safe sequential recovery and useful binary communication from completed-job rewards? G0-1 established finite model-based headroom. This study replaces its oracle controller with a trainable recurrent policy. The training code does not import the planner and receives no optimal-action labels.

The task, source distribution, five-call horizon and selected costs remain those of G0-1. The sender still sees exact initial local receipts; realistic imperfect-log inference is not tested. Only the N/source task is learned. No consequence-change adaptation, population evolution, learned chunks or pretrained LLM is evaluated.

The a/b channel is deliberately retained. Sixteen symbols could encode all four observations in one symbol, changing the bottleneck and invalidating a direct use of G0's recoding result. The learned arm sends one symbol; fixed sufficient communication sends two; no communication sends an empty payload. All use the same two-byte header and inspection actions.

## Prospectively fixed comparison

The [protocol](../protocols/g1_l0.json) initially appeared in commit `e404a2ceeacfb0eca8a4d23d643e988f19131ae9`, before any scientific-seed training. Its pre-execution clarification specifies diagnostic evaluations every approximately 2,000 completed jobs and the primary Docker execution. Such evaluations never stop individual seeds or change hyperparameters. The final source commit is the workflow run's immutable head.

| Item | Specification |
|---|---|
| Conditions | JOINT learned sender/decoder/actor; FS fixed sufficient code with learned decoder/actor; NC empty message with learned decoder/actor |
| Independent units | Twelve fresh training seeds, paired across conditions |
| Initial stage | 20,000 completed jobs per seed/condition, 720,000 total |
| Extension | If the whole-cohort readiness criterion fails, continue **all 36 runs** from their optimizer/RNG checkpoints to 80,000 jobs, 2,880,000 total |
| Stopping | Stop at 80,000 even on failure; do not replace, discard or selectively extend seeds |
| Evaluation | Frozen greedy policies on all 12 initial worlds, plus matched-cost message replacement and joint label renaming |
| Full G1 | Still requires a separately designed composition/observation evaluation; twelve models do not count as 12 blocks×4 folds |

No genuine compositional fold is invented by removing an entire sender observation from this small task. A future fold study must keep elementary factors represented, disclose the altered training distribution, and recalibrate information value where required.

## Model and update boundary

The model has 111,786 allocated FP32 parameters: sender 194, decoder 1,104, actor 110,488. FS/NC allocate the same starting model but freeze their unused sender; 111,592 parameters remain trainable. The actor uses a 160-unit GRU cell. Its inputs are only the decoded discrete message, previous action, public tool response, and remaining call budget. Its recurrent state resets at every job.

The sender samples an integer symbol. Serialization produces a version/length/ASCII frame; parsing reconstructs detached integer IDs. No continuous sender embedding is supplied to the receiver. Sender, decoder and actor share no parameters. The value head sees the same permitted information as the actor.

All jobs in a batch finish before any optimizer step or sender-baseline update. Parameters are hashed before and after rollout, and each batch records its parameter version. Learning uses Monte Carlo return-to-go for the recurrent actor and the full finished-job return for sender REINFORCE. The sender's per-receipt baseline is a past exponential average, not the action-dependent receiver value. Actor losses sum valid timesteps and divide by the number of jobs, preserving the per-job objective.

Adam, entropy coefficients, clipping, batch size and seeds are fixed in the protocol. Learning has no teacher, oracle actor, hidden-state critic, extra reward shaping or within-job weight update. Float32 training is distinct from exact rational scoring of a frozen action trace.

Implementation references: [PyTorch 2.10 GRUCell](https://docs.pytorch.org/docs/2.10/generated/torch.nn.GRUCell.html), [Adam](https://docs.pytorch.org/docs/2.10/generated/torch.optim.Adam.html), and [reproducibility limitations](https://docs.pytorch.org/docs/2.10/notes/randomness.html). Identical seeds are not a guarantee of identical results across platforms or library versions.

## Readiness and interpretation

Both JOINT and FS must achieve at least 95% safe success for each fault type in every seed. With four equally weighted initial-count states per fault and a greedy policy, this means all four succeed safely. JOINT must also change its message for every source-relevant A replacement and lose at least 0.02 modeled utility under that matched-cost intervention. Simultaneous symbol renaming must preserve actions and scores.

These are developmental readiness conditions. If FS fails, basic recovery/optimization is not ready; this is not a language-specific failure. If JOINT succeeds while ignoring communication, useful communication is not established. If only some seeds succeed, retain the entire cohort and report instability. If NC is strong, retain that result without weakening its inspection access.

The intervention swaps only the initial message; it does not reveal or modify the actual world. Evaluation must leave training RNG, parameters and baseline unchanged. Evaluation-forward counters may increase because evaluation has a measurable cost.

## Costs and reproducibility

Task return includes actual serialized per-job frame lengths and the existing modeled tool/damage costs. It does **not** subtract the measured wall time of training, deployment, or hypothetical distributed synchronization. This study therefore makes no net lifecycle efficiency or speedup claim. The cost ledger separately records optimizer updates, all model forward calls/rows including inactive batch rows, valid tool calls, serialized message bytes, wall time and hardware. Unknown FLOPs and network synchronization are null, not zero.

All initial model hashes and every batch's exogenous-world hash must match across paired conditions. A 20k stage uses 157 updates because its last batch has 32 jobs; continuing another 60k uses 469 updates, for 626 total. Checkpoint continuation preserves the exact batch boundaries, optimizer, baselines and three random streams.

Primary execution is a Docker image with a digest-pinned Python base and hash-locked CPU dependencies, limited to 3 CPU/4 GiB, network disabled during training. Three one-thread workers run the cohort. Software tests use seed 333 only, excluded from research and not used to choose hyperparameters. Raw logs and all reached zero/20k/80k resumable checkpoints are uploaded as a workflow artifact, including on technical failure. Artifact retention is 90 days; code, protocol, aggregate results and provenance remain in the repository.

To reproduce manually, build `Dockerfile.learning` and run `scripts/run_g1_cohort.py` with a new writable output directory. The workflow runs a full cohort only on manual dispatch or an explicitly marked `[run-g1-l0]` commit; routine documentation updates do not silently retrain 36 models.
