# ETAL — Evolutionary Task-Adaptive Language

**Research in progress / 研究中 · v0.0.4-dev · 2026-12-08 JST**

[![Finite diagnostic tests](https://github.com/Unjuno/etal/actions/workflows/test.yml/badge.svg)](https://github.com/Unjuno/etal/actions/workflows/test.yml)

[Open research issues (Q1–Q9)](https://github.com/Unjuno/etal/issues?q=is%3Aissue+is%3Aopen) · [Current scope and import status](docs/IMPORT_STATUS.md)

**Research question:** When does changing task-grounded communication after a consequence shift yield a net benefit beyond adapting an action policy, including communication, repair, update and synchronization costs?

状態の出現頻度を変えず、操作の帰結だけを変化させたとき、経験から通信の意味区分を更新することに追加価値があるかを調べる。文字ID、創発通信、小型モデル、逐次ツール失敗を研究対象とする。

## Evidence status

- Historical pilot: useful communication in some runs; net improvement from updating communication was **not established**. The audit found weak initial skill, seed concentration and confounded evolutionary comparisons.
- v0.4 research plan: **proposal, not yet preregistered**. Do not treat planned sample sizes or thresholds as validated results.
- G0 starter: exact single-decision diagnostic with four observable states, binary actions, fixed-width messages and a paid perfect-inspection option. **864 grid cells; 10 local tests passed.** It is an oracle calculation, not learned communication, sequential tool execution, wall-clock speed or a full G0 gate.
- **G0-1 completed:** finite sequential stateful recovery, 243 exact cost cells, one initial message, explicit framing/migration and independent SQLite verification. The prospectively selected cell has modeled lifecycle utility **0.801 vs 0.767** for the strongest listed static control. Forced updating loses in 177 cells. **33 tests passed; 576 SQLite policy/world jobs (2,085 atomic calls) matched.** See the [full report](docs/G01.md), [independent review](docs/G01_REVIEW.md) and [all results](results/g01/).
- **G1-L0 completed — learning gate FAIL:** a 111,786-parameter recurrent learner was trained from completed-job rewards in a pinned CPU Docker container. All 12 paired seeds × JOINT/FS/NC reached 80,000 jobs each (2,880,000 total). Fixed sufficient communication (FS) reached 100% safe success in all 12 seeds; learned one-symbol communication (JOINT) and no communication (NC) remained at 50% in every seed. JOINT's mean A-message-swap utility loss was zero. All outcomes, including this negative result, are retained. See the [Japanese report](docs/G1_L0_REPORT.md), [methods](docs/G1_L0_METHODS.md), [independent review](docs/G1_L0_READOUT_REVIEW.md), and [complete summaries](results/g1_l0/).
- **Technical validation passed:** 44 tests in the learning container, independent exact artifact/SQLite checks, and fresh loading of all 36 final checkpoints with matching greedy behavior on a second CPU. A successful workflow is not a passed scientific gate. [Primary learning run](https://github.com/Unjuno/etal/actions/runs/47369630297).
- Full v0.4 G1 (including held-out composition) and G2–G4 remain pending. G1-L0 learns the unchanged source task only. No learned adaptation after a consequence shift, language evolution, novelty priority, or improved LLM performance is established.

![G1-L0 learning curves](results/g1_l0/analysis/learning_curves.png)

**G1-L1 completed — FIXED_A_PASS_JOINT_FAIL:** 48 models / 3.84M jobs. FIXED_A and FS: 12/12 seeds 100% safe success; JOINT and FIXED_B: all 50%. Independent SQLite and fresh checkpoint audit passed. [Report](docs/G1_L1_REPORT.md) · [summary](results/g1_l1/final_summary.json) · [run](https://github.com/Unjuno/etal/actions/runs/47398604975). **G1-L2 / L2B completed:** 1.2M new simulated jobs. Fixed receiver + sender-only learning 9/12; joint warm 5/12; uniform reward regression with neural sender 10/12 and 8-value table 12/12. Exploration incurred 24.70% simulated hazard. [Report and reproduction](docs/G1_L2_REPORT.md) · [all compact results](results/g1_l2/). Human-specified receiver prior; no autonomous consequence-shift adaptation or full G1/G2.

**G1-L2 container reproduction:** all 2,880 compared fields match, same seeds, [run](https://github.com/Unjuno/etal/actions/runs/47728524515). **G1-L3:** RECENT4 and REPLAY4 each achieve 12/12 scaffolded neural passes with identical endpoint utility; original ONLINE1 10/12. 240k regenerated L2B jobs, zero new unique data, fourfold update count; no replay-specific advantage. **G1-L4 consequence-shift pilot FAIL:** 192 candidates, 1,966,080 training jobs plus 294,912 selection/deployment jobs. Four reused seeds per branch. After changing consequences, two of four selected partitions change, mean final utility improves +0.116875 but all-job modeled utility decreases −0.00962328; optimal B-only code not selected. No full G1/G2 or autonomous language evolution claim. [L3/L4 report and reproduction](docs/G1_L3_L4_REPORT.md) · [L3 results](results/g1_l3/) · [L4 results](results/g1_l4/).

![Sequential diagnostic overview](results/g01/overview.png)

## Quick start

Python 3.10+ with the standard-library SQLite module; no third-party dependency for the finite diagnostics. G0-1 was executed with Python 3.12.14 / SQLite 3.53.1 on CPU; see `results/g01/runtime.json`. From the repository root:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m etal.g0 --out results/g0_grid.csv
PYTHONPATH=src python -m etal.run_g01 --out /tmp/etal-g01
cmp results/g01/grid.csv /tmp/etal-g01/grid.csv
```

The expanded [GitHub Actions run 45714233529](https://github.com/Unjuno/etal/actions/runs/45714233529) **passed**: 33 tests and deterministic G0-1 reproduction both on the host and inside a container with a pinned base digest, networking disabled, a read-only root filesystem, and limits of 1 CPU / 512 MiB. The badge shows the latest workflow status. See [reproduction instructions](docs/REPRODUCIBILITY.md), including the retained first-attempt metadata failure and its correction.

G1-L0 uses the separate `Dockerfile.learning` and hash-locked `requirements-learning.txt` (PyTorch 2.10.0+cpu / NumPy 2.3.5). The standard-library run skips the 11 optional neural tests; the learning image runs all 44 tests. Follow the [G1-L0 reproduction section](docs/REPRODUCIBILITY.md#g1-l0-completed-neural-learning-cohort) for the full cohort, raw artifact audit, analysis, and checkpoint verification. Ordinary documentation commits do not launch another cohort.

## Read in this order

| Path | Purpose |
|---|---|
| [Research protocol v0.4](history/audit-v0.4/ETAL_research_plan_v0_4.md) | Canonical proposed design, hypotheses, gates and decision rules |
| [Prior audit](history/audit-v0.4/ETAL_audit_report_2026_11_26.md) | Negative results, limitations and evidence |
| [Prior art](history/audit-v0.4/references/prior_art.csv) | 22 references and novelty assessment |
| [G0 notes](docs/G0.md) | Diagnostic, assumptions, example results, limits |
| [G0-1 report](docs/G01.md) | Sequential model, all 243 cells, exact optimization, limitations |
| [G0-1 prospective protocol](protocols/g01.json) | Grid and selection rule published before evaluation |
| [G0-1 independent review](docs/G01_REVIEW.md) | Environment, observation boundaries, cost accounting and gate assessment |
| [G1-L0 result report](docs/G1_L0_REPORT.md) | Actual 36-model learning cohort, negative result, failure traces and next diagnostic |
| [G1-L0 prospective protocol](protocols/g1_l0.json) | Frozen seeds, model, reward, information boundary, budgets and readiness rule |
| [G1-L0 independent review](docs/G1_L0_READOUT_REVIEW.md) | Prospective interpretation rules and separate post-run outcome audit |
| [Nine issues](ISSUES.md) | Live GitHub Issues and acceptance criteria |
| [Release and evidence policy](docs/PUBLICATION.md) | Publication, experiment changes, raw data, licensing |
| [Research protocol config](history/audit-v0.4/configs/research_protocol_v0_4.yaml) | Historical machine-readable proposal with unset fields |

## Roadmap

G0 (information value) → G1 (basic skill) → G2 (locked confirmatory comparison) → G3 (independent tool backends) → G4 (population evolution and learned computation chunks). No gate may be skipped to obtain a favorable result.

## Scope and license

Public research scaffold. A software/data license has not been chosen; public visibility does not grant reuse rights. Decide licensing before inviting redistribution or merging externally licensed code. No external papers or pretrained weights are bundled. Large historical raw logs and weights are not committed. The public import includes the core research materials and audit scripts, but is not a byte-for-byte mirror of the local starter archive; see [import status](docs/IMPORT_STATUS.md).
