# Reproduction: G0 diagnostics and completed G1-L0 learning

The G0 scientific calculations use only Python's standard library (Python 3.10+ including SQLite). G0-1 is exact finite belief-state planning, **not neural training**. The completed G1-L0 neural cohort has its own pinned CPU PyTorch environment, documented below. The historical original experiment and audit have their own dependencies and are separate.

## G0: local reproduction

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m etal.g0 --out /tmp/g0_grid.csv
cmp results/g0_grid.csv /tmp/g0_grid.csv
PYTHONPATH=src python -m etal.run_g01 --out /tmp/etal-g01
cmp results/g01/grid.csv /tmp/etal-g01/grid.csv
cmp results/g01/codec_metrics.csv /tmp/etal-g01/codec_metrics.csv
cmp results/g01/summary.json /tmp/etal-g01/summary.json
cmp results/g01/representative_traces.json /tmp/etal-g01/representative_traces.json
```

The original G0-0 reference grid has 864 cells. G0-1 has 243 cells, with all 12 initial worlds enumerated. The runner also evaluates target-optimal codec ties and two controls through the independent SQLite implementation: 576 policy/world jobs and 2,085 atomic calls. These deterministic results must reproduce exactly; run times and timestamps will differ.

G0-1 was initially evaluated after [prospective protocol commit c37c867](https://github.com/Unjuno/etal/commit/c37c867cf3479daf2ac7765c25d2182c9540bf07). That is a development-stage freeze, not G2 registration. Source and result hashes are in `results/g01/manifest.json`; hardware, Python, SQLite and execution command are in `results/g01/runtime.json`. The runtime's `parent_git_head` records the checkout at execution; modified source is identified by the separate SHA-256 manifest.

Optional figure generation uses matplotlib; the executed plotting environment used matplotlib 3.10.8. It is not needed for the calculations or tests:

```sh
python scripts/plot_g01.py
```

## G0: container reproduction

The local environment used for initial computation had no Docker or Podman executable. GitHub Actions [run 45714233529](https://github.com/Unjuno/etal/actions/runs/45714233529), at commit `afdbe1bd27b0fddac7f3cf70759521ca20df0cb6`, **successfully built and executed the container**. All 33 tests and all four deterministic G0-1 result comparisons passed both on the host and inside the container. The evidence is also summarized in [ci_validation.json](../results/g01/ci_validation.json). This is the finite diagnostic, not a model-training container.

```sh
docker build -t etal-g01:dev .
docker run --rm --network=none --read-only --cpus=1 --memory=512m --tmpfs /tmp:rw,nosuid,nodev,size=64m etal-g01:dev
docker run --rm --network=none --read-only --cpus=1 --memory=512m --tmpfs /tmp:rw,nosuid,nodev,size=64m etal-g01:dev sh -c 'python -m etal.run_g01 --out /tmp/g01 && cmp results/g01/grid.csv /tmp/g01/grid.csv && cmp results/g01/codec_metrics.csv /tmp/g01/codec_metrics.csv && cmp results/g01/summary.json /tmp/g01/summary.json && cmp results/g01/representative_traces.json /tmp/g01/representative_traces.json'
```

The image runs as unprivileged UID/GID 65534, with writable temporary SQLite files only in the supplied tmpfs. The base is pinned to `python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b`, resolved in the first observed CI build. The workflow records the built image ID; the base digest is in the Dockerfile and build log. No GPU, pretrained model, external API or network is used by the experiment.

The first expanded CI attempt, [run 45713810886](https://github.com/Unjuno/etal/actions/runs/45713810886), passed all 33 host tests, both exact reproductions and the container build. It then stopped because `docker image inspect python:3.12-slim` assumed that BuildKit had separately registered the base tag in the Docker image store. The fix pins the digest already observed in the successful build and inspects only the built experiment image. This metadata failure did not change the experimental code or results; the failed run remains public.

Before any confirmatory run, freeze the source commit, base image digest, dependency lock, configuration, independent evaluator and seed-generation rule. Keep failed runs and report all costs. See the [v0.4 proposal](../history/audit-v0.4/ETAL_research_plan_v0_4.md).

## G0: what these checks do not establish

The sender receives exact initial local receipts; noisy observation inference is untested. The planner knows the transition model; learning and full update cost are unmeasured. SQLite verifies a deliberately finite contract with one injected first-write fault, not actual network loss or power-failure durability. API information boundaries are structural tests, not an OS isolation guarantee. The container's OS limits and the model's observation boundaries address different issues.

## G1-L0: completed neural learning cohort

On 2026-12-05 JST, the prospective source-task cohort completed in GitHub Actions using the frozen [source commit `9350bd7fa4245e0e979d49ed33015ae12c3815de`](https://github.com/Unjuno/etal/commit/9350bd7fa4245e0e979d49ed33015ae12c3815de). [Run 47369630297](https://github.com/Unjuno/etal/actions/runs/47369630297), [job 145168698621](https://github.com/Unjuno/etal/actions/runs/47369630297/job/145168698621), succeeded operationally: all **44 tests passed inside Docker**, all 36 seed/arm runs completed both registered stages, and the artifact upload completed. The [workflow log](../results/g1_l0/workflow_log.txt) records the container tests, image ID and upload metadata.

The **scientific result is `FAIL_WITHIN_G1_L0_BUDGET`**, as recorded in [final_summary.json](../results/g1_l0/final_summary.json). The complete 12-seed by 3-arm cohort continued from 20,000 to 80,000 jobs per run under the frozen extension rule, totaling **2,880,000 completed training jobs**. At 80,000 jobs, FS achieved safe success 1.0 for every seed; JOINT and NC each achieved 0.5 for every seed. No JOINT seed passed the communication criterion. A successful workflow is therefore distinct from a successful research hypothesis. This source-N development cohort does not complete the full v0.4 G1 or an adaptation/evolution experiment.

### Recorded environment and artifact provenance

| Item | Recorded value |
| --- | --- |
| Protocol | [G1-L0-v1](../protocols/g1_l0.json), frozen before training |
| Training Python | 3.12.16 |
| PyTorch | 2.10.0+cpu |
| NumPy | 2.3.5 |
| Training CPU | Intel(R) Xeon(R) 6975P-C |
| Numerical execution | CPU, float32, deterministic algorithms enabled |
| Model allocation | 111,786 parameters per arm; unused sender frozen in FS/NC |
| Batch and concurrency | Batch 128 with exact stage remainder batches; 1 Torch thread per worker; 3 workers |
| Container limits | 3 CPUs, 4 GiB memory, disabled network, read-only root filesystem, writable `/tmp` tmpfs and `/outputs` mount |
| Clock control | Uncontrolled; timing is not a hardware speed benchmark |
| Built image ID | `sha256:cfb11b399e54bb3d9080392fa093ab5a60792cc4030a05ed569cb0498b94f9bf` |
| Raw artifact | `g1-l0-complete-cohort`, ID `15858252718` |
| Uploaded ZIP size | 120,300,692 bytes |
| Uploaded ZIP SHA-256 | `7d2ab73b845b17c66da7eabd55fc46c2710526fc7dad4a6fe1d6363d19d02919` |

The artifact can be requested from the [recorded Actions artifact link](https://github.com/Unjuno/etal/actions/runs/47369630297/artifacts/15858252718), subject to GitHub access and retention. The workflow requests **90 days of retention**; this is not a permanent archive or a guarantee of continued unauthenticated download access. The full ZIP and model checkpoints are **not stored in Git**. The repository retains compact results, logs, analysis, validation reports and the [raw file manifest](../results/g1_l0/raw_artifact_manifest.json). The recorded image ID identifies the observed build; it is not a published registry image that can be assumed available for `docker pull`.

The independent [artifact audit](../results/g1_l0/independent_audit.json) passed **1,326,612 checks with zero failures**, including 3,024 SQLite replays of saved action traces. Separately, [fresh checkpoint verification](../results/g1_l0/checkpoint_verification.json) reloaded all 36 final checkpoints on an Intel Xeon Platinum 8573C host, using Python 3.12.16, PyTorch 2.10.0+cpu and NumPy 2.3.5. All 1,296 world evaluations across baseline, A-swap and consistent renaming matched the saved discrete results and traces. These are integrity and portability checks, not additional training seeds.

### Reproduce training from the frozen source

Run these commands from a checkout containing this report. They create an isolated checkout at the training commit and a new output directory. Building the image downloads the pinned base and hash-locked packages; the tests and training container then run without network access. The original learning image contains the training runner, but not the later analysis and checkpoint-verification scripts.

```sh
etal_frozen_source="$(mktemp -d /tmp/etal-g1-source.XXXXXX)"
git worktree add --detach "$etal_frozen_source" 9350bd7fa4245e0e979d49ed33015ae12c3815de
docker build -f "$etal_frozen_source/Dockerfile.learning" -t etal-g1-l0:reproduce "$etal_frozen_source"
docker image inspect etal-g1-l0:reproduce --format '{{.Id}}'

docker run --rm --network=none --read-only --cpus=1 --memory=2g \
  --tmpfs /tmp:rw,nosuid,nodev,size=512m \
  etal-g1-l0:reproduce python -m unittest discover -s tests -v

etal_training_output="$(mktemp -d /tmp/etal-g1-training.XXXXXX)"
chmod 777 "$etal_training_output"
docker run --rm --network=none --read-only --cpus=3 --memory=4g \
  --tmpfs /tmp:rw,nosuid,nodev,size=512m \
  -v "$etal_training_output:/outputs" \
  etal-g1-l0:reproduce
```

The image uses unprivileged UID/GID 65534. The deliberately writable temporary output directory allows that user to preserve checkpoints and logs while the root filesystem remains read-only. Do not reuse an output directory containing an earlier cohort. The runner retains initialization/20k/80k checkpoints as reached, all batch logs, diagnostics, execution records and file hashes. It extends **all 36 runs**, not selected seeds, if the complete 20k readiness criterion fails.

The [hash-locked learning requirements](../requirements-learning.txt) and [Dockerfile.learning](../Dockerfile.learning) specify the software inputs. Deterministic algorithms do not guarantee bit-identical training across arbitrary CPUs, library versions or build metadata. The observed cross-host check establishes matching frozen inference on the two recorded hosts, not universal training reproducibility.

### Audit an existing raw artifact without training

Download and unpack the complete raw artifact outside the repository. Set `etal_raw_dir` to the directory containing `cohort_start.json`, `artifact_manifest.json` and the three arm directories. To check the original downloaded ZIP, compare `sha256sum` with the SHA-256 above before unpacking. Keep all analysis and verification outputs outside the raw directory.

```sh
etal_raw_dir=/absolute/path/to/unpacked-g1-l0-complete-cohort
etal_verification_output="$(mktemp -d /tmp/etal-g1-verification.XXXXXX)"
chmod 777 "$etal_verification_output"

python scripts/audit_g1_cohort.py "$etal_raw_dir" \
  --output "$etal_verification_output/independent_audit.json"
```

This command uses the standard library and the independent SQLite backend. It checks the exact file inventory and hashes, frozen source/protocol identities, all seed/stage records, paired world-draw hashes, update boundaries, exact scores, saved action replay, and the complete-cohort stopping rule. It does **not** deserialize checkpoints or execute fresh neural inference.

### Recompute the descriptive analysis

The executed plotting/analysis environment used Python 3.12.16, NumPy 2.3.5 and matplotlib 3.10.8. The following creates a separate environment for that analysis; it does not invoke training.

```sh
etal_analysis_environment="$(mktemp -d /tmp/etal-g1-analysis-env.XXXXXX)"
python3.12 -m venv "$etal_analysis_environment"
"$etal_analysis_environment/bin/python" -m pip install numpy==2.3.5 matplotlib==3.10.8
"$etal_analysis_environment/bin/python" scripts/analyze_g1_cohort.py \
  --raw "$etal_raw_dir" \
  --out "$etal_verification_output/analysis"
```

The script emits all seed/stage results, arm medians and ranges, paired-seed differences with deterministic exploratory bootstrap intervals, learning curves, communication diagnostics and the compute ledger. The independent unit is a training seed. Finite evaluation worlds and repeated saved-trace replays are not treated as extra independent models. `--allow-missing-checkpoints` can inspect a compact copy, but explicitly records omissions and cannot replace a strict audit of the full artifact.

Publication integrity correction: the initial result commit `f7dcacd7165db0086c8380a96020ebd741d02bc8` normalized CRLF to LF in five analysis CSV files while their manifest retained the original byte hashes. A post-publication comparison detected this discrepancy; CSV values and all scientific conclusions were unchanged. The follow-up restores the original generated bytes and adds a CI gate checking the exact inventory, sizes and SHA-256 of all fourteen analysis files. The original manifest and raw experiment archive were not regenerated or altered to hide the mismatch.

### Reload checkpoints and run fresh frozen inference

Using the image built above, mount the post-run checker and raw records read-only. Only the separate verification output is writable. This executes baseline, A-swap and consistent symbol-renaming evaluations for every final checkpoint; it does not update model weights or train additional jobs.

```sh
docker run --rm --network=none --read-only --cpus=1 --memory=2g \
  --tmpfs /tmp:rw,nosuid,nodev,size=512m \
  -v "$etal_raw_dir:/raw:ro" \
  -v "$PWD/scripts/check_g1_checkpoints.py:/app/scripts/check_g1_checkpoints.py:ro" \
  -v "$etal_verification_output:/outputs" \
  etal-g1-l0:reproduce python scripts/check_g1_checkpoints.py /raw \
  --output /outputs/checkpoint_verification.json
```

The checker compares checkpoint/parameter hashes, exact scores, messages, discrete actions and observations against the saved results. Sender entropy is deliberately not required to be bit-identical across CPUs. Check the emitted `passed` field and process exit status; a stored workflow success or artifact hash alone does not establish fresh inference agreement.

### G1-L0 limits

This is actual from-scratch neural learning from completed-job rewards, but only on the source-N task with exact initial receipts, one first-write fault, a fixed binary alphabet and no held-out composition folds. It does not test learned chunks, natural language, a pretrained LLM, noisy perception or adaptation after a task change. Training/evaluation work and message bytes are separately recorded; FLOPs and actual network synchronization are unmeasured, not zero. The [compute ledger](../results/g1_l0/analysis/compute_ledger.json) separates cumulative worker times from elapsed cohort time. The observed scientific failure must be retained when changing the next development protocol.
