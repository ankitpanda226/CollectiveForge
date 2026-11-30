# Validation status — November 29, 2026

## Actual timelines and two-node execution verified — jobs 3938/3939

Both jobs passed all 13 checks; each source manifest matched all 32 hashes.
Re-parsed CUDA activity traces matched saved analyses: serial overlap zero,
concurrent aggregate intersections 183.229/169.343 us on the two GPUs across two
operations. This is instrumented timeline evidence, not a speedup measurement.
The two-node sweep completed 24 steps and 72 rank processes on cook053/cook054,
with exact CPU agreement and verified UUID placement. All 24 aggregate samples
and six summaries matched recomputation. At 16 MiB/rank, algorithm bandwidth was
1.088 GB/s for two ranks and 0.781 GB/s for four; this does not establish efficient
scaling. See RUN_3938.md and RUN_3939.md for full scope and evidence.

## Timeline / two-node completion pass prepared — remote validation pending

A C-callable native overlap library supports attempted Torch/CUPTI trace capture;
parsing requires actual compute/NCCL kernel events on two devices. A separate
Slurm/NCCL rank executable and controller prepare two- and four-rank runs across
two T4 nodes, verifying host/GPU UUID placement. All seven local CPU groups pass.
Both jobs rerun the 13-check regression suite. Trace capture prepares two worker
processes; the distributed study prepares 24 steps / 72 rank records. These are
local implementations, not new GPU/timeline/multi-node evidence. See COMPLETION_PASS.md.

## Independent-work scheduling verified — job 3918

All 11 checks and 48 worker processes passed on two T4 GPUs with NCCL 2.29.3.
All 23 source hashes matched. Raw records matched 192 unique samples, and all
24 summaries were recomputed. Both active output-error maxima were zero against
CPU references; 54 NCCL log files contained only version banners. Concurrent
scheduling had lower times in all 48 paired trials, with serial/concurrent median
ratios 1.02–1.53× across six workloads. This is synthetic independent compute and
communication, not timeline proof, custom transport or a training speedup.
See RUN_3918.md for ranges, controls, timing and evidence.

## Compute/communication overlap prepared — GPU validation pending

A separate collectiveforge_overlap executable adds communication-only,
compute-only, per-device serial and concurrent-eligible schedules. Independent
FP32 FMA work uses separate buffers and a CPU FMA oracle. Nonblocking streams
and an explicit event wait enforce the serial control; every iteration waits for
both streams on all ranks. The existing blocking AllReduce executable is intact.

All five local CPU groups pass, including protocol/rotation/aggregation checks,
retained worker failures/timeouts and the mocked overlap submission workflow.
The dedicated two-T4 overlap job prepares 11 checks, 48 processes, 192 samples
and 24 summaries. CUDA compilation, GPU correctness and performance are pending.
No overlap speedup or actual concurrent kernel execution is claimed yet.
See COMPUTE_OVERLAP.md for exact work, timing and limitations.

## Repeated AllReduce baseline verified — job 3833

All six tests passed without GPU skips. All 17 source hashes, 40 processes,
80 unique samples and 20 recomputed summaries were verified. Both backends
matched the CPU sum exactly in every sample. WARN-level files contained only
version banners. On two T4s, NCCL had lower medians on six of ten payload sizes;
at 64 MiB/GPU it reached 7.12 GB/s and was 9.16× faster than simple host staging.
Host staging had lower medians at the four smallest sizes. See RUN_3833.md for
timing scope, spread and historical comparison limits. The repeated baseline
is complete; custom transport, multi-node and overlap remain unimplemented.

## Repeated measurement sweep prepared

Ten message sizes (4 bytes–64 MiB per GPU), four process trials each, are
prepared for two T4s: 40 processes / 80 samples. NCCL WARN logging replaces
INFO/ALL. Both backends now use equal warmups/iterations and synchronize every
operation; this timing method differs from job 3747. Three local CPU groups
passed. The expanded six-test GPU/CPU suite and all new measurements remain
pending. See BENCHMARK_SUITE.md for exact timing scope and audit steps.

## Verified locally

- CMake CPU Debug configure/build with AppleClang 21.0.0.
- CTest CPU reference suite: passed.
- Bash syntax for setup, sync and Slurm scripts: passed.
- Direct invocation of cook.sbatch without SLURM_JOB_ID: rejected.
- Sync, immutable submission snapshot, sbatch invocation and result fetch: passed against a
  temporary local SSH/Slurm test double using real rsync and tar, including
  repository paths containing spaces.
- Invalid partition input: rejected before connecting.

## COOK configuration

User-supplied module and partition output confirmed cuda/12.6.3,
cmake/3.31.10, ninja/1.13.0 and python/3.10.21. config/modules.sh now loads
these exact module names. gtx is the reported default partition; each partition
has a two-hour maximum. See COOK_ENVIRONMENT.md for the evidence boundaries.

The selected workflow uses the user's password-authenticated Terminal:
code locally, upload a source snapshot, submit via Slurm, download results,
and analyze locally. No SSH key is required. The assistant does not authenticate
to COOK or receive passwords.

## Verified on COOK — job 3744

CUDA compilation and NCCL linking passed. CPU reference and workflow tests
passed. The two-GPU test initialized two GTX 1080 Ti devices, then a NCCL call
returned an unhandled system error. Overall job failed (CTest exit code 8),
with no final benchmark. NCCL header version is 2.29.3. See RUN_3744.md.

## Verified on COOK — job 3747

The t4 allocation on cook053 built and passed all three tests. The final
262147-element two-GPU AllReduce benchmark completed with exit status 0,
with exact CPU-reference agreement on both Tesla T4 devices. NCCL header/runtime
versions matched at 2.29.3. See RUN_3747.md for provisional timings and limits.

## Remaining work

Jobs 3745/3746 diagnosed NVML/CUDA initialization failures on cook033/cook034.
Those nodes remain excluded; the underlying cause requires administrator
investigation. The prepared administrator report has not been sent.

Reduce diagnostic logging and collect independent repeats across message sizes
for a clean performance baseline. Advanced roadmap features listed in the README
remain unimplemented.

## Snapshot workflow correction — November 29, 2026

The first TensorForge COOK run exposed a basename assumption in the workflow
test: remote snapshots have timestamped directory names. Project identity now
comes from config/project-name instead. Each project's workflow regression
fixture executes from a timestamped folder with spaces in its parent path.
The correction is shared across all three projects.

## Professor-guide review — November 29, 2026

Read both supplied COOK guides and reviewed execution, resource usage, GPU
visibility, storage, authentication and module setup. See COOK_GUIDE_REVIEW.md
for page references and differences. Batch scripts now keep nounset disabled
through profile/module setup and bound CPU-library threads to the allocation.
These shell edits are locally checked; execution on COOK remains pending the
next actual workload, with no extra GPU job requested solely for this review.

## SSH convenience configuration

User chose a dedicated SSH key while keeping user-operated uploads/jobs. The
project config now references ~/.ssh/id_ed25519_cook with macOS agent/keychain
support. Both key files were absent at inspection; creation, public-key upload
and authentication remain pending the user's Terminal steps. No encryption
settings or warning suppression changed. See SSH_KEY_LOGIN.md.

## SSH key verified in user Terminal

User-supplied output showed SSH_OK for the project configuration with BatchMode
on after key creation/public-key installation/agent loading. User-operated
uploads and jobs remain the chosen workflow. No warning suppression or server
SSH configuration change was made.
