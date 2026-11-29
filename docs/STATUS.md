# Validation status — November 29, 2026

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

## Pending on COOK

Diagnostic job 3745 identifies ncclCommInitAll failing after an NVML lookup of
GPU index 3 on cook033 returned Unknown Error. Header/runtime NCCL versions
match (2.29.3); linking succeeded. See RUN_3745.md for evidence.

Job 3746 ran on cook034 but failed at cudaGetDeviceCount before NCCL started.
That node also reported an unknown GPU1 handle; see RUN_3746.md. The next batch
allocation defaults to t4 and excludes both cook033 and cook034, retaining two
Slurm-assigned GPUs and diagnostic logs. GPU correctness/performance remain
unverified. COOK033_ISSUE.md contains an updated unsent administrator report.
Advanced roadmap features listed in the README remain unimplemented.

## Snapshot workflow correction — November 29, 2026

The first TensorForge COOK run exposed a basename assumption in the workflow
test: remote snapshots have timestamped directory names. Project identity now
comes from config/project-name instead. Each project's workflow regression
fixture executes from a timestamped folder with spaces in its parent path.
The correction is shared across all three projects.
