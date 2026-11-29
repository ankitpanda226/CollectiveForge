# CollectiveForge

Collective communication correctness and measurement laboratory.

## Implemented milestone

- CPU ring ReduceScatter + AllGather simulator with padded uneven chunks.
- Single-process multi-GPU NCCL FP32 sum AllReduce benchmark.
- Independent CPU sum validation for every rank, peer-access matrix and topology logs.
- Simple host-staged D2H → CPU sum → H2D baseline.
- Warmed NCCL timing includes host launch overhead and final stream synchronization.

NCCL benchmark requires at least two visible GPUs and NCCL headers/library.
The COOK batch configuration uses the discovered NCCL installation described in
config/modules.sh. For other hosts, set NCCL_HOME and, if necessary, explicitly
pass -DNCCL_LIBRARY=/absolute/path/libnccl.so.2 to CMake. CPU tests
exercise 1–7 ranks, empty and nondivisible element counts. GPU CTest returns
skip code 77 when insufficient GPUs are visible. The default batch allocation
requests two GPUs; the final benchmark must run and pass before the job succeeds.

CSV algorithm bandwidth = per-rank payload / wall time. NCCL bus bandwidth
uses algorithm bandwidth × 2 × (ranks−1)/ranks. Host-staged bus bandwidth is 0
(not applicable). Both measurements include host overhead; neither is a pure
GPU-event latency measurement. The host baseline is intentionally simple.

The custom ring is a CPU simulation, not a CUDA transport. Custom GPU ring,
NVSHMEM, topology-aware scheduling, multi-node execution, compute/communication
overlap and fault recovery remain future work.

## Local checks (Mac or Linux, no CUDA required)

```bash
bash scripts/test-local.sh
```

When Python 3 and rsync are present, CTest also verifies the remote workflow
with a local SSH/Slurm test double. It does not contact COOK.

## GPU build (Linux NVIDIA host, inside an allocation on COOK)

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/collectiveforge 2 1003
```

Compiler/toolkit compatibility is checked by CMake on the target host. User-supplied
COOK output confirms the CUDA 12.6.3 and CMake 3.31.10 module names; the host
compiler and actual GPU build remain unverified. CUDA 12.6 cannot compile native Blackwell code; use a compatible
newer toolkit for Blackwell, or select a supported T4/1080 Ti allocation.

## NCCL discovery (metadata only)

From your Mac, run:

```bash
ssh -l 'ankitpanda@umass.edu' cook.cs.umass.edu 'bash -s' < scripts/inspect-nccl.sh
```

This reads module configuration and candidate NCCL headers/library paths without
importing PyTorch or running GPU computation. Share the output to configure the
actual dependency path. Finding a library alone does not establish usable headers
or compatibility; the allocated build and two-GPU smoke run must verify those.

## COOK remote execution

User-supplied inspection found NCCL headers and libnccl.so.2 in COOK's PyTorch
installation. config/modules.sh uses those files directly, and cook.sbatch passes
their full paths to CMake. Linking and two-T4 correctness were verified by job 3747.

```bash
bash scripts/cook.sh inspect
# The supplied modules and discovered NCCL paths are configured.
bash scripts/cook.sh submit t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

SSH uses config/ssh_config for cook.cs.umass.edu and ankitpanda@umass.edu.
Run these scripts in your own Mac Terminal and enter your university password
when SSH prompts. A submit may prompt multiple times (mkdir, upload, submission).
Connect to the university VPN if required. The user selected a dedicated SSH key for convenience; see docs/SSH_KEY_LOGIN.md
for one-time Terminal setup. You still control uploads and jobs. Password
fallback remains available. No passwords or private keys belong in this repository.
The scripts use the SSH config directly and do not change ~/.ssh/config.

Project identity is stored in `config/project-name`, so scripts also work from
timestamped source snapshots.

`submit` syncs source without deleting remote files, creates an independent
source snapshot under ~/gpu-projects/CollectiveForge/runs/, and queues a 15-minute
single-node Slurm job. Pass a discovered partition name instead of t4 when
needed. The batch file requests 2 GPU(s), four CPUs and 8 GiB RAM.
Existing remote starter directories are preserved. Compilation, GPU inspection,
tests and benchmarks execute inside the allocation. No CUDA_VISIBLE_DEVICES
is set. Job IDs, source checksums, tool versions, topology, validation output,
CSV and exit status are retained. A failed build/test stops the job.

`fetch` retrieves snapshots and results under results/remote/. Check exit-code.txt,
tests.txt, benchmark.csv and Slurm accounting; COMPLETED alone is insufficient.

## Verified GPU milestone

Job 3747 passed all three tests and completed the two-GPU benchmark on Tesla T4
GPUs on cook053. NCCL and the host-staged baseline both matched the CPU sum
exactly. See docs/RUN_3747.md for measured values and limitations.

The batch file defaults to t4 and excludes cook033/cook034 after observed
NVML/CUDA initialization failures. See docs/RUN_3745.md, docs/RUN_3746.md and
the unsent administrator report in docs/COOK033_ISSUE.md. Exclusions are temporary
site-specific settings pending administrator resolution.

NCCL INFO logging remains enabled, and the reported timings are provisional.
Disable verbose diagnostics before collecting final performance measurements.

## Status and references

See docs/STATUS.md for the actual validation performed, and docs/REFERENCES.md
for the primary API documentation used. GPU measurements are generated only by
successful runs; the measured run is documented with links to its preserved local artifacts.

## Professor's COOK guides

See docs/COOK_GUIDE_REVIEW.md for the reviewed cluster practices, source page
references, resource-selection reasons and shell setup adjustments. User-operated SSH with optional key
convenience remains the selected workflow. Native CUDA jobs use the verified compiler
environment, with all computation inside Slurm and GPU visibility left intact.
