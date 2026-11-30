# Independent compute / NCCL scheduling experiment

Status: validated by COOK job 3918 on two T4 GPUs with NCCL 2.29.3. All 11 checks,
48 processes and 192 samples passed audit. Concurrent-eligible scheduling had
1.02–1.53× lower median completed-operation time versus serial across six workloads.
See RUN_3918.md for ranges, exact ratios and limits. Job 3833 remains the distinct
validated blocking AllReduce / host-staged baseline.

## Work and schedules

collectiveforge_overlap is a separate executable. It allocates one send/receive
pair for FP32 NCCL sum AllReduce and separate input/output buffers for synthetic
FP32 compute on every GPU. The compute kernel gives each element one thread and
applies x = fma(x, 0.999f, 0.0001f) for a fixed number of rounds. Inputs repeat
with period 256, varying by seed and rank. The CPU oracle evaluates the 256-value
pattern using float std::fma and expands it to the full output. All output elements
are compared; the periodic input is a deliberate reduction in reference cost.
This is independent arithmetic work, not GEMM, gradients or a training model.

Four paths use the same allocations and inputs:

- comm_only: one AllReduce per iteration; compute validation is not applicable.
- compute_only: one compute launch per GPU; collective validation is not applicable.
- serial: AllReduce, then compute on each GPU after an event dependency.
- concurrent: AllReduce and independent compute on separate streams without that
  dependency. This permits overlap; actual execution can serialize or contend.

Each rank has two equal-priority streams created with cudaStreamNonBlocking.
NCCL is grouped across devices, using only the communication streams. Events are
recorded after ncclGroupEnd has submitted communication. Serial inserts a
cudaStreamWaitEvent on the local compute stream; concurrent records the same
event but does not wait on it. Neither path has an intermediate host-side wait.
Serial enforces per-device ordering, not a global all-device phase barrier.

NCCL executes asynchronously on the supplied streams. Nonblocking CUDA streams
avoid legacy-default-stream dependencies, while the serial event explicitly
captures the prior communication work. These choices follow the official
[NCCL stream semantics](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2293/user-guide/docs/usage/streams.html),
[CUDA 12.6.3 stream API](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-runtime-api/group__CUDART__STREAM.html)
and [event API](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-runtime-api/group__CUDART__EVENT.html).
The NCCL archive URL is 2293, but its page title identifies 2.29.1; compatibility
with COOK's installed 2.29.3 was subsequently established by job 3918.

## Correctness and timing

Initialization finishes before any nonblocking stream consumes input. Before
warmups, both output buffers are poisoned with NaNs on their respective streams,
then synchronized. Active outputs are checked against independent CPU references
after warmups and after the timed loop on every GPU. Compute tolerances are
atol=2e-6 / rtol=2e-5; collective tolerances remain atol=1e-4 / rtol=1e-3.
Inactive output-error CSV fields are blank, rather than reporting false success.

Each measured iteration waits for both streams on all ranks, including the idle
stream in isolated controls. The host-wall interval averages 20 completed
iterations after five warmups. It includes launches, device switching, event
recording, the serial dependency wait and final completion waits. It excludes
allocation, NCCL initialization, input transfer and validation copies. This is
completed-operation makespan, not async enqueue time or isolated kernel latency.
No clock pinning, stream-priority tuning or NCCL algorithm override is requested.

Interpret serial/concurrent timing directly. Isolated compute and communication
times provide context, but summing them is not an exact prediction for either
combined path because resource sharing, launch order and overhead differ. A
serial/concurrent ratio below one is a regression and must be retained. Timing
improvement alone does not prove simultaneous kernel residency; no timeline
profiler, performance counters or precise resource-bottleneck attribution is
part of this run. No distributed-training or model speedup should be inferred.

## Dedicated COOK job

From the local CollectiveForge directory:

```bash
bash scripts/cook.sh overlap t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

The source snapshot selects overlap.sbatch, which requests two GPUs, four CPUs,
8 GiB host RAM and 15 minutes. The existing CUDA 12.6.3/NCCL module paths are used.
GPU visibility is left to Slurm. NCCL_DEBUG=WARN and per-process logs are retained;
CUDA_LAUNCH_BLOCKING is unset. Sources, executable hash, module versions, linked
libraries, device topology, peer-access capability and environment are recorded.
Peer capability alone does not establish NCCL's actual transport selection.

The full CTest suite now has 11 checks: five CPU/tooling groups, three existing
AllReduce GPU cases and three new mandatory overlap GPU cases. The new cases
cover single elements, ragged compute grids, large round counts and rotated path
order. They fail rather than skip when too few GPUs are visible. No sanitizer
or counter profiling is included.

The sweep fixes two GPUs and 131072 compute elements. It combines three FP32
collective counts (16384, 262147, 4194304: 64 KiB, 1 MiB + 12 B, 16 MiB per GPU)
with two compute round counts (512, 4096), for six workloads. Each uses eight
independent processes, seeds 7201–7208, with all four cyclic path orders twice.
Expected totals: 48 processes, 192 path samples, 24 summary rows.

scripts/overlap_suite.py saves every command, task, return code, stdout CSV and
stderr log under results/cook-JOB/overlap-sweep/raw. A manifest tracks the fixed
schedule, executable hash and completion. Parsing checks metadata, all four
paths in the declared order, workload identities, finite positive times and
active/inactive error fields. Any nonzero exit (including 77), invalid output
or 240-second timeout stops the sweep and retains partial evidence. No retries,
filtering or dropping outliers is implemented.

trials.csv retains every path sample. summary.csv reports median, inclusive
quartiles, min/max and serial/concurrent ratio of medians for concurrent rows.
Audit paired ratios as well as medians and retain slowdowns. Eight trials from
one allocation do not establish confidence intervals or cross-topology behavior.

## Local checks

CMake CPU configure/build and all five groups pass. New checks cover option
limits, the periodic oracle against a full per-element CPU recurrence, path-order
balance, aggregation, rejected metadata/timings and retained failure/timeout
artifacts. Real rsync/tar with local SSH/Slurm fixtures verifies overlap submission,
immutable snapshots, fetch, path quoting and the allocation guard. These fixtures
are not GPU or COOK execution evidence.

Build the GPU experiment with the existing ENABLE_CUDA=ON configuration. For a
small explicit allocated-node check:

```bash
./build-gpu/collectiveforge_overlap 2 1003 257 31 --iterations 2 --warmups 1
```

The positional arguments are ranks, collective elements, compute elements and
FMA rounds. Optional flags select seed, iterations, warmups and starting order.
The original collectiveforge executable and its repeated baseline are unchanged.
