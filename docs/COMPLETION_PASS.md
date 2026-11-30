# Completion pass: actual timeline and two-node execution

Validated by jobs 3938 and 3939. Each passed all 13 regression checks. Actual
CUDA traces showed concurrent compute/NCCL activity on both GPUs and zero overlap
in the serial control. All 24 two-node steps / 72 rank records passed with exact
CPU agreement and verified host/GPU placement. See RUN_3938.md and RUN_3939.md
for evidence and limitations. Job 3918 remains the separate uninstrumented study.

The user's read-only inspection reported idle T4 nodes cook053 and cook054, each
with three GPUs. Nsight Systems was absent from PATH and the listed modules.
No cluster configuration, transport settings or shared software is changed.

## Actual CUDA activity traces

```bash
bash scripts/cook.sh trace t4
```

The two-GPU, one-node trace job loads the installed Torch/CUPTI environment.
A C-callable shared library runs the same native overlap implementation, selecting
serial or concurrent explicitly. Python invokes it inside torch.profiler with
CPU and CUDA activities and exports original Chrome trace JSON. One warmup and
one measured operation are captured for each schedule in independent processes.
Native correctness checks still run; instrumented timings are not benchmark data.

The profiler's [documented CUDA activity support](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
is used to attempt capture of this external CUDA library. Actual coverage was
established from the exported events in job 3938, not profiler startup alone. Parsing
requires independent_compute activity twice and NCCL kernel activity at least
twice on each of two trace devices. Recorded device IDs are retained rather than
assuming physical ordinals match Slurm's remapped visible indices. Missing CUDA
activity or failed profiler/CUPTI support fails the job and preserves diagnostics.

For each device, analysis computes the union of intersections between compute and
NCCL kernel activity intervals, avoiding double counting. The serial control must
have no intersection above a one-nanosecond tolerance. Concurrent may report
positive overlap or none; zero overlap is a valid observed outcome, not discarded
data. Only actual positive CUDA activity overlap supports that claim. These
instrumented traces do not measure uninstrumented speedup or hardware counters.

The job records library hashes, tool/runtime versions and raw traces. The local
CPU trace fixtures are synthetic tests of the parser, not real timeline evidence.
The ordinary regression suite now has 13 checks and is run before trace capture.

## Two nodes, two and four GPU-bound ranks

```bash
bash scripts/cook.sh multinode t4
```

The dedicated job requests two T4 nodes with two GPUs per node, two tasks per node,
two CPUs per task and 8 GiB per node for at most 15 minutes. Slurm controls GPU
visibility/binding. Each native rank requires exactly one visible GPU and records
its hostname and device UUID. The controller verifies two hosts, balanced rank
counts and globally distinct GPU UUIDs, rather than inferring placement from rank
numbers. Current step task count is preferred over inherited allocation count.

NCCL [ncclGetUniqueId and ncclCommInitRank](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html)
create the multi-process communicator. Rank zero atomically publishes its ID in a
fresh owner-readable/writable rendezvous file in shared COOK home storage; all
other ranks wait with a 90-second limit. Every trial gets a unique directory.
This avoids an MPI library dependency. Bootstrap IDs are runtime state, not part
of published evidence. NCCL selects its transport automatically; no InfiniBand,
NVLink or particular network path is assumed.

The [srun step](https://slurm.schedmd.com/srun.html) sets rank/world variables and
uses one GPU per task with explicit binding. It has a three-minute limit and
kill-on-bad-exit enabled; the controller has a 240-second timeout and retains
partial rank/step output. A failed rank, duplicate GPU assignment, stale bootstrap
or unsupported resource-binding configuration fails validation.

The sweep runs world sizes two and four across two nodes, for 64 KiB, 1 MiB+12 B
and 16 MiB per rank, with four independent trials each. Expected totals: 24 srun
steps, 72 rank processes, 24 aggregate samples and six summaries. Every rank
checks all output elements before and after timing against a CPU sum. Inputs are
deterministic binary fractions from a mixed integer hash of element/rank/seed.
A one-element collective barrier follows warmup validation before timing.

Each rank averages twenty completed AllReduces after five warmups, using its local
monotonic host clock. A trial reports the maximum of rank mean intervals, not the
mean of per-iteration rank maxima or a globally clock-synchronized duration.
Per-rank payload / that interval gives algorithm bandwidth; bus bandwidth uses
the conventional 2*(world-1)/world multiplier, not measured NIC traffic.
All per-rank means/errors, commands, stdout/stderr, source/binary hashes and
placement are retained. Medians and ranges summarize four trials; no universal
rank scaling or training-speedup claim is assumed.

The existing single-process two-GPU baseline remains available. CPU tests validate
references, option contracts, rank-assignment gates and trace interval analysis;
they execute neither NCCL nor real profiler capture. New performance and topology
claims require auditing the actual COOK results.
