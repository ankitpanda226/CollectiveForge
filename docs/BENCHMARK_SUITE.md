# Repeated two-GPU AllReduce benchmark

This protocol defines repeated measurements after the provisional,
INFO-logging-enabled single-payload run in job 3747. Job 3833 completed all
forty processes and passed all six tests. See RUN_3833.md for audited results;
the earlier report remains unchanged.

## Workloads and controls

Ten FP32 element counts per rank:

```
1, 17, 256, 1003, 4096, 16384, 262147, 1048576, 4194304, 16777216
```

Payloads range from 4 bytes to 64 MiB per GPU. Uneven counts remain included.
The COOK allocation requests two T4s, four CPUs and 8 GiB host RAM for at most
15 minutes. This is a message-size sweep at fixed rank count, not a rank-scaling
or multi-node experiment. CUDA_VISIBLE_DEVICES is left unchanged.

Each size runs in four independent processes with input seeds 4001–4004.
Rank r uses seed+r. Two processes start with NCCL; two start with host staging.
Task order is shuffled with recorded seed 20261129. Each process validates and
measures both backends: 40 processes, 80 samples and 20 summary rows.

## Logging and timing

The batch and runner set NCCL_DEBUG=WARN and remove NCCL_DEBUG_SUBSYS and
NCCL_DEBUG_LEVELS overrides. The batch directs warnings to per-process files.
Device, peer and version metadata are emitted outside the timed region.
NVIDIA documents WARN and file logging in its
[environment-variable reference](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).

Both backends use five warmup operations and twenty timed operations. Each
operation synchronizes all participating rank streams before the next starts.
A steady_clock host-wall interval covers each twenty-operation loop, divided
by twenty. Host launches, device switching, stream synchronization and, for
host staging, pageable transfers and CPU addition are included. Communicator
initialization, allocation, input generation and correctness copies are excluded.

This deliberately measures completed-operation host latency. Job 3747's NCCL
timing synchronized only at the end of its loop, and its two backends used
different warmup/iteration counts. Do not attribute cross-run timing changes
solely to reduced logging or claim a kernel improvement. Do not compare these
host-wall measurements with CUDA-event or GPU-only bandwidth as equivalent.

Both backends use the same original rank inputs. Every rank is checked against
an independent CPU FP32 sum before and after timing, using atol=1e-4 and
rtol=1e-3. Receive buffers are NaN-poisoned before warmups to expose missing
writes. The host-staged baseline remains intentionally simple: blocking pageable
D2H copies, serial CPU accumulation and blocking H2D copies. It is not an
optimized alternative collective transport.

Algorithm bandwidth is per-rank payload bytes divided by host-wall time in
seconds, expressed in decimal GB/s. NCCL bus bandwidth applies the conventional
2*(ranks-1)/ranks multiplier; host-staged bus bandwidth is 0 (not applicable).
The parser verifies both formulas. No hardware-counter profiling is requested.

## Execution and evidence

From CollectiveForge in the user's local Terminal:

```bash
bash scripts/cook.sh submit t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

The executable preserves positional GPUS/ELEMENTS and adds --seed, --iterations,
--warmups and --order. Default values remain two GPUs / 262147 elements / seed
200; both backends now use the same timing controls. CSV has nine-digit precision
and adds payload_bytes. Older evidence uses the historical header and method.

The batch first runs six CTest checks (three CPU/tooling groups, three GPU
cases) and a smoke measurement, then runs the sweep. GPU CTest can skip with
code 77 if devices are missing, but the benchmark runner treats that exit code
as a failure, so a missing-GPU allocation cannot become a successful sweep.

allreduce-sweep/manifest.json records task order, executable hash, diagnostic
settings, timing/reference definitions and completion status. raw/ stores every
command, return code and stdout/stderr; trials.csv retains all measurements.
summary.csv records median/min/quartiles/max, errors, bandwidth derived from
medians and speedup relative to the simple host-staged baseline. Timeout is
180 seconds per process. Failures preserve partial evidence and stop the suite;
no samples are silently dropped or retried. Existing result directories are
never overwritten. Python caches are excluded from uploads and source hashes.

After fetch, verify GPU/NCCL identity and warnings, source hashes, completed
manifest, all forty raw process outcomes, sample uniqueness and balanced order.
Recompute all twenty summaries before drawing conclusions. Four trials per
size and one allocation are an initial distribution, not confidence intervals
or proof of performance across topologies.

## Current validation

All three local CPU CTest groups passed, including option limits, reference
models, parser/bandwidth arithmetic, scheduling, failure/timeout preservation,
and mocked immutable-snapshot submission/fetch. Bash syntax passed. The new
CUDA/NCCL executable and measurements were subsequently verified by job 3833.
