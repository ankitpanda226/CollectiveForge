# CollectiveForge

CUDA/NCCL multi-GPU AllReduce correctness and benchmarking laboratory, with an
independent CPU ring-collective model.

**Status:** two-GPU NCCL execution and correctness validated on Tesla T4.
A repeated ten-payload baseline is validated, with forty process trials.
Custom GPU collectives and multi-node execution remain future work.

## Implemented

- CPU ring ReduceScatter + AllGather simulator, including uneven/empty chunks.
- Single-process, multi-GPU NCCL FP32 sum AllReduce.
- Independent CPU sum validation on every rank.
- A simple host-staged D2H → CPU sum → H2D comparison path.
- Device topology and peer-access diagnostics, recorded versions and Slurm logs.

The custom ring is a **CPU model**. GPU communication uses the NCCL library;
this project does not implement a custom CUDA ring transport.

## Historical first two-GPU milestone

Job 3747 ran on **two Tesla T4 GPUs** with NCCL 2.29.3 and passed all three
checks. At **262147 FP32 elements per GPU** (about 1 MiB), both backends matched
the CPU reference exactly:

| Backend | Mean host-wall time | Algorithm bandwidth |
|---|---:|---:|
| NCCL AllReduce | 0.191 ms | 5.49 GB/s |
| Simple host-staged sum | 1.105 ms | 0.95 GB/s |

These are **provisional**, single-workload diagnostic-enabled measurements.
NCCL INFO logging was enabled, timing includes host launches/final stream
synchronization, and the simple host baseline uses pageable copies. The numbers
are not a general scaling or production-throughput claim. Clean timing with
independent repeats and a message-size sweep is pending.

[Detailed report](docs/RUN_3747.md) · [Benchmark CSV](evidence/run-3747/benchmark.csv) ·
[Evidence provenance](evidence/README.md)

## Build and run

CPU-only checks (CMake ≥3.24, C++17, Python 3; rsync for workflow checks):

```bash
bash scripts/test-local.sh
```

On a host with at least two visible NVIDIA GPUs, CUDA and NCCL headers/library:

```bash
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native -DNCCL_INCLUDE_DIR=/path/to/nccl/include \
  -DNCCL_LIBRARY=/path/to/libnccl.so.2
cmake --build build-gpu --parallel 4
ctest --test-dir build-gpu --output-on-failure
./build-gpu/collectiveforge 2 262147
```

CPU tests cover 1–7 ranks and nondivisible element counts. The GPU CTest uses
skip code 77 if insufficient devices are visible; the batch benchmark requires
two GPUs and must execute successfully. Algorithm bandwidth is per-rank payload
divided by measured wall time; NCCL bus bandwidth additionally multiplies by
`2*(ranks-1)/ranks`.

## COOK workflow

Edit `config/ssh_config` and `config/modules.sh` for your account/environment.
The checked-in setup records the NCCL installation used for the verified run;
credentials are excluded. Compilation and computation run in Slurm, using two
allocated GPUs without overriding CUDA_VISIBLE_DEVICES.

```bash
bash scripts/cook.sh submit t4
bash scripts/cook.sh status
bash scripts/cook.sh fetch
```

The development configuration excludes two nodes after observed NVML/CUDA query
failures. Those exclusions are site-specific, not a transport optimization.
[Environment](docs/COOK_ENVIRONMENT.md) · [Validation history](docs/STATUS.md) ·
[References](docs/REFERENCES.md).

## Repeated two-GPU baseline

Job 3833 passed **6/6 checks** and completed an audited sweep of ten payload
sizes (4 B–64 MiB per GPU), four processes per size and **80 samples**. Every
sample matched the independent CPU sum exactly on every rank. NCCL WARN files
contained only version banners; INFO/TRACE logging was absent.

On two Tesla T4 GPUs, NCCL had lower medians on **6/10 payload sizes**. At
**64 MiB/GPU**, it measured **9.423 ms / 7.12 GB/s algorithm bandwidth**, versus
86.353 ms for the simple pageable host-staged baseline (**9.16×** ratio).
Host staging had lower medians at the four smallest sizes; this is not a
universal NCCL speedup claim or a custom GPU transport result.

Both backends use five warmups, twenty timed iterations and synchronization
after every operation. These are host-wall measurements, including launches,
device switching and synchronization. This differs from job 3747's timing
method; the two runs cannot isolate a logging-only effect. Four trials and one
allocation do not establish confidence intervals, rank scaling or other
GPU/topology performance. All samples, including an outlier, were retained.

[Repeated-run report](docs/RUN_3833.md) ·
[Summary CSV](evidence/run-3833/allreduce-sweep/summary.csv) ·
[Raw trial records](evidence/run-3833/allreduce-sweep/raw) ·
[Benchmark protocol](docs/BENCHMARK_SUITE.md)

## Next work

Broader topology/rank evaluation and compute/communication overlap experiments.
Custom GPU ring transport, NVSHMEM, topology-aware scheduling, multi-node
execution and fault recovery are not implemented.

Related projects: [TensorForge](https://github.com/ankitpanda226/TensorForge) ·
[WarpKV](https://github.com/ankitpanda226/WarpKV).
