# CollectiveForge

CUDA/NCCL multi-GPU AllReduce correctness and benchmarking laboratory, with an
independent CPU ring-collective model.

**Status:** two-GPU NCCL execution and correctness validated on Tesla T4.
The repeated measurement sweep is prepared locally; its GPU run is pending.
Custom GPU collectives and multi-node execution remain future work.

## Implemented

- CPU ring ReduceScatter + AllGather simulator, including uneven/empty chunks.
- Single-process, multi-GPU NCCL FP32 sum AllReduce.
- Independent CPU sum validation on every rank.
- A simple host-staged D2H → CPU sum → H2D comparison path.
- Device topology and peer-access diagnostics, recorded versions and Slurm logs.

The custom ring is a **CPU model**. GPU communication uses the NCCL library;
this project does not implement a custom CUDA ring transport.

## Verified two-GPU milestone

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

## Next work

The next batch runs a ten-message-size sweep (4 bytes–64 MiB per GPU), with
four independent process trials and balanced backend order. It uses NCCL WARN
logging and equal warmups/iterations for both backends, synchronizing every
operation. This changes the historical timing method; it is not a logging-only
speedup experiment. All three local test groups pass; the expanded CUDA run
and new measurements are pending. See [protocol](docs/BENCHMARK_SUITE.md).

Repeated message-size/rank sweeps with diagnostics reduced, followed by
compute/communication overlap experiments. Custom GPU ring transport, NVSHMEM,
topology-aware scheduling, multi-node execution and fault recovery are not
implemented.

Related projects: [TensorForge](https://github.com/ankitpanda226/TensorForge) ·
[WarpKV](https://github.com/ankitpanda226/WarpKV).
