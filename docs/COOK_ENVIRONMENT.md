# COOK environment evidence — November 29, 2026

Source: user supplied Terminal output from `module avail` and
`sinfo -o "%P %a %l %G"`. The assistant did not log into COOK.

Relevant listed modules:

- cuda/11.8.0
- cuda/12.6.3 (default)
- cmake/3.31.10
- ninja/1.13.0
- python/3.10.21
- python/3.13.15
- pytorch-r580/2.13-cu126

Reported partitions: k80, gtx (default), t4, rtx. Each reported a two-hour
maximum. GRES lists GPU resources on nodes; it does not establish that those
GPUs are currently idle or identify their exact models.

The first smoke runs used gtx and CUDA 12.6.3, with a 15-minute limit.
After device-query failures on cook033 and cook034, CollectiveForge now
defaults to t4, excludes those nodes and retains the same CUDA module.
No GCC module was listed; the module-provided/default host compiler must be
checked by the CUDA build. Do not switch to k80 or rtx without checking their
GPU model and toolkit compatibility. CUDA 12.6 native compilation is not a
Blackwell configuration.

## NCCL discovery

User-supplied output from scripts/inspect-nccl.sh found:

```text
/nfs/opt/modules/software/pytorch-r580/2.13-cu126/lib/python3.13/site-packages/nvidia/nccl/include/nccl.h
/nfs/opt/modules/software/pytorch-r580/2.13-cu126/lib/python3.13/site-packages/nvidia/nccl/lib/libnccl.so.2
```

The batch configuration uses these files directly without loading PyTorch.
The versioned library path is passed explicitly to CMake, so an unversioned
libnccl.so development symlink is not required. Its directory is added to the
job's runtime library search path. A successful allocated build/run is still
required to establish linker, driver and GPU compatibility.
