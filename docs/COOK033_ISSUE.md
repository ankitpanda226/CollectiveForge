# COOK administrator report — NCCL initialization on cook033

Observed November 29, 2026 in Slurm jobs 3744 and 3745, gtx partition,
one node / two GPUs. This note is prepared locally and has not been sent.

The CUDA executable builds/links successfully. Two visible GTX 1080 Ti devices
initialize, allocate memory and report bidirectional CUDA peer access.
NCCL 2.29.3+cuda12.9 fails during ncclCommInitAll with ncclSystemError.

Diagnostic job 3745 logged:

```text
cook033:994091:994098 [0] misc/nvmlwrap.cc:144 NCCL WARN nvmlDeviceGetHandleByIndex(3) failed: Unknown Error
```

The job's nvidia-smi diagnostic also reported:

```text
Unable to determine the device handle for GPU3: 0000:84:00.0: Unknown Error
```

Would you check NVML/device health and Slurm device visibility on cook033?
We have not changed device visibility, driver settings or cluster configuration.
The immediate lookup failure is established; its underlying cause is unknown.

Full diagnostic evidence is retained in the remote source snapshot:
~/gpu-projects/CollectiveForge/runs/20261129T081721Z-2086534/results/cook-3745/

Relevant files: nccl-debug.cook033.994091.log, tests.txt, gpus.txt,
system-diagnostics.txt and linked-libraries.txt.

## Additional observation: cook034, job 3746

After excluding cook033, the next job was placed on cook034. Its GPU test failed
immediately at cudaGetDeviceCount with "initialization error", before NCCL ran.
The node diagnostic reported:

```text
Unable to determine the device handle for GPU1: 0000:03:00.0: Unknown Error
```

nvcc also reported no valid GPU for -arch=native. Slurm-provided
CUDA_VISIBLE_DEVICES was 0,1 and was not modified. The job's build/link and CPU
tests passed; no CUDA kernels or NCCL collectives were executed by the test.
Please also investigate device/driver/Slurm visibility on cook034.

Evidence: ~/gpu-projects/CollectiveForge/runs/20261129T082204Z-2086910/results/cook-3746/
