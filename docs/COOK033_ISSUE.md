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
