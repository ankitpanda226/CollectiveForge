# Sourced inside a COOK Slurm allocation after /etc/profile.
# Module names and NCCL paths supplied by the user's November 29 inspection.
module purge
module load cuda/12.6.3 cmake/3.31.10 ninja/1.13.0 python/3.10.21
# Use the NCCL files directly; loading the PyTorch Python module is unnecessary.
export NCCL_HOME=/nfs/opt/modules/software/pytorch-r580/2.13-cu126/lib/python3.13/site-packages/nvidia/nccl
export NCCL_LIBRARY="$NCCL_HOME/lib/libnccl.so.2"
test -r "$NCCL_HOME/include/nccl.h" || { echo 'Configured NCCL header is missing' >&2; return 1; }
test -r "$NCCL_LIBRARY" || { echo 'Configured NCCL library is missing' >&2; return 1; }
export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
