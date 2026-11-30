# Trace capture only: use the already installed Torch/CUPTI environment.
module purge
module load cuda/12.6.3 cmake/3.31.10 ninja/1.13.0 pytorch-r580/2.13-cu126
export NCCL_HOME="$VIRTUAL_ENV/lib/python3.13/site-packages/nvidia/nccl"
export NCCL_LIBRARY="$NCCL_HOME/lib/libnccl.so.2"
test -r "$NCCL_HOME/include/nccl.h" && test -r "$NCCL_LIBRARY"
export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
