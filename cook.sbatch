#!/usr/bin/env bash
#SBATCH --job-name=collectiveforge-smoke
#SBATCH --nodes=1
#SBATCH --exclude=cook033,cook034
#SBATCH --partition=t4
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -eo pipefail
# Keep profile/Lmod initialization compatible with the professor guide.
set +u
: "${SLURM_JOB_ID:?Submit via sbatch; no workloads on the login node}"
. /etc/profile
cd "${SLURM_SUBMIT_DIR:?}"
RUN="$PWD/results/cook-$SLURM_JOB_ID"
mkdir -p "$RUN"
exec > >(tee "$RUN/run.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit-code.txt"' EXIT
source config/modules.sh
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
# Diagnostic run: capture the underlying NCCL system failure in per-process files.
# Debug output goes to files so benchmark.csv remains parseable.
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_DEBUG_FILE="$RUN/nccl-debug.%h.%p.log"
{
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
  printf 'Locked memory limit: '; ulimit -l
  df -h /dev/shm
  ls -ld /dev/shm
} > "$RUN/system-diagnostics.txt" 2>&1
command -v nvcc >/dev/null || { echo 'nvcc missing: configure config/modules.sh with verified COOK module names'; exit 1; }
date -u +%FT%TZ > "$RUN/start-utc.txt"
module list > "$RUN/modules.txt" 2>&1 || true
printf 'NCCL_HOME=%s\nNCCL_LIBRARY=%s\n' "$NCCL_HOME" "$NCCL_LIBRARY" > "$RUN/nccl-paths.txt"
grep -E '^#define NCCL_(MAJOR|MINOR|PATCH|SUFFIX)' "$NCCL_HOME/include/nccl.h" > "$RUN/nccl-version.txt" || true
nvcc --version > "$RUN/nvcc.txt"
cmake --version > "$RUN/cmake.txt"
srun --ntasks=1 nvidia-smi > "$RUN/gpus.txt"
srun --ntasks=1 nvidia-smi topo -m > "$RUN/topology.txt"
find kernels include tests scripts config CMakeLists.txt cook.sbatch -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN/source-sha256.txt"
# native requires CMake >=3.24; set CUDA_ARCHITECTURES=61/75/etc. only after checking the assigned GPU.
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" \
  -DNCCL_INCLUDE_DIR="$NCCL_HOME/include" -DNCCL_LIBRARY="$NCCL_LIBRARY" 2>&1 | tee "$RUN/configure.txt"
cmake --build build-gpu --parallel "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tee "$RUN/build.txt"
ldd ./build-gpu/collectiveforge > "$RUN/linked-libraries.txt"
srun --ntasks=1 ctest --test-dir build-gpu --output-on-failure 2>&1 | tee "$RUN/tests.txt"
srun --ntasks=1 ./build-gpu/collectiveforge 2 262147 > "$RUN/benchmark.csv"
date -u +%FT%TZ > "$RUN/end-utc.txt"
