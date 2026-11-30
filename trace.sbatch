#!/usr/bin/env bash
#SBATCH --job-name=collectiveforge-trace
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
source config/trace_modules.sh
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
# Measurement run: preserve warnings, without INFO/ALL operational logging.
export NCCL_DEBUG=WARN
unset NCCL_DEBUG_SUBSYS NCCL_DEBUG_LEVELS CUDA_LAUNCH_BLOCKING
export NCCL_DEBUG_FILE="$RUN/nccl-warnings.%h.%p.log"
printf 'NCCL_DEBUG=%s\nNCCL_DEBUG_SUBSYS=unset\nNCCL_DEBUG_LEVELS=unset\n' "$NCCL_DEBUG" > "$RUN/logging-config.txt"

{
  printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
  printf 'Locked memory limit: '; ulimit -l
  printf 'NCCL_ALGO=%s\nNCCL_PROTO=%s\nCUDA_LAUNCH_BLOCKING=unset\n' "${NCCL_ALGO:-unset}" "${NCCL_PROTO:-unset}"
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
find kernels include tests scripts config CMakeLists.txt cook.sbatch overlap.sbatch trace.sbatch multinode.sbatch -type d -name __pycache__ -prune -o -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum > "$RUN/source-sha256.txt"
# native requires CMake >=3.24; set CUDA_ARCHITECTURES=61/75/etc. only after checking the assigned GPU.
cmake -S . -B build-gpu -DENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-native}" \
  -DNCCL_INCLUDE_DIR="$NCCL_HOME/include" -DNCCL_LIBRARY="$NCCL_LIBRARY" 2>&1 | tee "$RUN/configure.txt"
cmake --build build-gpu --parallel "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tee "$RUN/build.txt"
ldd ./build-gpu/collectiveforge_overlap > "$RUN/linked-libraries.txt"
srun --ntasks=1 ctest --test-dir build-gpu --output-on-failure 2>&1 | tee "$RUN/tests.txt"
sha256sum ./build-gpu/collectiveforge_overlap > "$RUN/binary-sha256.txt"
sha256sum ./build-gpu/libcollectiveforge_trace.so > "$RUN/trace-library-sha256.txt"
srun --ntasks=1 python3 scripts/timeline_suite.py --library ./build-gpu/libcollectiveforge_trace.so \
  --output "$RUN/timeline" 2>&1 | tee "$RUN/timeline-progress.txt"
date -u +%FT%TZ > "$RUN/end-utc.txt"
