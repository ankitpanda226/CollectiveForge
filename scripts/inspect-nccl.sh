#!/usr/bin/env bash
# Metadata/filesystem inspection only. Safe to run on the COOK login node.
# Send through SSH stdin; do not launch CUDA, import torch or run benchmarks.
set -eo pipefail
. /etc/profile
module show pytorch-r580/2.13-cu126 2>&1
module load pytorch-r580/2.13-cu126
module list 2>&1
PYTHON=$(command -v python3 || command -v python)
"$PYTHON" - <<'PY'
import os
from pathlib import Path
import sys
print('Python executable:', sys.executable)
# Examine package files without importing PyTorch or initializing any GPU.
roots = set()
for item in sys.path:
    if item:
        base = Path(item)
        roots.add(base / 'nvidia' / 'nccl')
        roots.add(base / 'torch')
for variable in ('NCCL_HOME', 'CUDA_HOME', 'CUDA_PATH', 'CONDA_PREFIX', 'VIRTUAL_ENV'):
    value = os.environ.get(variable)
    if value:
        print(variable + '=' + value)
        roots.add(Path(value))
roots.update((Path('/usr'), Path('/usr/local'), Path('/usr/local/cuda')))
for variable, filename in (('CPATH','nccl.h'), ('CPLUS_INCLUDE_PATH','nccl.h'),
                           ('LD_LIBRARY_PATH','libnccl.so*'), ('LIBRARY_PATH','libnccl.so*')):
    for item in os.environ.get(variable,'').split(':'):
        if item:
            for path in Path(item).glob(filename):
                print('ENV_CANDIDATE', str(path))
found = False
for root in sorted(roots, key=str):
    headers = [root / 'include/nccl.h', root / 'include/x86_64-linux-gnu/nccl.h']
    libraries = []
    for subdir in ('lib', 'lib64', 'lib/x86_64-linux-gnu'):
        libraries.extend((root / subdir).glob('libnccl.so*'))
    for path in headers + sorted(libraries):
        if path.is_file():
            found = True
            print('NCCL_FILE', str(path))
if not found:
    print('No standalone NCCL header/library found in the inspected paths.')
print('Inspection complete; no GPU computation performed.')
PY
