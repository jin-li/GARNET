#!/usr/bin/env bash
# Install micromamba and a conda-forge preCICE environment inside the project:
#   envs/micromamba          the micromamba binary (static, x86_64)
#   envs/precice             python 3.12, pyprecice (libprecice 3.x), numpy, scipy, pytest
# x86_64 only: use it on the login node and the merlin7 CPU nodes. The GH200
# nodes (aarch64) have no conda-forge preCICE: tools/cluster/build_precice_aarch64.sh
# builds envs/precice-aarch64 from source there. Re-running is harmless (it
# skips what exists).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs"
mkdir -p "$root"
cd "$root"
if [[ ! -x micromamba/bin/micromamba ]]; then
    mkdir -p micromamba
    curl -sSL --max-time 300 https://micro.mamba.pm/api/micromamba/linux-64/latest -o micromamba.tar.bz2
    tar -xjf micromamba.tar.bz2 -C micromamba bin/micromamba
    rm micromamba.tar.bz2
fi
export MAMBA_ROOT_PREFIX="$root/micromamba/root"
if [[ ! -x precice/bin/python ]]; then
    micromamba/bin/micromamba create -y -q -p "$root/precice" -c conda-forge --override-channels \
        python=3.12 pyprecice numpy scipy pytest
fi
precice/bin/python -c "import precice, numpy, scipy; print('preCICE', precice.get_version_information().split(b';')[0].decode(), 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
