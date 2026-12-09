#!/usr/bin/env bash
# Build preCICE + its Python bindings for the GH200 (aarch64) nodes, into the
# project: envs/precice-aarch64. conda-forge has no aarch64 preCICE (neither
# libprecice nor pyprecice), so the library is compiled from source here --
# run this ON a GH200 node (it checks), with ~32 cores.
#
#   1. conda-forge environment: build tools + Boost / Eigen / libxml2(-devel),
#      python 3.12, numpy, scipy, pytest, mpi4py, cupy 13.6 on the CUDA 12.6
#      runtime (as the GARNET GH200 venv), pyprecice's build requirements
#   2. preCICE v3.5.0 from the GitHub release tarball: MPI, PETSc and Python
#      actions off (sockets are all two-process couplings need), every
#      dependency from the environment (checked with ldd), installed into it
#   3. pyprecice 3.x from PyPI, built against that library (pkg-config)
#   4. smoke test: import precice + cupy, compile and run two cupy kernels
#
#   sbatch --clusters=gmerlin7 --partition=gh-hourly --gres=gpu:1 --cpus-per-task=32 \
#       --time=00:59:00 --wrap="bash tools/cluster/build_precice_aarch64.sh"
#
# One-time (~25 min from scratch); re-running skips every finished step.
set -euo pipefail
[[ "$(uname -m)" == aarch64 ]] || { echo "run this on a GH200 (aarch64) node" >&2; exit 2; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs"
env="$root/precice-aarch64"
mm="$root/micromamba-aarch64"
version=3.5.0
jobs="${SLURM_CPUS_PER_TASK:-16}"
cd "$root"
echo "== $(date -Is) on $(hostname), $jobs cores"

if [[ ! -x "$mm/bin/micromamba" ]]; then
    mkdir -p "$mm"
    curl -sSL --max-time 300 https://micro.mamba.pm/api/micromamba/linux-aarch64/latest -o mm.tar.bz2
    tar -xjf mm.tar.bz2 -C "$mm" bin/micromamba
    rm mm.tar.bz2
fi
export MAMBA_ROOT_PREFIX="$mm/root"

echo "== 1. environment"
if [[ ! -x "$env/bin/python" ]]; then
    "$mm/bin/micromamba" create -y -p "$env" -c conda-forge --override-channels \
        python=3.12 numpy scipy pytest cython pip setuptools wheel pkg-config \
        pkgconfig setuptools-git-versioning \
        cmake make cxx-compiler boost-cpp eigen libxml2 libxml2-devel \
        mpi4py openmpi cupy=13.6 cuda-version=12.6
fi
# cupy as the GARNET GH200 venv (13.6 on the CUDA 12.6 runtime): conda-forge's
# default cupy 14.2 + CUDA 12.9 NVRTC fails to compile cupy's own bundled CCCL
# headers ("incomplete type __nv_fp8_e8m0") in GARNET's kernels
if [[ "$("$env/bin/python" -I -c "import cupy; print(cupy.__version__)" 2>/dev/null)" != 13.6.* ]]; then
    "$mm/bin/micromamba" install -y -p "$env" -c conda-forge --override-channels \
        cupy=13.6 cuda-version=12.6
fi
# conda-forge split libxml2: headers + the link library are in libxml2-devel
# (without them CMake silently takes the OS's /usr/lib64/libxml2.so)
if [[ ! -d "$env/include/libxml2" ]]; then
    "$mm/bin/micromamba" install -y -p "$env" -c conda-forge --override-channels libxml2-devel
fi
# pyprecice's build requirements (pyproject [build-system]; installed here as
# the build runs without isolation): the python pkgconfig module, git versioning
if ! "$env/bin/python" -I -c "import pkgconfig, setuptools_git_versioning, wheel" 2>/dev/null; then
    "$mm/bin/micromamba" install -y -p "$env" -c conda-forge --override-channels \
        pkgconfig setuptools-git-versioning wheel
fi

echo "== 2. preCICE $version"
if [[ ! -f "$env/lib/pkgconfig/libprecice.pc" ]]; then
    src="$root/build-precice-$version"
    rm -rf "$src"
    mkdir -p "$src"
    curl -sSL --max-time 300 "https://github.com/precice/precice/archive/refs/tags/v$version.tar.gz" \
        | tar -xz -C "$src" --strip-components=1
    "$mm/bin/micromamba" run -p "$env" cmake -S "$src" -B "$src/build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$env" \
        -DCMAKE_PREFIX_PATH="$env" -DCMAKE_IGNORE_PREFIX_PATH="/usr;/usr/local" \
        -DLIBXML2_INCLUDE_DIR="$env/include/libxml2" -DLIBXML2_LIBRARY="$env/lib/libxml2.so" \
        -DBoost_ROOT="$env" -DEigen3_DIR="$env/share/eigen3/cmake" \
        -DCMAKE_INSTALL_RPATH="$env/lib" -DBUILD_TESTING=OFF \
        -DPRECICE_FEATURE_MPI_COMMUNICATION=OFF -DPRECICE_FEATURE_PETSC_MAPPING=OFF \
        -DPRECICE_FEATURE_PYTHON_ACTIONS=OFF -DPRECICE_FEATURE_GINKGO_MAPPING=OFF
    "$mm/bin/micromamba" run -p "$env" cmake --build "$src/build" -j "$jobs"
    "$mm/bin/micromamba" run -p "$env" cmake --install "$src/build"
    # every dependency from the environment, none from the OS
    # (glibc's own libraries excepted); "not found" is a failure too
    ldd "$env/lib/libprecice.so"
    if ldd "$env/lib/libprecice.so" | grep -E "not found|=> /(usr/)?lib" | grep -v -E "libc\.so|libm\.so|libpthread|libdl|librt|ld-linux"; then
        echo "libprecice resolves libraries outside the environment (above)" >&2
        exit 3
    fi
    rm -rf "$src"
fi

echo "== 3. pyprecice"
# not from envs/: its precice/ (the x86_64 environment) would import as an
# empty namespace package "precice"; -I keeps the cwd off sys.path anyway
cd "$env"
if ! "$env/bin/python" -I -c "import precice; precice.Participant" 2>/dev/null; then
    PKG_CONFIG_PATH="$env/lib/pkgconfig" "$mm/bin/micromamba" run -p "$env" \
        python -m pip install --no-build-isolation --no-deps "pyprecice>=3,<4"
fi

echo "== 4. smoke test"
"$env/bin/python" -I -c "import precice, numpy, scipy; print('preCICE', precice.get_version_information().split(b';')[0].decode(), 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
"$env/bin/python" -I -c "import cupy; print('cupy', cupy.__version__, 'devices', cupy.cuda.runtime.getDeviceCount(), cupy.cuda.runtime.getDeviceProperties(0)['name'].decode())"
# kernels compiled at run time (NVRTC): a reduction and a CSR product
"$env/bin/python" -I -c "import cupy, cupyx.scipy.sparse as sp; x = cupy.arange(1.0, 101.0); A = sp.random(100, 100, density=0.1, format='csr', dtype=cupy.float64); print('nvrtc ok', float((x * x).sum()), float(cupy.abs(A @ x - A.toarray() @ x).max()))"
echo "== done $(date -Is)"
