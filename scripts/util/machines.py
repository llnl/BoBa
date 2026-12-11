# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
import socket
import os
import platform
import glob
import subprocess
import sys

# AMD gfx targets supported on Darwin (ROCm 7.2.4 ships no gfx906 kernels, so the MI50 nodes are not)
DARWIN_AMD_TARGETS = {90008: 'gfx908',   # MI100, shared-gpu-amd-mi100
                      90010: 'gfx90a'}   # MI250, shared-gpu-amd-mi250
DARWIN_AMD_UNSUPPORTED = {90006: 'gfx906 (MI50, partition amd-rome-gpu)'}
DARWIN_MIN_CUDA_CC = 7.0  # the Darwin CUDA builds target sm_70 (P100 and GTX 1080 Ti are below)
# BoBa's HIP CI runs on MI300A (gfx942); on Darwin's MI100/MI250 these regression tests fail (keep in sync with
# the warning in Makefile_boba)
DARWIN_HIP_WARNING = ("Warning: Darwin's MI100 (gfx908) and MI250 (gfx90a) are not covered by BoBa's CI (MI300A). "
                      "Known failures on them: test_reductions (device reductions), test_sum_and_round "
                      "(QuantizedTensorTrain rank bound), test_amen_block sparse direct solve (hipSOLVER getrf).")

def is_darwin(machine):
    """True on LANL Darwin: cn* compute nodes, darwin-fe* front ends and the grace* nodes."""
    return machine.startswith(('cn', 'darwin-fe', 'grace')) and os.path.exists('/projects/darwin-nv')

def darwin_amd_gfx_targets():
    """gfx_target_version of every AMD GPU on this node, from the KFD topology (empty without the driver).

    The KFD topology also lists the CPUs, with gfx_target_version 0; those are skipped.
    """
    targets = set()
    for path in glob.glob('/sys/class/kfd/kfd/topology/nodes/*/properties'):
        with open(path) as properties:
            for line in properties:
                key, _, value = line.partition(' ')
                if key == 'gfx_target_version' and int(value) > 0:
                    targets.add(int(value))
    return targets

def darwin_nvidia_compute_capabilities():
    """Compute capability of every NVIDIA GPU on this node, from nvidia-smi (empty if it fails)."""
    try:
        # stdout/universal_newlines rather than capture_output/text: the system python3 of RHEL 8 is 3.6
        out = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True,
                             timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return {float(line) for line in out.split() if line}

def darwin_arch():
    """Backend of a LANL Darwin node, as the TPL/binary name suffix used by the builder, ci.py and the Makefile.

    The backend is 'cuda' on an NVIDIA node, 'hip' on an AMD node (the AMD driver exposes /dev/kfd), else
    'cpu'. Darwin's cn* hostnames cover CPU, NVIDIA and AMD partitions alike, so the hostname alone does not
    identify the backend. On aarch64 nodes the OS release and CPU architecture are appended, e.g.
    'cuda_el9_aarch64' (Grace Hopper, RHEL 9) or 'cpu_el8_aarch64' (arm, RHEL 8): those builds need their own
    toolchains and TPLs, and the home directory is shared with the x86_64 nodes.

    BOBA_DARWIN_ARCH=cpu|cuda|hip overrides the backend detection (e.g. to build a GPU variant on a CPU
    node, or a CPU build on an unsupported GPU node). Exits with an error on GPUs the Darwin builds do not
    support (the MI50 nodes, NVIDIA compute capability below 7.0) and for HIP on aarch64.
    """
    backend = os.environ.get("BOBA_DARWIN_ARCH") or None  # empty means unset
    if backend is not None:
        if backend not in ('cpu', 'cuda', 'hip'):
            raise SystemExit(f"BOBA_DARWIN_ARCH must be 'cpu', 'cuda' or 'hip', not '{backend}'")
    elif os.path.exists('/dev/nvidiactl') or os.path.exists('/proc/driver/nvidia/version'):
        backend = 'cuda'
        old = sorted(cc for cc in darwin_nvidia_compute_capabilities() if cc < DARWIN_MIN_CUDA_CC)
        if old:
            raise SystemExit(f"Darwin: NVIDIA GPUs with compute capability {old} are not supported (the CUDA build "
                             f"needs >= {DARWIN_MIN_CUDA_CC}). Use another node, or BOBA_DARWIN_ARCH=cpu.")
    elif os.path.exists('/dev/kfd'):
        backend = 'hip'
        targets = darwin_amd_gfx_targets()
        bad = [DARWIN_AMD_UNSUPPORTED.get(t, f'gfx_target_version {t}') for t in sorted(targets)
               if t not in DARWIN_AMD_TARGETS]
        if bad:
            raise SystemExit(f"Darwin: AMD GPU {', '.join(bad)} is not supported (supported: "
                             f"{', '.join(DARWIN_AMD_TARGETS.values())}). Use another node, or BOBA_DARWIN_ARCH=cpu.")
    else:
        backend = 'cpu'

    if backend == 'hip':
        if platform.machine() == 'aarch64':
            raise SystemExit("Darwin: HIP is not supported on aarch64 nodes.")
        print(DARWIN_HIP_WARNING, file=sys.stderr)
    if platform.machine() == 'aarch64':
        release = 'el9' if 'el9' in platform.release() else 'el8'
        return f'{backend}_{release}_aarch64'
    return backend

def get_machine():
    machine = str(socket.gethostname())
    system  = str(platform.system())

    #
    # MSU h200s
    #
    if 'dev-amd24-h200' in machine:
        return ('msu_h200', 'MSU', 'cuda_h100')

    #
    # LANL Venadito
    #
    if machine.startswith('vt-rfe'):
        return ('venadito', 'LANL', 'cuda_h100')

    #
    # LLNL machines
    # 
    if 'matrix' in machine:
        return ('matrix', 'TOSS4', 'cuda_h100')

    if 'dane' in machine:
        return ('dane', 'TOSS4', 'cpu')
    if 'rzhound' in machine:
        return ('rzhound', 'TOSS4', 'cpu')
    if 'rzwhippet' in machine:
        return ('rzwhippet', 'TOSS4', 'cpu')
    if 'toss_4_x86_64_ib' == os.environ.get("SYS_TYPE"):
        return ('dane', 'TOSS4', 'hip')

    if 'tuolumne' in machine:
        return ('tuolumne', 'TOSS4_CRAY', 'hip')
    if 'rzadams' in machine:
        return ('rzadams', 'TOSS4_CRAY', 'hip')
    if 'toss_4_x86_64_ib_cray' == os.environ.get("SYS_TYPE"):
        return ('tuolumne', 'TOSS4_CRAY', 'hip')
    #
    # LANL Darwin: CUDA on NVIDIA nodes, HIP on AMD nodes, CPU elsewhere; x86_64 and aarch64 (see darwin_arch)
    #
    if is_darwin(machine):
        return ('darwin', 'LANL', darwin_arch())

    #
    # MSU machines
    #
    if 'dev-amd20-v100' in machine:
        return ('msu_v100', 'MSU', 'cuda_h100')
    if 'dev-amd20' in machine:
        return ('msu_amd_cpu', 'MSU', 'cpu')

    #
    # Apple
    #
    if 'MacBook' in machine:
        return ('macbook', 'MACOS', 'cpu')
    if 'Darwin' in system:
        return ('macbook', 'MACOS', 'cpu')
    if 'MBP' in machine:
        return ('macbook', 'MACOS', 'cpu')
    
    #
    # Linux
    #
    if 'Linux' in system:
        return ('linux','LINUX','cpu')

    print('unsupported machine! ' + machine)
    quit()
