#!/bin/bash
# The environment that matters is the GPU node's, not the login node's: my job
# ran on node-ada89x1-02 and still used the OpenMP host device, so the CUDA
# backend could not find libcuda.so.1 there either.  This runs ON the GPU node.
set -u
echo "=== node ==="; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
echo
echo "=== is libcuda.so.1 present here? ==="
ldconfig -p 2>/dev/null | grep -i libcuda | head -3 || echo "  not in ldconfig"
for d in /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/cuda/lib64 "/usr/lib/nvidia"; do
	ls -l "$d"/libcuda.so* 2>/dev/null
done | head -5
echo
echo "=== nvidia driver files anywhere obvious ==="
ls /usr/lib/x86_64-linux-gnu/ 2>/dev/null | grep -iE 'libcuda|libnvidia' | head -5
find / -maxdepth 4 -name 'libcuda.so.1' 2>/dev/null | head -3
echo
echo "=== acpp-info WITHOUT my LD_LIBRARY_PATH ==="
env -u LD_LIBRARY_PATH $HOME/.conda/envs/acpp-env/bin/acpp-info 2>&1 | grep -E "Loaded backend|Found device|Could not load" | head -8
echo
echo "=== acpp-info WITH the env my scripts export ==="
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
acpp-info 2>&1 | grep -E "Loaded backend|Found device|Could not load" | head -8
