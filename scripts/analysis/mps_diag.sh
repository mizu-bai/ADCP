#!/bin/bash
# Is MPS actually running on this node?  Without the daemon, CUDA processes
# timeshare the device -- full context switches, no overlap -- and the
# aggregate throughput stays flat no matter how many processes you start.
set -u
echo "=== the MPS daemon ==="
pgrep -a nvidia-cuda-mps 2>/dev/null || echo "  no nvidia-cuda-mps process on this node"
echo
echo "=== the MPS pipe directory ==="
ls -la /tmp/nvidia-mps 2>/dev/null | head -4 || echo "  /tmp/nvidia-mps does not exist"
echo "  CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-<unset>}"
echo "  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE:-<unset>}"
echo
echo "=== what the driver says about concurrency ==="
nvidia-smi --query-gpu=name,compute_mode --format=csv 2>/dev/null
nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null | head -6
