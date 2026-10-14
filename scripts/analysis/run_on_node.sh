#!/bin/bash
# Run the throughput sweep directly on a GPU node, outside Slurm (the user
# granted this), and only if nobody else is using the card.
set -u
NODE=${1:-node-ada89x1-02}
BIN=${2:-/home/jhli/MetaNovas/bench_aot/g5/adcp_g5}
STEPS=${3:-20000}
NLIST=${4:-"1 32"}
echo "=== $NODE ==="
ssh -o BatchMode=yes -o ConnectTimeout=15 "$NODE" bash -s <<REMOTE
set -u
echo "  nproc \$(nproc) (all \$(nproc --all))   affinity \$(taskset -pc \$\$ 2>/dev/null | sed 's/.*: //')"
echo "  cgroup \$(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo n/a)"
busy=\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
echo "  compute processes on the gpu: \$busy"
if [ "\$busy" -gt 0 ]; then
	echo "  someone is using the card -- not running"
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | head -3
	exit 3
fi
echo "  card is free; starting the sweep"
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:\$HOME/.conda/envs/acpp-env/bin:\$PATH
bash \$HOME/MetaNovas/ADCP-vibe/scripts/analysis/mps_throughput.sh "$BIN" $STEPS "$NLIST"
REMOTE
