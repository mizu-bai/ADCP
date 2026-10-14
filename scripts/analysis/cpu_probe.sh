#!/bin/bash
# Why did a job allocated 32 CPUs see 24?  Print every view of the CPU set.
set -u
echo "  nproc                : $(nproc)"
echo "  nproc --all          : $(nproc --all)"
echo "  cgroup cpuset.effective: $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo n/a)"
echo "  cgroup cpuset.cpus      : $(cat /sys/fs/cgroup/cpuset.cpus 2>/dev/null || echo n/a)"
echo "  taskset              : $(taskset -pc $$ 2>/dev/null)"
echo "  SLURM_CPUS_ON_NODE   : ${SLURM_CPUS_ON_NODE:-unset}"
echo "  SLURM_CPUS_PER_TASK  : ${SLURM_CPUS_PER_TASK:-unset}"
echo "  SLURM_NTASKS         : ${SLURM_NTASKS:-unset}"
echo "  slurm's own CPU_IDs  : $(/usr/local/slurm/bin/scontrol show job $SLURM_JOB_ID 2>/dev/null | grep -o 'CPU_IDs=[0-9,-]*' | head -1)"
echo "  slurm AllocTRES      : $(/usr/local/slurm/bin/scontrol show job $SLURM_JOB_ID 2>/dev/null | grep -o 'AllocTRES=[^ ]*' | head -1)"
