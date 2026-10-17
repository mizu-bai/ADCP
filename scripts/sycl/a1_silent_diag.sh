#!/bin/bash
# Track-B 静默失败诊断 — 在有 GPU 的节点上以任意方式运行（直接 ssh 或 sbatch 均可）
# 用法: bash a1_silent_diag.sh
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:/home/jhli/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=/home/jhli/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
export ACPP_DEBUG_LEVEL=3
BIN=/home/jhli/MetaNovas/bench_aot/a1c/adcp_a1c
PARAMS="Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0"
cd /home/jhli/adcp-test/3NJG || exit 1
echo "host=$(hostname)  $(date)"
echo "== 1. cgroup / GPU 设备节点权限 =="
cat /proc/self/cgroup | head -3
for dev in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm; do
	if head -c 1 "$dev" > /dev/null 2>&1; then echo "  $dev  OK"; else echo "  $dev  DENIED/MISSING"; fi
done
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "== 2. SYCL runtime init (ACPP_DEBUG_LEVEL=3, 截取后端选择) =="
"$BIN" -t 2 -s 424242 "$(cat seq.txt)" -r 1x300 -p "$PARAMS" -o /tmp/a1sd_probe.pdb > /tmp/a1sd.log 2>&1
rc=$?
grep -a -iE "selecting backend|cuda|error|fail|warn" /tmp/a1sd.log | head -20
echo "  (rc=$rc)"
echo "== 3. A1 kernel 诊断（async_handler + wait_and_throw 已生效） =="
grep -a -E "SYCL async error|SYCL A1|first NaN|erg NaN|marker" /tmp/a1sd.log | head -10
echo "== 4. 完整 SYCL 日志尾部 =="
tail -6 /tmp/a1sd.log
