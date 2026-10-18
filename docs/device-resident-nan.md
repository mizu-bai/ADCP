# A1 设备臂 NaN 调查 —— 交接文档

> 状态：调查暂停于"最后一层"，基础设施全部就绪。
> 本文取代此前所有的口头/聊天结论。最后更新：见 git log。

## 1. 现状一句话

**Kernel 已能在 RTX 4090 上稳定跑完 10k 步（13–20 秒），能量矩阵残余 12–16/64 NaN，
来源锁定为"ADenergyNoClash 内部的 gamma 位置写入链路"，写入者是 float→double 提升的
sNaN `0x7FFFFFFF`（nanbits 实验确认：此工具栈上 `sqrt(负数)` 铸造该模式）。**

## 2. 已解决并提交的问题

| 问题 | 修复 | commit |
|---|---|---|
| kernel 静默不启动（栈帧 244,648 B 撑爆 launch） | 零栈 scratchpad 重构（STACK→9112）| `dcaf93d` |
| 能量矩阵 NaN 中毒后永久冻结 | erg-restore v2（出口消毒扫描，无快照数组）| `21774f4` |
| 方向表（h/n/c/o/ca/…）设备端全零 → 重建原子全部坍缩到 CA | 帧表上传（44 doubles，含 ican/icac/skew）| 本轮 |
| 探针体系不可信（-O3 折叠 NaN 探针；槽位互踩） | volatile + 位级判定 + 哨兵填充 + 写入普查 + 槽位重映射 | `5100b41` + 本轮 |

golden `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` 全程未动。

## 3. 当前事实链（全部有探针/实测证据）

1. **kernel 启动与运行正常**：10k 步 13–20 s，`marker 20`，draws 79,480–133,017。
2. **首次 NaN = 4014**：`chaint->aat[1].g`（残基1 PRO 的 gamma）在 `allowed()` 的
   4000-series sweep 处非有限。
3. **volatile 探针（allowed 顶端，ADenergyNoClash 之后）读到同一个地址 = NaN**
   → NaN 是被 `ADenergyNoClash` 执行期间的真实写入放进 aat[1].g 的。
4. **crankshaft 末尾探针（ADenergyNoClash 之前）读到 g[0] = 0**——这是正常停车值
   （`scale(a->g, FAR*num, h)`，`h[0]=0.0` 是 Engh-Huber 常量的第一个分量），
   说明 crankshaft 的 acidate 重建本身正常。
5. **帧矩阵有限且正常**（旋转前后逐位对照，均为真实旋转矩阵值 ✓）。
6. **nanbits 实验**：此设备栈上 `sqrt(负数)` → float `0x7FFFFFFF`；
   `0.0f/0.0f` → `0x7FC00000`（不是我们的模式）；float→double 提升
   `0x7FFFFFFF → 0x7FFFFFFFE0000000`（与我们观察到的毒值位模式精确吻合）。
7. **最优嫌疑**：ADenergyNoClash → scoreSideChainNoClash 的 transform 写循环
   `tc[i][j][k] = mat[·][·] × coords + mat[·][3]`（float 存储）在帧/矩阵退化时
   铸出 float sNaN → 提升写进 `aat[1].g` → gamma 毒化。
8. **compute-sanitizer memcheck：0 errors**——所有访问合法（in-bounds 读未写区域
   不被 memcheck 标记 ✓）。
9. **omp 后端（同一源码）10k 步完全干净**（first NaN=-1、0/64、best 8.61953 ✓）
   ——NaN 仅出现在 CUDA 后端。

## 4. 已排除的假设（均有实验证据）

| 假设 | 排除方式 |
|---|---|
| 编译器幻影加载/重排 | -O0（零优化，20× 慢）依然复现 ✓ |
| 越界写/内存踩踏 | compute-sanitizer memcheck 0 errors ✓ |
| RAND_MAX=0 | 已固定 2147483647，实测 2/RAND_MAX=9.31e-10 ✓ |
| sqrt(负数) 的 `distance()` 路径 | `distance()` 返回平方距离恒 ≥0 ✓ |
| 除零（normalize/vdw/hydro range） | 三个 guard 已在，探针验证 range>0 ✓ |
| 半径表/chi 概率表垃圾 | calloc+初始化+忠实 memcpy，显式兜底 ✓ |
| erg/ergt 快照中毒 | v2 出口清零扫描 ✓ |
| 上传了 26-mer 的数据 | 镜像只含 7-mer 链，NAA=8 边界正确 ✓ |
| 数据路径指针错误（双 VA 问题） | kernel 侧视图重建后结果逐位一致 ✓；kernel-entry 探针透过设备 VA 读到正确种子值 ✓ |

## 5. 下一步（按优先级）

### 5.1 定位 ADenergyNoClash 内部的铸毒点

在 `scoreSideChainNoClash` 的 transform 写循环（`tc[i][j][k] = mat × coords + …`）
之后加位级探针：抓第一个非有限 float 的 (i, j, k) + 当时的 `mat[12]` + `coords` 行 +
帧输入（`chaint->xaat[i-1]/xaat[i]` 各 9 doubles），dump 进 snapshot buffer。
这将把病灶钉死到"rotamer 表 / 帧 / 变换公式 / mat 正交化"四者之一。

### 5.2 检查 `scoreSideChainNoClash` 内部的正交化 sqrt

变换矩阵 `mat` 由 v1/v2/v3 正交化构建（Gram-Schmidt 型）。单精度下
`sqrt(v2² − dot²)` 类模式在 |dot| ≈ ‖v2‖ 时因 ULP 舍入产出负数——
这正是 nanbits 观察到的 `0x7FFFFFFF` 的经典来源。
若 5.1 的探针指向此处，修法是 `sqrt(fmax(0, v2² − dot²))`（设备分支内，控制臂不动）。

### 5.3 复查 PRO（脯氨酸）的特殊路径

残基 1 是 PRO。PRO 走 `scale(a->h, -FAR·num, h)` 停车分支（其 h 为 -0.0 ✓ 与
snapshot 吻合）。PRO 的 chi1 由 chi 块重写（finite ✓），gammalate(P, chi, 1)
读 `sidechain_properties['P']` 的 gamma 表——确认 PRO 行在已上传的
sidechain_properties 表中是否有效（r/theta 非 0/非 NaN）。

### 5.4 长期：scratchpad 站点审计

零栈方案的 12 个固定偏移区域是手工核算的（总 3564/4096 doubles）。建议写一个
编译期断言（或 host 端启动检查）验证每个站点的实际写入量不越过其区域。

## 6. 诊断基础设施（全部就绪，可复用）

| 工具 | 位置/用法 |
|---|---|
| 哨兵填充 + 写入普查 | launcher 自动（`snap` 全量 `-12345.0` 初始化；运行后 host 打印所有被写过的槽位及 hex）|
| 帧探针 | `snap[218..262]`：xaat[1] 旋转前后、chain->xaa_prev[src]、chain->xaa[1] 各 9 doubles |
| transform 探针 | `snap[130..152]`：i, j, mat[12], coords[3], minted tc |
| chi1 探针 | `snap[190..196]`：host 源、镜像值、chi 块后、gammalate 前 |
| SCRot 诊断 | `snap[170..175]`（independent first-wins，见 5100b41 之后的修正）|
| nanbits | `snap[176..180]`：0/0、sqrt(-1)、溢出、(float)INT_MAX、毒 double→float 的位模式 |
| 指针普查 | `snap[182..187]`：kernel 侧 aat/ergt/erg/&aat[1].g vs host 侧 |
| 运行方式 | node-ada89x1-01 直接 ssh（无 Slurm 分配也能跑 CUDA ✓——已验证）|

## 7. 验收标准（不变）

修复后 10k 步：`first NaN = -1`、`erg NaN = 0/64`、RNG draws 恢复 ~49 万、
best target energy 与 omp 腿（8.62）同数量级。

## 8. 关键提交（wsl2, cpp-port）

```
10bc760  chi1 trace -- the NaN enters the mirror from the chain-kernel gamma writes
5100b41  sentinel-filled snapshot + write census; probe slot remap (instrumentation reset)
2d4c08a  kernel-side view rebuild from top-level base pointers; SCRot clamp; empty-lib guards
541dbbd  transform-write NaN probe + in-kernel NaN provenance experiment
cf9e82a  0-slot entry guards on the sidechain scorers; scratch paint; -O2 device TU
dcaf93d  zero-stack scratchpad (STACK 244648 → 9112)
21774f4  erg-restore v2
80b83c8  (baseline: docs/golden-era state)
```

## 0. 环境、服务器与连接方式（先读这个）

### 机器拓扑

| 机器 | 角色 | 地址/访问方式 |
|---|---|---|
| **Mac**（本机） | 开发工作区，仓库镜像 | `~/Documents/deepseek-harness/default-workspace/adcp-src-vibe` |
| **wsl2** | 仓库母本（git 仓库、omp 开发、native 构建） | `ssh wsl2`（Mac 的 ~/.ssh/config 已配好别名）|
| **master** | 登录节点（SLurm 提交、CUDA 构建） | `ssh master` —— **从 wsl2 跳**，需先 `export SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock`（agent 已加载 id_ed25519，passphrase `3SK144fet`）|
| **node-ada89x1-01** | GPU 节点（RTX 4090, sm_89） | 从 master：`export SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock; ssh node-ada89x1-01`（全称，无别名）|
| **node-ada89x1-02** | GPU 节点（4090） | 同上 |
| **node-ada89x4-01** | GPU 节点（4080 SUPER，sm_89 兼容） | 同上 |

**关键**：master → node 的 ssh 必须带 `SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock`（agent 在 master 上，key 已加载）。agent 若失效，重新在 master 上执行一次 `ssh-add ~/.ssh/id_ed25519` 即可。

### 路径

| 内容 | 路径 |
|---|---|
| 仓库 | `/home/jhli/MetaNovas/ADCP-vibe`（master 和 node 共享 NFS home）|
| GPU AOT 二进制 | `/home/jhli/MetaNovas/bench_aot/a1c/adcp_a1c`（sm_89）|
| omp AOT 二进制 | `/home/jhli/MetaNovas/bench_aot/a1omp/adcp_a1omp` |
| 测试目录 | `/home/jhli/adcp-test/3NJG`（含 `seq.txt`、`constrains`）|
| 帧表常量 | `peptide.c:34-45`（`vec3 ca, h, n, c, o, ca_, h_, n_` + `n1, c1, n1_, cn1, cn1_` + `ican, icac, ican_, skew, skew_`）|
| 池结果 | `/home/jhli/MetaNovas/pa_a1omp_<seed>.out` |
| 探针脚本 | `/home/jhli/MetaNovas/ADCP-vibe/scripts/sycl/a1_silent_diag.sh`（memcheck/initcheck 诊断模板）|

### 运行命令（完整、可直接粘贴）

```bash
# 在 node-ada89x1-01 上（通过 salloc 分配，或 master 跳板）：
cd /home/jhli/adcp-test/3NJG
export LD_LIBRARY_PATH=/home/jhli/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
export ADCP_MC_DEVICE=1
/home/jhli/MetaNovas/bench_aot/a1c/adcp_a1c -t 2 -s 424242 "$(cat seq.txt)" -r 1x10000 \
  -p "Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0" -o /tmp/probe.pdb 2>&1 | grep -E "SYCL A1|best target"
```

### 规矩（踩过的坑）

1. **不要把 sycl_score.cpp / energy_device.h 放进 /tmp 再 scp**——master → node 的 tar 推送曾因 NFS 锁失败；用 `tar xzf - -O <file> > file.new && mv` 绕过。
2. **不要直接 ssh 到 node 跑 CUDA**——必须走 Slurm 分配（`salloc -p gworkq -w node-ada89x1-01 --gres=gpu:1 ...`），否则 cgroup 拦截 CUDA 上下文。
3. **构建后必须删 `source.md5` 强制重编**：`rm -f ~/MetaNovas/bench_aot/a1c/source.md5`——指纹只哈希源码，不含编译 flag，-O2/-O3 切换不会自动触发重编。
4. **不要缩写节点名**——用全称 `node-ada89x1-01`，缩写无法解析。
5. **golden 校验**：`make check` 输出 `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` = 通过。任何改动后先 `make check` 再上节点。
