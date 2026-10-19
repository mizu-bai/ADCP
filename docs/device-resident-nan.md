# A1 设备臂 NaN 调查 —— 交接文档

> 状态:**已解决(RESOLVED)**。RTX 4090 上 10k 步四项验收全绿,根因修复已提交。
> 本文取代此前所有的口头/聊天结论。最后更新:见 git log(b7af0d3)。

## 0. 环境、服务器与连接方式(先读这个)

### 机器拓扑

| 机器 | 角色 | 地址/访问方式 |
|---|---|---|
| **Mac**(本机) | 开发工作区,仓库镜像 | `~/Documents/deepseek-harness/default-workspace/adcp-src-vibe`(另有当轮工作副本 `a1-work/`) |
| **wsl2** | 仓库母本(git 仓库、omp 开发、native 构建) | `ssh wsl2`(Mac 的 ~/.ssh/config 已配好别名)|
| **master** | 登录节点(SLurm 提交、CUDA 构建) | `ssh master` —— **从 wsl2 跳**,需先 `export SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock`(agent 已加载 id_ed25519)|
| **node-ada89x1-01** | GPU 节点(RTX 4090, sm_89) | 从 master:`export SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock; ssh node-ada89x1-01`(全称,无别名)|
| **node-ada89x1-02** | GPU 节点(4090) | 同上 |
| **node-ada89x4-01** | GPU 节点(4080 SUPER,sm_89 兼容) | 同上 |

**关键**:master → node 的 ssh 必须带 `SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock`。agent 若失效,重新在 master 上执行一次 `ssh-add ~/.ssh/id_ed25519`。

### 路径

| 内容 | 路径 |
|---|---|
| 仓库 | `/home/jhli/MetaNovas/ADCP-vibe`(master 和 node 共享 NFS home;wsl2 上是 `/home/jh-li/MetaNovas/ADCP-vibe`)|
| **快构建二进制(当轮迭代用)** | `/home/jhli/MetaNovas/bench_aot/a1/adcp_a1` |
| 全量构建二进制(正式) | `/home/jhli/MetaNovas/bench_aot/a1c/adcp_a1c`(sm_89)|
| omp AOT 二进制 | `/home/jhli/MetaNovas/bench_aot/a1omp/adcp_a1omp` |
| 测试目录 | `/home/jhli/adcp-test/3NJG`(含 `seq.txt`、`constrains`)|
| 帧表常量 | `peptide.c:34-45`(`vec3 ca, h, n, c, o, ca_, h_, n_` + `n1, c1, n1_, cn1, cn1_` + `ican, icac, ican_, skew, skew_` + **`cacb, caca, caca_`**)|
| 池结果 | `/home/jhli/MetaNovas/pa_a1omp_<seed>.out` |
| 探针脚本 | `/home/jhli/MetaNovas/ADCP-vibe/scripts/sycl/a1_silent_diag.sh` |
| 当轮运行日志 | `/home/jhli/MetaNovas/a1_probe_run1..6.log`(master)|

### 运行命令(完整、可直接粘贴;已含全部坑的修法)

```bash
# 在 master 上(注意 slurm 不在默认 PATH;salloc 本地跑没有 libcuda,必须 srun 投节点):
export PATH=/usr/local/slurm/bin:$PATH
export SSH_AUTH_SOCK=/tmp/ssh-agent-jhli.sock
salloc -p gworkq -w node-ada89x1-01 --gres=gpu:1 --time=00:20:00 srun -n1 bash -c "\
  cd /home/jhli/adcp-test/3NJG && \
  export LD_LIBRARY_PATH=/home/jhli/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64 && \
  export ADCP_SYCL_DEVICE=gpu ADCP_MC_DEVICE=1 && \
  /home/jhli/MetaNovas/bench_aot/a1/adcp_a1 -t 2 -s 424242 \"\$(cat seq.txt)\" -r 1x10000 \
  -p 'Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0' -o /tmp/out.pdb" \
  2>&1 | tail -3
```

### 规矩(踩过的坑)

1. **不要把 sycl_score.cpp / energy_device.h 放进 /tmp 再 scp**——master → node 的 tar 推送曾因 NFS 锁失败;用 `tar xzf - -O <file> > file.new && mv` 绕过。
2. **必须走 Slurm,且必须 `srun` 投到节点**——`salloc ... <命令>` 是在 master **本地**执行(没有 libcuda,报 "No matching device");要 `salloc ... srun -n1 bash -c '...'`。另外 master 非交互 shell 里 slurm 不在 PATH:`export PATH=/usr/local/slurm/bin:$PATH`。不要加 `--cpus-per-task=32`(srun 布局报 "Unable to layout tasks")。
3. **二进制路径陷阱(本轮实际踩坑)**:`scripts/sycl/a1_fastbuild_inner.sh` 的 `LABEL=a1` → 产物是 **`bench_aot/a1/adcp_a1`**;而 `a1c/adcp_a1c` 只有全量 `acpp_build.sh cuda:sm_89 a1c` 才刷新。跑之前先核对 `md5sum` 与 fastbuild 打印的 `FAST BUILD OK <md5>` 一致,否则测的是旧二进制(run1/run2 就这么白跑的)。
4. **fastbuild 复用旧串行对象**:`a1_fastbuild_inner.sh` 只重编 `energy.c` + `sycl_score.cpp`,链接复用上次全量构建的其余 `.o`。改了其他 `.c`/`.h` 后要跑全量 `acpp_build.sh`,或至少知道自己在测什么。
5. **不要缩写节点名**——用全称 `node-ada89x1-01`。
6. **golden 校验**:`make check`(wsl2)输出 `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` = 通过。任何改动后先 `make check` 再上节点。

## 1. 结论(原"现状一句话")

**根因:设备 TU 把 4 个命名空间级常量读成 BSS 零。`branch()` 里 `lincomb(zz, p*cacb, zz, q*cacb, xy)` 因 `cacb=0` 返回 (0,0,0),`add(a->cb, a->ca, zz)` 使 `cb` 与 `ca` 逐位相同;打分器的 `normalize(CA−CB=0)` 除零,`0×inf` 在此工具栈上铸出 float sNaN `0x7FFFFFFF`,提升为 double `0x7fffffffe0000000`,写进 `aat[1].g`。** 修复 = 把 `cacb/caca/caca_/hbond_cutoff` 加入帧表上传(44→48 doubles)+ 内核侧 repoint + 对这 4 个符号 de-const。修复后首 NaN 消失。

## 2. 完整因果链(全部有探针/实测证据)

1. acpp 的分离设备镜像模型:宿主 TU 里初始化的命名空间级全局,设备 TU 里只有 `extern` 声明 → 链接时合成为 **BSS 零**副本。上一轮的帧表修复上传了 44 个 double(ca/h/n/c/o/… + ican/icac/ican_/skew/skew_),**但漏了 `cacb`(CA–CB 键长 1.532)、`caca`(3.819)、`caca_`、`hbond_cutoff`(49)**。
2. `acidate()` → `branch(zz, can, cac, lev)`:can/cac 归一化、叉乘、点乘都正常,但最后 `lincomb` 的两个标量系数都乘 `cacb=0` → `zz=(0,0,0)`。
3. `cb = ca + 0 = ca`(**逐位相同,有限值,不触发任何 NaN 守卫** —— silent degenerate)。
4. `scoreSideChain/scoreSideChainNoClash`:`normalizedVector(CA, CB, v3)` 中 `v=0`,`n=1/0=inf`,`v=0×inf=NaN`;此栈上铸出的是 **sNaN `0x7FFFFFFF`**(nanbits 实测 `sqrt(-1)→7fffffff`;毒 double→float cvt 不 quiet,`→7fffffff`)。
5. mat 的 v2/v3 列变 sNaN → `tc[i][j] = mat×coords` 全 sNaN → PRO 路径 `a->g[0]=tc[SCRot][0][0]` 提升 `0x7fffffffe0000000` → `aat[1].g` 中毒 → `allowed()` 4014 步 sweep 首次抓到,erg 矩阵 12–16/64 NaN,RNG draws 塌到 79k–133k。
6. NaN 只在 CUDA 后端出现、omp 干净,因为 omp 腿读的是宿主端的真值 1.532。

**为什么 5.2 的 `sqrt(fmax(0,·))` 假设不对**:sqrt 的参数不是 ULP 负数,是精确 0(退化帧)——修帧才是正解,单独 clamp sqrt 治不了(且会把 NaN 变成静默的错误几何)。

## 3. 修复内容(commit b7af0d3 + 5e2ada0)

| 改动 | 文件 | 说明 |
|---|---|---|
| 帧表上传 44→48 doubles | `sycl_score.cpp` | 新增 `cacb/caca/caca_/hbond_cutoff` 上传 + 内核 repoint(`const_cast<double&>(::cacb) = d_frames[44]` 等)|
| **`caca_` 不得 repoint** | `sycl_score.cpp` | 设备 TU 没人读它 → 设备镜像里**没有这个符号的存储**(cuobjdump 验证),repoint 写它直接 CUDA 700 |
| 四常量 de-const | `peptide.h/peptide.c/energy.h/energy.c` | **const 全局在设备镜像里落只读节,repoint 写它 = CUDA 700**;`ican/skew` 当年能 repoint 成功正因为它们本来就非 const。宿主从不写它们,golden 不受影响(两次 make check ok)|
| `peptide.c` 两处局部 `extern const double caca` | `peptide.c:1401,1596` | 与文件级非 const 声明冲突会编译错,同步去 const |
| PRO 路径探针 | `energy_device.h` | scoreSideChain 是 ADenergyNoClash 窗口内**唯一**写 aat[1].g 的函数(残基1 PRO 走 scoreSideChain,不走 NoClash)——入口态/帧分类/铸毒点/g 写源四级捕获 |
| snap 越界修复 | `energy_device.h` | `ADCP_SNAP_TOTAL 256→288`:帧探针写 snap[254..271] 越界 16 个 double(设备+宿主两侧都越界)|
| NoClash mat dump 修复 | `energy_device.h` | 原来把 `float mat[3][4]` 当 `double[12]` 读——垃圾+越界读;逐 float 提升修复 |
| latch 判据修复 | `energy_device.h` | 一等wins latch 必须判哨兵 `-12345.0`,**判 `==0` 永远不开火**(旧 SCRot 诊断就这么哑的)|

## 4. 验收结果(验收标准全部达成)

`node-ada89x1-01`,10k 步,seed 424242,build `d920d70959`(run6,2025-10-19):

| 指标 | 验收标准 | NaN 时代 | 修复后 |
|---|---|---|---|
| first NaN | **-1** | 4014 | **-1** ✓ |
| erg NaN | **0/64** | 12–16/64 | **0/64** ✓ |
| RNG draws | **~49 万** | 79,480–133,017 | **491,739** ✓ |
| best target energy | 与 omp 腿同数量级 | 2617.59 | **8.61953**(与 omp 8.61953 精确一致)✓ |
| golden a52978d… | 不动 | — | make check ok(两次)✓ |

## 5. 遗留与观察(不阻塞,接手者须知)

1. **`ADCP_SIDECHAIN_GUARD` 从未被任何构建定义过**——scorer 入口守卫、SCRot clamp(5100b41/2d4c08a 那批)全是死代码。现在根因已修可以不管;若要启用,在构建里加 `-DADCP_SIDECHAIN_GUARD` 并重新验收。
2. `snap[160]/[161]`(crankshaft/post-move 时间线)在设备单 launch 路径下不写(-12345)——这两个探针所在的函数不在该路径上,属探针覆盖面问题,非 bug。
3. **性能实测(10/19,同 case 同 seed,2k/10k×3/50k,脚本 `~/MetaNovas/bench_a1_perf.sh`)**:GPU 设备腿 10k 步 wall 76.5–80.0 s(2k=21.9s、50k=286s → 启动 ~7s + 边际 ~5.2–7 s/千步);CPU native 10k=0.67s(50k=2.3s,≈41 ms/千步);CPU omp 10k≈1.1s。**GPU 现慢 ~80–120×,属 A1 阶段设计使然**(整循环单 work-item 串行复刻 + 4090 fp64=1/64 吞吐),设备臂的速度收益要等批量化阶段(每 work-item 一条独立轨迹)。注意 `-t` 是 tmask(hex)不是线程数;节点上 adcp_native 是 10/15 旧构建(其 50k hash 与 golden 不符属预期,当前源码 golden 由 wsl2 make check 保证)。
4. `ADCP_SCRATCH_ROT/ATOMS` 在设备分支是常量 81/11(2673 floats ≤ 4096 池)✓;5.4 的站点审计可降级为"加一个编译期断言"的低优先项。
5. 交接文档第 6 节的探针槽位图已更新:92–96/97–120/121–135/148–149/153–159/164–169/188–191/209–210/248–251/263–286 归新探针;263–287 是 SNAP_TOTAL=288 后的新空间。

## 6. 诊断基础设施(全部就绪,可复用)

| 工具 | 位置/用法 |
|---|---|
| 哨兵填充 + 写入普查 | launcher 自动(`snap` 全量 `-12345.0` 初始化;运行后 host 打印最多 96 个被写槽位及 hex)|
| scoreSideChain 入口态 | `snap[92–96]`(id/num/nbRot/nbAtoms/入口坏原子标志)+ `snap[97–120]`(8 原子×3 原始 double)+ `snap[209/210/248–251]`(库首 charge/atype/首行/指针),last-wins,病灶 latch 触发后冻结 |
| 帧分类器 | `snap[148]`(stage: 1=mat坏 2=coords坏 3=tc坏输入好 4/5/6=v1/v2/v3坏)、`snap[149]`(索引)、`snap[121–135+164–166]`(mat)、`snap[167–169]`(coords行)、`snap[263–268]`(tc 值+位)、`snap[269–286]`(v1/v2/v3/N/CA/CB)|
| PRO g 写源 | `snap[153–158]`:raw SCRot(未 clamp)、nbRot、源 float 位、提升值、bestScore、score |
| sqrt-arg 探针 | `snap[188–190]`:site 2/3、参数 double、参数 f32 位 |
| 帧探针 | `snap[218..271]`(现已在界内):xaat[1] 旋转前后、chain->xaa_prev[src]、chain->xaa[1] 各 9 doubles |
| transform 探针(NoClash) | `snap[130..152]`(mat dump 已修为逐 float 提升)|
| nanbits | `snap[176..180]`:0/0→7fc00000、sqrt(-1)→**7fffffff**、溢出→7f800000、(bits)INT_MAX→7fffffff、毒 double→float→**7fffffff**(cvt 不 quiet)|
| chi1 探针 | `snap[190–196]` |
| 指针普查 | `snap[182–187]` |
| 运行方式 | 见第 0 节命令;**认准 `bench_aot/a1/adcp_a1`(快构建)并核对 md5** |

## 7. 验收标准(已全部达成,留档)

修复后 10k 步:`first NaN = -1`、`erg NaN = 0/64`、RNG draws ~49 万、
best target energy 与 omp 腿同数量级。—— 2025-10-19 run6 全部满足。

## 8. 关键提交(wsl2, cpp-port)

```
b7af0d3  A1 ROOT CAUSE + FIX: device TU read cacb/caca/hbond_cutoff as BSS zeros
5e2ada0  A1 5.1: PRO-path probes -- scoreSideChain is the only aat[1].g writer in the window
e39d2b2  docs: add section 0 -- machines, paths, connection chain, run commands
b0320a4  docs: device-resident NaN investigation handover
5100b41  A1: sentinel-filled snapshot + write census; probe slot remap
10bc760  A1: chi1 trace -- the NaN enters the mirror from the chain-kernel gamma writes
2d4c08a  A1: kernel-side view rebuild from top-level base pointers; SCRot clamp; empty-lib guards
541dbbd  A1: transform-write NaN probe + in-kernel NaN provenance experiment
cf9e82a  A1: 0-slot entry guards on the sidechain scorers; scratch paint; -O2 device TU
dcaf93d  Zero-stack scratchpad: the 244 KB kernel frame is gone
21774f4  erg-restore v2
80b83c8  (baseline: docs/golden-era state)
```

golden `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` 全程未动。

## 9. A2+ 性能路线图(已评审,未开工)

> 前提数据见第 5 节性能实测:GPU 设备腿慢 CPU ~80–120×,原因是整循环单 work-item
> 串行 + 4090 fp64=1/64 吞吐。A2 的目标是把设备臂从"正确性载体"变成"吞吐武器"。

### 梯队(按 ROI)

1. **A2-M1 副本级并行(必做,ROI 最高)**:`q.single_task` → `q.parallel_for`,R=64/256/1024 条独立轨迹并发。
   **真实工程量在数据布局**:9 个设备全局单例(`adcp_scratch_f64/f32`、`adcp_snap/ckpt/nan/val`、`g_randbuf/randidx/randcap`)
   必须 replica_ctx 化并全链穿透(chain/chaint 本就显式传参,改造是机械的)。
   量化:fp64 不动,≥~170 并发即打平 native(24k 步/s),R=1024 约 4–8× CPU——**fp32 是放大器不是前提**。
2. **A2-M2 热点 station 搬 shared(先测量)**:scratch 实际 ~45KB/副本(f64 28.5K + f32 16K),local_accessor 是
   group 级 → 2 副本/SM 反锁占用;4090 有 72MB L2(17.3MB 网格全进),DRAM 延迟论对 L2 命中不成立。
   只把 tc 表(10.7KB)等真热点搬 shared,其余等 profile。
3. **A2-M3 fp32 降精度**:显式 float 类型逐段转换(几何/插值先,ΔE 判据留 double);`ADCP_F32_MAPS` 开关已在树里。
   **红线:`-ffast-math` 禁用**——finite-math 假设会把 NaN 探针/守卫整体优化掉(A1 刚建立的纪律作废),重结合破坏复现。
   精度契约改为"统计等价 + fp64 参考臂保留"。
4. **A3 纹理内存**:9 张 3D fp32 image + sampler 硬件三线性。两个语义坑:clamp-to-edge 吃掉 `outofBoxPen` 越界罚项;
   坐标归一化要过 golden。L2 常驻后主要赚插值 ALU。
5. **A3 组内并行**:一 replica 一 work-group(64 线程),rotamer 扫描/energy2 pairwise/`reduce_over_group`;
   MC 循环本体串行,并行只在步内;组归约改浮点求和顺序,同样触碰精度契约。coop 基础设施已有(`sycl_score_rotamers_coop`)。

### A2 宪法(两条,源自 A1 教训)

- **per-replica 可复现性优先于速度**:每一步改造先锁 "replica i(seed s) ≡ native 单轨迹(seed s) 逐位一致" 的对拍,再谈快。
  这个纪律是 NaN 能被抓获的唯一原因。
- **RNG 契约默认 philox 双端**(设备 C++ 与 native C99 同实现,counter-based,`seed+replica+step` 直算流):
  host 预填充缓冲在 50×2.5M 步(80 亿 draws)规模不可行,且只有 philox 能保住上面的对拍能力。换 RNG = 轨迹换代,
  需重锚 golden——属一次性的、有意识的契约切换。

### M3 杠杆清单(fp32 现状盘点,10/19 核实)

| 部件 | 现状 | M3 动作 |
|---|---|---|
| 侧链打分-帧数学(N/CA/CB→v1/v2/v3→mat) | **纯 fp32**(golden 引擎自带,`scoreSideChain` 连 argmin 都是 float) | 无需动 |
| tc 写循环 | 存储 fp32,**算术 fp64**(rotamer 库是 `double*`,提升规则) | **杠杆 1:库转 float**,最内层热点真 fp32 |
| 网格插值 | 部署构建全 fp64(`ADCP_F32_MAPS/F32_GE` 默认关,17.3MB=double 表) | **杠杆 2:开 `ADCP_F32_GE`(level 1b)**;1a 已实测 30 池零位移,1b 需池级重验;显存 17.3→8.6MB |
| 重建/旋转(`acidate`/`branch`/`rotmatrix`) | 全 fp64 | 后置(每 move 一次,非每 rotamer-atom) |
| MC 状态/erg/Metropolis 判据 | fp64,**政策红线不动**(fp-decisions.md Level 3 = "do not") | 不动 |

进度背书:`docs/fp-decisions.md` §7-8(level 1a 实现+探针+30 池测量的完整记录)。
GPU 上的实测数据(F32 臂 vs fp64 臂,同 case):见 bench_a1_perf_f32 轮次。

### fp32 阶梯实测(10/19,GPU node-ada89x1-01,10k 步 seed 424242,均值)

| 臂 | 构建 | 10k wall | 10k 能量 | 50k 能量 |
|---|---|---|---|---|
| fp64 基准 | a1c 6ee67721cf | 77.8 s(76.5–80.0)| 8.61953 | -11.4445 |
| +网格 fp32(level 1b)| a1cf32 无 LIBS | 74.6 s | 8.61953 | -8.2753 |
| +网格+库 fp32(三开关)| a1cf32 e7dde2d8a8 | **68.1 s(66.9–70.4)** | 8.61953 | -8.2753 |

- **单 work-item 内核上全 fp32 打分链只买 ~12% wall**——延迟受限,不是吞吐受限;
  fp32 的 30–60× 算术红利要等 A2-M1 把内核带进吞吐态才兑现。阶梯顺序(M1→M3)被数据证实。
- 两个 F32 臂的 50k 能量同为 -8.2753(同一 F32 轨迹族);与 fp64 的 -11.4445 分叉 = 精度契约切换,
  与 fp-decisions.md 的 1e-6 位移/事件率论证一致。
- F32 臂验收:first NaN -1、erg 0/64、draws 491,739(流未动)、确定性 ×3 ✓。日志
  `/home/jhli/MetaNovas/a1_f32libs_10k.log`。**注意节点 /tmp 是每作业私有**,作业结束即清,留档日志写 NFS home。

### 建议节奏

A2-M1+M2 一档(几小时内能出 50 条链即算工程落地)→ fp32 一档(评测集统计等价验证)→ 纹理/组内并行留给专门的 HPC 优化轮。

## 10. A2-M1 实施设计(已定稿,未写码——下一会话从这里开工)

### 关键勘察结论(10/19)

- A1 内核体只是壳:设完全局后整个 MC 循环在 **`adcp_mc_loop(rdev, cview, tview, bview, spdev)`**(sycl_score.cpp:2624),
  四视图已参数化 → per-replica 化的侵入面比预想小得多。
- scratch 站点仅 **7 处**(energy_device.h:3149 coordsSet、3245/3250 energies、4047/4472 tc、4589 suffix、5058 allowed-ADE),
  全部在持有 `chain`(或 `chain_rng`,同为 Chain*)的函数里。
- RNG:设备 `adcp_rand(c) = adcp_rand_draw()`(vec3.h),读 `g_randbuf`(sycl_score.cpp:62,kernel 2506 赋值)——
  **缓冲值就是 host glibc rand() 流**,所以设备轨迹天然等于 native。vec3.h 里已备好 xorshift(`adcp_rng_next`,phase B 预留)。
- 诊断(snap/ckpt/nan/val)是全局单例,~50 个引用点 → A2 内核直接置 NULL 关闭;A1 内核原样保留当诊断车。

### 实施步骤

1. **env 穿透**:`Chain` 加 `void *adcp_env;`(原生臂恒 NULL,零行为变化;`struct adcp_rep_env`
   = {scratch_f64, scratch_f32, randbuf, randidx, randcap} 定义在 energy_device.h 设备分支)。
   7 个 scratch 站点改 `(env ? env->scratch_f64 : adcp_scratch_f64) + OFF`;A1 内核构建视图时显式
   `cview_local.adcp_env = NULL` 钉死语义。
2. **A2 内核**:`q.parallel_for(range<R>)`,每 work-item:取 `rep=id`,从捕获的 per-rep 基数组建**局部视图**
   (链镜像本来就是 per-replica 数据),局部 `struct adcp_rep_env`(scratch 切片+rng 切片),
   `cview_local.adcp_env = &env_local`(私有地址,work-item 生命期内有效),调 `adcp_mc_loop`。
   诊断全局置 NULL。rdev 也 per-replica(含 currIndex/targetBest 可变状态)。
3. **RNG 契约(重要简化)**:M1 不换 philox!每副本一块预填充缓冲:`srand(seed+rep)` 填 steps×64+4096,
   → **副本 i ≡ native(srand(seed+i)) 逐位对拍免费获得**(A1 性质直接继承)。验证规模完全可行
   (R=64×10k 步 = 41M draws ≈ 0.4s host 填充)。philox/xorshift-per-replica 留 M2(生产 50×2.5M 步 = 80 亿 draws 才需要)。
4. **发射器**:`ADCP_MC_REPLICAS=R`(默认 0=关闭走 A1);R×(McChain 镜像 + scratch + rng 缓冲 + rdev);
   结束后 R 次 store 回读,host 写 `<job>_<i>.pdb`(对齐 ADFRsuite wrapper 的命名)。
5. **验收门**:门1 = R=1 时 A2 副本与 A1 单副本同 seed 逐位一致(第一步就锁);门2 = 各副本与 native(seed+i) 对拍;
   门3 = R=64 吞吐曲线(R=64/128/256/512)+ 内存占位(镜像+scratch ~50KB/副本,rng 缓冲 R×165MB@10k)。
6. **红线**:golden 不动、A1 内核不动(除 cview_local.adcp_env=NULL 一行)、`-ffast-math` 永不引入。

### 状态
设计定稿于 10/19 会话(上下文耗尽,未写码)。下一会话:直接按上述 1→5 实施,先门1 后门3。

### A2-M1 实施勘察补充(10/19 晚,代码级)

- 发射器的镜像机械已完全副本化:`McReplica { adcp_replica *rep; McChain own; McChaint ownc; McChain swap[]; }`,
  套装 `alloc(q, src, NAA, Nchains) / load(src, chain, chaint) / store(dst) / release(q)` ——
  **A2 = R 个 McReplica 实例**(各自 load 同一初始构象),不是新造轮子。
- `adcp_replica`(引擎结构)已带 chain/chaint/swapChains —— 嵌套采样机制本就为多副本预留。
- A1 内核体 = 设全局 + 重建视图 + `adcp_mc_loop(rdev, cview, tview, bview, spdev)`;
  A2 内核 = `q.parallel_for(range<R>)`,每 work-item:
  ```cpp
  const int rep = (int)rid.get(0);
  Chain  cv = mreps[rep].view_of_own();      // 由捕获的基址数组重建
  Chaint tv = ...;                            // 同上
  struct adcp_rep_env env;                    // 私有(寄存器/私有内存)
  env.scratch_f64 = scratch_all + rep*STRIDE_F64;
  env.scratch_f32 = scratchf_all + rep*STRIDE_F32;
  env.randbuf = rbuf_all + rep*cap; env.randidx = &ridx_all[rep]; env.randcap = cap;
  cv.adcp_env = &env;                         // 私有地址,work-item 生命期内有效
  adcp_mc_loop(&rdev_all[rep], &cv, &tv, &bv, &spv);
  ```
- 发射器 ×R 清单:R×McReplica(同 load 同初始构象)、R×rng 缓冲(`srand(seed+rep)` 填 steps×64+4096)、
  R×scratch(TOTAL_F64+F32 各乘 R)、R×rdev、诊断置 NULL;结束 R 次 store 回读,host 写 `<job>_<i>.pdb`
  (与 ADFRsuite wrapper 命名一致;wrapper 的 seed 约定也是 seed+jobNum-1)。
- 开关:`ADCP_MC_REPLICAS` 环境变量,R 默认 1;=1 时走 A2 内核(与 A1 单副本对拍 = 验收门 1)。
- 状态:env 穿透已实现并推送(上轮);A2 内核+发射器未写。GPU 验证排队中(4090 被 madrid 占,
  三份 salloc 自动等;4080 显存被占)。

### fp32(level 1b)CPU 等价验证(10/19,16 seeds,10k 步,wsl2)

构建:`git worktree /home/jh-li/f32arm` + `-DADCP_F32_MAPS -DADCP_F32_GE`(C99,全量)。
结果:fp64 vs fp32 每seed best energy **16/16 一致到打印精度**(最大差 ~1e-5,两例;
其余逐位同;例:424248 -20.2378/-20.2378,424254 0.129597/0.129596)。
与 fp-decisions.md §8 的池级零位移结论互相印证。**A2-M3 的数值等价风险在 CPU 侧基本清零**,
GPU 上的问题只剩"速度是否兑现"。日志:`/home/jh-li/MetaNovas/f32_sweep.log`。
同轮附带:64-seed fp64 参考表(`ref_sweep.log`,gate 2 用)、randvector 优先级 bug 修复(a3a1191)。

### CPU 性能对照:原版 vs 新版(10/19,wsl2,10k×3 + 50k)

baseline 80b83c8(golden 原版,worktree 隔离构建)vs HEAD a3a1191(A2-M1 env 穿透全量):
10k:1.92/1.92/1.92 s vs 1.86/1.89/1.92 s;50k:6.52 vs 6.60 s(±1%,噪声级);
**两者 50k 输出哈希同为 a52978d8…(golden)且能量逐位一致**。env 穿透零性能损失、零数值漂移。
此前 wsl2 的 55 分钟爬行 100% 是 randvector 死循环 bug(a3a1191 已修),与 env 改动无关——本对照正式排除。
脚本:/home/jh-li/pvbench.sh,日志 /home/jh-li/MetaNovas/pvbench.log。
