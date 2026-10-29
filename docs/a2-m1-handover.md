# A2-M1 交接文档 — CPU SYCL 阶段(wsl2)

> 日期:2026-10-29。前置:device-resident-nan.md(A1 NaN 调查 + §9/§10 A2 设计)。
> 状态:A2 多副本内核已实现;**CPU generic 后端端到端已打通**;GPU 验证延后(卡紧)。

## 0. 一句话

A2 多副本内核(env 穿透 + parallel_for + 平面 Arena 发射器)已实现并全部提交;
**CPU generic(acpp)后端端到端已打通**(2000 步 pdb 完整产出);剩余 = 全规模 CPU 验证
(本文件 §3 的清单)+ CUDA 后端验证(等卡)。

## 1. 一切在哪里

| 内容 | 位置 |
|---|---|
| 仓库(git,branch cpp-port) | wsl2:/home/jh-li/MetaNovas/ADCP-vibe,HEAD 9f4f56d |
| A2 CPU 二进制(可用) | wsl2:/home/jh-li/MetaNovas/bench_aot/a1cpu/adcp_a1cpu |
| acpp 环境(mamba 装) | wsl2:~/miniforge3/envs/acpp-env(adaptivecpp 25.10.0-cpu_llvm19) |
| 运行库快照(备用) | wsl2:~/a1cpu-libs/ + ~/adcp_a1cpu(同二进制) |
| 64-seed native 参考表 | wsl2:/home/jh-li/MetaNovas/ref_sweep.log(ref seed= 行 ×64,含能量+stripped哈希) |
| fp32 16-seed 等价表 | wsl2:/home/jh-li/MetaNovas/f32_sweep.log(f32 seed= 行) |
| fp32 臂二进制 | wsl2:/home/jh-li/f32arm/adcp_Linux-x86_64(C99,-DADCP_F32_MAPS+GE) |
| 测试目录 | wsl2:/home/jh-li/adcp-test/3NJG(seq.txt + constrains + maps) |
| master 树 | /home/jhli/MetaNovas/ADCP-vibe —— **= pre-A2 降级态(二分遗留)**,GPU 阶段恢复时先从 wsl2 同步 8 个文件 |
| master 树上的 A2-era 日志 | /home/jhli/MetaNovas/{gf_r2,gf_r64,a2gate_r1,r2,a2cpu_R*}.log 等 |

## 2. A2-M1 已完成内容(全部在 wsl2 仓库)

- **env 穿透**:Chain.adcp_env 字段 + `struct adcp_rep_env`(vec3.h)+ `adcp_rand_draw_env(env)`
  (vec3.h)+ 设备宏 `adcp_rand(c)=adcp_rand_draw_env(ADCP_ENV_OF(c))`(peptide.h)+
  `adcp_chain_env()` 访问器 + 7 个 scratch 站点 env 回退(energy_device.h)+
  bias/energy2/energy2cyclic/randvector 签名穿链(含 energy.h/energy.c/metropolis.c/rotation.h)。
  env=NULL 时全部回退全局路径 —— 行为与 A1 逐位一致(golden 复验 ✓)。
- **A2 parallel_for 内核 + 平面 Arena 发射器**:R×(own/ownc/swap 镜像 + scratch + rng 缓冲)
  平面 Arena,内核内算术寻址(无指针数组),每 work-item 序言(设备全局 + 帧表重指向 +
  env 挂载),`adcp_mc_loop(mreps_dev[repi], ...)`。
- **修复**:randvector 优先级死循环(a3a1191);swapChains 越界(槽 10 未初始化,24dcb76);
  -fPIC(ld.lld PC32)+ -Wl,--export-dynamic(dlopen 符号)+ ld.lld 符号链接(运行时工具链)。
- **已验证**:golden 50k ✓;2000 步端到端 pdb ✓;CPU generic 后端 2000 步 ✓。

## 3. CPU 端测试清单(按序执行,全部在 wsl2)

1. **R 缩放曲线重跑(最优先)**:上轮曲线用的是缺 prologue 的二进制,结果无效。
   `setsid nohup /home/jh-li/rcurve.sh &`(脚本已就绪,会自动 R=1/4/16/32/64 × 10k 步)。
   预期:R≥2 墙钟 ≈ R=1(副本并行);各副本 best 随 seed+i 分化;汇总吞吐表。
2. **门 1 CPU 版**:R=2 的 replica-0(seed 424242)best ≡ native 同 seed 10k(12.0475,
   见 ref_sweep.log)。
3. **门 2 CPU 版**:R=64 各副本 best/哈希 vs ref_sweep.log 对应 seed 逐一对拍。
4. **fp32 等价扩展**:f32arm 二进制跑 64-seed 全表,与 fp64 表对比(level 1b 强化,
   16-seed 已全一致)。
5. **10k 能量差异调查**:native 424242/10k = 12.0475,旧 device 10k = 8.61953 —— 同 seed
   同步数不同结果。CPU 双端已证确定 → 差异来自构建/代码路径 → 定位后消除(可能是 A1-era
   的已知 device-vs-native 差异,或 -t 2/tmask 语义)。
6. **逐副本 pdb 导出**(小改):launcher store 循环 + host 端写 <job>_<i>.pdb(对齐
   ADFRsuite wrapper 命名)。

## 4. 运行手册

### 4.1 跑 A2 CPU 测试(wsl2 本机,无需 GPU/集群)

    cd /home/jh-li/adcp-test/3NJG
    export LD_LIBRARY_PATH=/home/jh-li/miniforge3/envs/acpp-env/lib
    export ACPP_PLUGIN_PATH=/home/jh-li/miniforge3/envs/acpp-env/lib/hipSYCL
    export PATH=/home/jh-li/miniforge3/envs/acpp-env/bin:$PATH
    export ADCP_MC_DEVICE=1 ADCP_MC_REPLICAS=2     # R=2..64
    /home/jh-li/MetaNovas/bench_aot/a1cpu/adcp_a1cpu -t 2 -s 424242 "$(cat seq.txt)" \
      -r 1x10000 -p "Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0" -o out.pdb

注意:`-t 2` 是 tmask(hex)非线程数;ACPP 插件路径必须指 acpp-env(运行时按前缀找后端)。

### 4.2 重建(wsl2)

    cd /home/jh-li/MetaNovas/ADCP-vibe
    export PATH=/home/jh-li/miniforge3/envs/acpp-env/bin:$PATH LD_LIBRARY_PATH=/home/jh-li/miniforge3/envs/acpp-env/lib
    CFLAGS="-std=c++17 -O3 -mavx2 -fPIC -ffp-contract=off -fno-fast-math -Wno-c++11-narrowing -DENGINE_RANK_WEIGHT=0.25"
    acpp $CFLAGS -DUSE_SYCL --acpp-targets=generic --gcc-toolchain=/usr -I. -c sycl_score.cpp -o sycl_score.aot_pic.o
    g++  $CFLAGS -DUSE_SYCL -DADCP_BUILD_FP=\"picw\" -I. -c energy.c -o energy.aot_pic.o
    acpp $CFLAGS --acpp-targets=generic --gcc-toolchain=/usr -Wl,--export-dynamic \
      energy.aot_pic.o sycl_score.aot_pic.o nested.aot_a1cpu.o ... -lm -o /home/jh-li/MetaNovas/bench_aot/a1cpu/adcp_a1cpu

(-fPIC 与 --export-dynamic 是 generic 后端硬要求:内核 .so 运行时链接 + 主程序符号导出。)

### 4.3 参考表再生成

    /home/jh-li/ref_sweep.sh    # seeds 424242..+15(改循环可扩展)
    /home/jh-li/ref_sweep2.sh   # seeds +16..+63

## 5. CUDA 后端遗留(GPU 空闲时)

- parallel_for 启动崩溃(CUDA:700 illegal address):CPU generic 后端同代码正常 →
  CUDA 特有的启动/传递机制问题。入口:compute-sanitizer(CUDA bin 下)跑 R=2;
  或逐段禁用内核体定位。注意节点 GPU 状态污染窗口:madrid/大作业刚退场后几分钟内
  cudaMallocManaged 可能瞬态失败,重试即可。
- master 树恢复:从 wsl2 同步 8 个 A2 文件 + 全量 acpp_build.sh cuda:sm_89 a1c。
- GPU 门 1/3:同 CPU 门 1/3 的对拍逻辑(参考表已备)。

## 6. 关键提交链(wsl2 cpp-port)

    9f4f56d A2-M1: re-enable adcp_mc_loop(stage-B isolation 完成)
    1b6e39c A2-M1: launcher tail rebuilt cleanly
    50a7520 A2-M1 fix: parallel_for 分支补内核序言(CUDA:700 根因)
    24dcb76 A2-M1 fix: swapChains 越界(槽 10 垃圾)
    a3a1191 A2-M1 fix: randvector 优先级死循环
    5e2ada0/e39d2b2/e335b47 (A1 NaN 调查完结 + §9/§10 设计)

## 7. 2026-10-30 复核更正（重要）

**§0/§2 的"CPU generic 后端 2000 步端到端已打通"不成立**：`-o` 输出文件在启动阶段
即写入参数头，内核随后在首步内崩溃——留下"完整-looking"的 pdb。10-21 的验证是假阳性
（老二进制今日复测同样秒崩，dmesg: segfault at 0x1b8, in *.jit.so）。

当日已修复并提交（单 commit）：

1. **R>1 Arena 发射块**：1b6e39c 的 launcher-tail 重构删掉了 per-replica 的
   scratch/RNG/env/mirror 分配（~70 行），内核仍解引用 `_all` 数组 → R>1 必崩。
   已从 50a7520 原样恢复（守卫 nrep>1）；tC 实测打出
   `SYCL A2: 2 replicas, seed base 424242, cap/rep 7296` 且内核开跑。
2. **槽 10 best-state 镜像**：24dcb76 把 McReplica 四处循环从 `<=` 改成 `<`，
   丢了 swapChains[10]（main.c 池初始化注释："last element is with the best
   energy"；mc_loop 的 copybetween(rep->swapChains[swapLength], chain) 等主动
   读写它）→ 内核内 xaat 行拷贝（72B 步长）写穿空基址（fault 0x90, error 6）。
   六处循环恢复 `<=`（对齐 180fdaf）。
3. **设备侧 env 卫生**：A2 的 adcp_rand→chain->adcp_env 间接层读了从未初始化的
   堆垃圾（老二进制崩点 0x1b8 = env 0x1a0 + offsetof(randidx)）。
   McReplica::load 现在把所有设备侧链 env 置 NULL（A1 全局路径），R>1 launcher
   把 rep->chain 与池指向各自副本的 env 切片。
4. **clash_f32_on()**：ADCP_CLASH_F32 覆盖时不再构造 SYCL queue
   （dev_queue() 是实参求值，probe 早退也会执行）——播种前的任何 SYCL 触点
   都会扰动 transmutate 摆放所依赖的 glibc rand() 流。

**当前状态**：env/槽 10 两处崩溃已消除（fault 点已迁移，-g 构建能走得更深，
最终 SIGFPE 整数除零）——内核存活前至少还有一处设备侧未初始化数据。
定位需要调试器（wsl2 无 gdb/lldb，建议 `sudo apt install gdb` 后对
`*.jit.so` 内偏移做行号级定位；或给 sycl_score.cpp 加 -g 重编——
DWARF 会否传入 SSCP JIT 未验证）。

**运行注意事项**：

- 摆放确定性：SYCL 初始化/JIT 与主线程并发消费 glibc rand()（LD_PRELOAD 垫片
  证实：垫片串行化下新旧二进制都是精确 36 次 draw、摆放与原生逐位一致）。
  门测试前必须 (a) export ADCP_CLASH_F32=0，(b) 空闲机器，(c) 先 peek
  `transmutate!!!` 与原生行比对（-22.835 14.457 49.879 @424242），不一致则
  重试——不过自检通过才能开跑。
- **acpp 内核缓存在本机不生效**：`~/.acpp/apps/<bin>-<hash>/jit-cache/` 在积累
  条目，但每次 run 仍全新 JIT（~10 分钟/内核，警告
  "resulted in new binaries being JIT-compiled" 每次出现）。key 失配原因未查。
  这是迭代成本高的主因，值得单独排查。
- fp32 臂 64-seed 全表已跑：61/64 与 fp64 打印精度完全一致，3 个 seed 差最后
  一位（~1e-6 相对；f32 表在 /tmp/f32_64.txt，原始日志 /tmp/f32_*.log）。
  是否收紧 fp-decisions 红线待定。
