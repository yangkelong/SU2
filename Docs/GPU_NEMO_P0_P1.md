# NEMO 双卡数值验证、Full-MG、限制器与性能优化

2026-12-29，`gpu-nemo`，基线 `966013b5c6`。测试使用原生 `SU2_NONEQ`、FP64、同机 RTX 6000D，GPU 3 和 4 各一个 MPI 进程，GPU 5 用于独立的单卡测试。跨卡均使用两张物理卡。CPU 通道隐藏所有 GPU。测试与实现见[求解器说明](GPU_NEMO_Port.md)、[限制器](GPU_NEMO_Limiter.md)和[长程及强扩展](GPU_NEMO_Scaling.md)。

**适用范围**　相同网格分区的 CPU / GPU 和三种通信方式可以直接对照。跨分区多重网格、默认限制器的近零梯度系数以及非物理点反复恢复的黏性算例需单独判断。下文分别给出反例。短程结果不能证明任意网格、所有物性库或长期稳态求解均已通过。

## P0　同分区 CPU 对照与跨通信方式验证

[回归程序](../TestCases/cuda_nemo_regression.py)每个配置先运行 CPU，再运行 GPU，除启用 CUDA 的选项外共用设置。参考端是本分支 CPU。单卡对照单进程 CPU，双卡对照两个 MPI 进程的 CPU。每进程一个主机线程。按设备 PCI 地址、MPI 通信日志和非空 halo 核实设备与后端。`MPI_DIRECT` 代表传给 MPI 的是设备指针，未测 MPI 实现内部的物理传输路径。

对每个字段使用 `max|GPU−CPU| / max(1,max|CPU|)`，再跨字段取最大值。RMS 从日志中的常用对数还原到线性量，再按参考峰值和 1 的较大值归一。它不等于两条对数曲线的最大绝对距离。场量阈值为 1e−9，RMS 阈值为 1e−8，线性迭代次数逐步核对。常规监控量和闭域守恒另行核验。

| 后端 | 物理卡 | 同分区通过 | 最大场差 | 最大 RMS 差 | 线性步数差异 |
|---|---|---:|---:|---:|---:|
| 单卡 | 3 | 13/13 | 1.527e−14 | 5.414e−14 | 0 |
| HOST | 3、4 | 13/13 | 2.527e−14 | 1.818e−14 | 0 |
| CUDA-aware MPI，MPI_DIRECT | 3、4 | 13/13 | 2.527e−14 | 1.818e−14 | 0 |
| NCCL | 3、4 | 13/13 | 2.527e−14 | 1.818e−14 | 0 |

13 项覆盖 Roe、三维隐式、周期 MUSCL、周期黏性隐式、AIR-7、二阶重构、最小二乘重构、双时间、四组闭域黏性流和一个 V 循环配置。三种通信方式保存的全场值与 RMS 相互比较差值均为零。闭域 AIR-5 测试使用非均匀初始分密度和能量，包含二维、三维的 GG 与加权最小二乘，每组推进 10 个 1 ns 物理步。按控制体积分，质量、氮、氧、总能量相对初态的最大漂移为 CPU 8.04e−18 以内、GPU 7.67e−18 以内。单个组分与振动能量有物理源项。

[跨分区检查](../TestCases/cuda_nemo_transport.py)另外比较 CPU 单进程、GPU 单卡、同分区 CPU 和 HOST。143 条交叉比较有 137 条通过，6 条按分区差异单列。单卡与双卡直接对照时 12/13 项通过，最大场差约 5.81e−10。余下的 `multigrid` 配置各有三个后端对单进程 CPU 和 GPU 的两条记录。分区变化使粗层聚合改变，最大粗控制体由 5.45864e−6 变成 5.66435e−6。单卡与双卡的平动温度场差 9.950916387e−4，CPU 一、二进程独立复现同一个字段及相同量级的差异，两进程 CPU 与双卡场差为 4.71e−15。不要把这六条记录算作跨分区严格通过。

### Full-MG

[粗层延拓](../SU2_CFD/src/integration/CMultiGridIntegration.cpp)会借用 `Solution_Old` 保存修正量。下一次限制得到非法状态时，CPU 可能把修正量当成真实旧解。现在仅对 NEMO 流动方程用已经消费的粗层残差暂存真实旧解，处理完投影、交换、延拓后逐点恢复，含 halo。未新增常驻解向量。GPU 同步平动温度越界时的振动温度初猜，并在外步结束的细网格重新统计恢复点。

原版 CPU 还有一处独立的壁面投影下标问题，分支在本轮前已经修正。三维 AIR-5 应投影守恒量 5、6、7，旧投影会用 7、8、9，涉及两种能量。原版 CPU 在固定、自适应 CFL 两组各报告 207 个非物理点。隔离副本只修复上述两处后，与分支 CPU 默认全场及非计时历史完全相同，非物理点均为 0。`SU2_NEMO_MG_LEGACY_WALL=1` 只用于故障注入。

- GPU 5 的 14 组正常 Full-MG 对照全部通过，最大场差 9.05e−13。另两组故障注入通过恢复路径核对，末步 CPU/GPU 均为 193 或 195 个恢复点，最大场差 2.44e−10。这两组不作为物理算例。
- 三维 Euler 和 NS、固定及自适应 CFL 共四组，单进程细至粗 4,575 / 1,309 / 560 个节点，共 17 个外步。双卡实测见下节。

### 限制器

保持原版 `NEMO_LIMITER_REGULARIZATION=NO` 默认值。近乎常量的焓可达约 1.33e7 J/kg。一个 Barth–Jespersen 测点的正向邻点差 CPU 为 0，GPU 为 5.588e−9 J/kg，相差 3 个浮点间隔。相应投影约为 7.14e−7，原公式给出 0.000218 与 0.008027。原版六组均匀初场的系数仍会超出 1e−9。

开启 `NEMO_LIMITER_REGULARIZATION=YES` 后，[共享实现](../SU2_CFD/include/numerics/NEMO/NEMO_limiter_regularization.hpp)只在邻域差及投影同时足够小时将限制因子平滑过渡到 1。适用于 Venkatakrishnan、Barth–Jespersen、Nishikawa R3/R4/R5。12 组单卡对照通过，最大系数差 1.903e−10 以内。这个开关会改变部分局部解，细节及独立激波对照见[限制器报告](GPU_NEMO_Limiter.md)。必须对 CPU 与 GPU 同时开启。

### 双卡扩展与单卡综合验证

在物理 3、4 上对每种后端再运行 12 组正则化限制器和 4 组三维 Full-MG，同分区全部通过。MPI_DIRECT 与另外两种后端之间保存的场值、线性尺度 RMS、CL/CD 和线性步数的差值均为零。

| 同分区双卡对照 | HOST | MPI_DIRECT | NCCL | 最大场差 | 最大 RMS 差 |
|---|---:|---:|---:|---:|---:|
| 限制器 | 12/12 | 12/12 | 12/12 | 1.903e−10 | 1.278e−14 |
| 三维 Full-MG | 4/4 | 4/4 | 4/4 | 8.732e−13 | 8.740e−12 |

在 GPU 5 上执行原生综合回归，128 组 CPU/GPU 对照通过、5 项非法配置如预期拒绝。只有适用的 12 组空间限制器用例显式启用了正则化。与上表及基础测试有重叠，不能相加为独立配置数。

**单卡和双卡的 Full-MG 在第 17 步并不等价。** 两种分区的细网格都是 4,575 点，两个粗层从单进程 1,309 / 560 点变为双进程 1,310 / 574 点。Euler 的压力最大归一化差为固定 CFL 0.864%、自适应 CFL 0.828%。NS 的速度场差为 1.163%、1.173%，各有一个外步线性迭代数不同。CPU 一进程与两进程重现这些差异，仍需另做固定粗层或迭代至同一收敛标准的对照，才能判断最终解差异。附加交叉比较 176 项里，152 条通过，24 条分区差异全部来自这 4 组 Full-MG。12 组限制器均通过跨分区对照。

## P1　计算内核与性能

- 原生[热化学](../SU2_CFD/include/fluid/cuda/NEMOThermochemistry.cuh)和[源项雅可比](../SU2_CFD/src/solvers/nemo_jacobian.cuh)在每个状态共享反应平衡常数的数密度区间。温度指数为 (1,0) 或 (0,1) 时直接选择相应温度，其余仍使用原乘幂。保留原有控温平滑和表内插值。
- [隐式矩阵乘](../SU2_CFD/src/solvers/nemo_implicit.cuh)的每个线程负责一个标量行，相邻线程协同处理同一个块。单个分量的列顺序、边顺序以及远程列交换语义保持不变。
- [残差统计](../SU2_CFD/src/solvers/CNEMOGPU.cu)在本地拥有至少 8192 个节点时采用固定的两级归约，每方程至多 256 个局部和。合并顺序固定，最大值并列取最小局部点号。统计量与旧树的浮点舍入顺序可不同。

计时均从首步起只累加 `FlowIterTime(s)`，包含步内的装配、通信、求解和同步，排除网格、初始化、步外监控与输出。[隐式复现程序](../TestCases/cuda_nemo_implicit_scaling.py)使用 GPU 5、一个主机线程、100 × 50 × 40 节点、589,000 条边。三维非均匀 AIR-5、AUSM、固定 CFL 0.15、25 外步、FGMRES 每次 6 步、确定性归约。每组交替跑 3 次，取总时间中位数。

| 预条件器 | 基线总计 | 优化总计 | 每步基线 → 优化 | 加速 |
|---|---:|---:|---:|---:|
| Block Jacobi | 1.397357 s | 1.021966 s | 55.894 → 40.879 ms | 1.367× |
| Level LU-SGS | 2.114894 s | 1.749011 s | 84.596 → 69.960 ms | 1.209× |

每个版本和预条件器下三次末场文件 SHA-256 相同。版本间最大归一化场差 9.14e−15 以内，线性尺度 RMS 差小于 2e−16，单位体积相对残差对数差小于 9e−16。独立复跑脚本一轮，两个加速比分别为 1.374×、1.228×。另在 8,925 节点、3 步的 LU-SGS 上执行 Compute Sanitizer memcheck 和 initcheck，均为 0 个错误。检查范围限于该配置。

独立 Nsight Systems 采样中，Jacobi 配置每外步同名 kernel 的时间之和分别为矩阵乘 18.907 → 7.732 ms、残差统计 1.016 → 0.050 ms、对角块组装 12.903 → 11.608 ms、推进 4.860 → 3.486 ms。采样运行不计入上表。

百万与千万节点的 40 步显式算例分别从单卡 2.403、23.539 s 降至 2.093、20.561 s。优化后双卡采用 MPI_DIRECT，分别为 1.126、10.446 s，强扩展效率为 92.95%、98.41%。这两项只检查十个方程的残差历史。另用 21,525 节点 NS 算例推进 500 个物理步，每 50 步核对一次全场和守恒，场差小于 1.96e−14，积分相对漂移小于 1.37e−17。详见[数据、CPU 并发条件和脚本](GPU_NEMO_Scaling.md)。

## 三维黏性楔的网格与时间步敏感性

另取 [`control_3d_ns`](../TestCases/cuda_nemo_regression.py) 的 4,575 节点楔形网格，M=3.2，来流 49 kPa，T=3,100 K，Tv=2,550 K，等温壁 1,800 K。固定 1,000 步、AUSM 一阶、Green–Gauss、隐式 Euler、FGMRES + LU-SGS、上限 10、容差 1e−7。同一优化版可执行文件，CPU 和 GPU 5 各使用一个主机线程。按入口第一个 y 间距分组。加密两行仅改变 y 分布，各列从壁到外边界按相邻层厚度比 1.2、1.3 作等比拉伸，节点总数不变。表中残差下降量为首步到末步 `rms[Rho_0]` 的对数差，表示第一组分分密度残差。

| 入口第一层 / μm | CFL | CPU / GPU 末步非物理点 | CPU / GPU 下降量 | 最大场差 | 压力场差 |
|---:|---:|---:|---:|---:|---:|
| 1166.67 | 0.02 | 0 / 0 | 0.314 / 0.314 | 1.32e−14 | 6.33e−15 |
| 1166.67 | 0.08 | 11 / 11 | 0.492 / 0.492 | 9.04e−14 | 8.48e−15 |
| 1166.67 | 1.50 | 7 / 5 | 0.569 / 0.554 | 1.116 | 6.57e−2 |
| 71.34 | 1.50 | 0 / 0 | 2.415 / 2.415 | 7.67e−15 | 2.66e−15 |
| 15.50 | 1.50 | 0 / 0 | 2.850 / 2.850 | 3.65e−15 | 3.58e−15 |

均匀网格 CFL 1.5 的长程对照失败。最坏字段是振动电子能量，另有 287 个外步线性步数不同。优化前版本也出现偏离。减小 CFL 可以拉近两个后端，但 0.08 时双方仍有非物理点。固定 CFL 1.5 仅改变壁面附近间距即可消除本组末步非物理点，并明显改善残差下降。数据说明该工况对近壁分辨率和时间步敏感，非法状态恢复会影响后续轨迹。尚未隔离最早触发不同恢复分支的具体浮点指令，也未取得网格无关解。所有五组在第 1,000 步均未达到第一组分残差下降 3 个量级的目标。

## 复现

在源码根目录设置 `BIN`、`BASE` 为两版可执行文件绝对路径，`OUT` 指向新的测试目录。`A`、`B` 为两张物理卡的完整 GPU UUID，`PA`、`PB` 为对应 CUDA PCI 地址。以下为 Bash。本机选择物理卡 3、4，总线 `0000:84:00.0`、`0000:ac:00.0`。CPU 与 GPU 的配置、输出和日志分别写入独立子目录。

本机 MPICH 4.3.2 的 CUDA 设备映射用整数解析可见设备列表，直接使用两个 UUID 曾导致 MPI_DIRECT 初始化失败。专用[启动器](../TestCases/cuda_nemo_mpich.py)先按 `PCI_BUS_ID` 顺序将两个序号对应的完整 UUID 与请求逐一核对，匹配后按数字列表启动 mpiexec，CPU 参考隐藏所有设备。环境中需有对应的 `mpiexec`、库和 Python NumPy。可直接处理 UUID 的其他实现用其本身的 `mpiexec`。只在已核实序号映射的本机使用下列 3、4。

```bash
export SU2_MPICH_ORDINALS=3,4
launcher="$PWD/TestCases/cuda_nemo_mpich.py"
core=()
for name in flux_roe three_dimensional periodic_muscl periodic_implicit_viscous air7 second_order \
            second_order_ls dual_time closed_ns_gg_2d closed_ns_wls_2d closed_ns_gg_3d closed_ns_wls_3d multigrid
do
  core+=(--case "$name")
done
matrix() {
  local folder="$1" mode
  shift
  python3 TestCases/cuda_nemo_regression.py --binary "$BIN" --device "$A" --pci "$PA" \
    --out "$folder/single" "$@" || return 1
  for mode in HOST MPI_DIRECT NCCL
  do
    python3 TestCases/cuda_nemo_regression.py --binary "$BIN" --device "$A,$B" --pci "$PA,$PB" \
      --mpiexec "$launcher" --transport "$mode" --out "$folder/$mode" "$@" || return 1
  done
  python3 TestCases/cuda_nemo_transport.py "$folder"
}
matrix "$OUT/core" "${core[@]}"
```

使用同一组双卡，按以下方式复现限制器及三维 Full-MG。同分区 CPU 是主要参考。实测中的额外单卡对照用 GPU 5，复现时可在单卡命令单独指定该卡的 UUID 和 PCI 地址。

```bash
extra=(--spatial --regularize-limiters --parity)
for name in venkatakrishnan barth_jespersen nishikawa_r3 nishikawa_r4 nishikawa_r5 three_dimensional
do
  extra+=(--case "limiter_$name" --case "pulse_limiter_$name")
done
for name in euler_fixed euler_adapt ns_fixed ns_adapt
do
  extra+=(--case "fmg_2l_3d_$name")
done
matrix "$OUT/extra" "${extra[@]}"
```

以下 `C`、`PC` 表示单独用于综合测试和隐式性能测试的物理卡 UUID 与 PCI 地址，本机使用 GPU 5、`0000:d4:00.0`。去掉 `--regularize-limiters` 即可测试原版系数。比较两种算法可用[专用脚本](../TestCases/cuda_nemo_limiter_regularization.py)。

```bash
CUDA_VISIBLE_DEVICES="$C" python3 TestCases/cuda_nemo_regression.py --binary "$BIN" \
  --pci "$PC" --out "$OUT/combined" --spatial --regularize-limiters --parity
CUDA_VISIBLE_DEVICES="$C" python3 TestCases/cuda_nemo_implicit_scaling.py --baseline "$BASE" \
  --binary "$BIN" --pci "$PC" --out "$OUT/krylov" --repeats 3
```
