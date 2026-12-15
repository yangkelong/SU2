# SU2 GPU 功能覆盖与限制

**核对日期** 2026-12-15 · **分支** `feature/gpu` · **求解器提交** `970b2bcd51` · **SU2 版本** 8.6.0

本文适用于 `SU2_CFD` 的双精度 CUDA 驻留求解路径，要求同时设置 `ENABLE_CUDA= YES` 和 `CUDA_FLOW= YES`。适用范围为单区、二维或三维固定网格、直接求解。构建命令、配置示例和性能复现步骤见 [GPU 技术方案](GPU.md)。

**选型要点**　可压缩 Euler、层流、SA 和 SST 支持单机多卡、隐式推进与二阶 MUSCL。定常和非定常均可使用多对匹配周期面及迎风二阶重构，具体格式见第 4 节。不可压缩 Euler 和被动组分输运仅支持单卡定常显式求解。

| 状态 | 含义 |
| --- | --- |
| ✅ 支持 | 当前 GPU 路径已实现，仍需满足对应模型和配置条件 |
| ⚠️ 受限 | 仅部分选项或组合可用，限制见同一行或相关章节 |
| ❌ 未支持 | 当前全流程 GPU 路径未覆盖，不代表 SU2 的 CPU 路径也缺少该功能 |
| ❓ 未验证 | 缺少对应规模、网格或配置的回归证据，不能据此判断一定可用或不可用 |
| — 不适用 | 该项对相应物理模型没有意义，例如无黏流的无滑移热壁面 |

## 1. 物理模型与适用组合

| 模型 | 空间离散 | 推进方式 | 非定常 | 多卡 | 主要条件 |
| --- | --- | --- | --- | :---: | --- |
| [可压缩 Euler](../QuickStart/euler_box_cuda.cfg) | 六种迎风、两种中心格式 | ✅ 显式、隐式 | ✅ 直接、双时间步 | ✅ | 标准空气或理想气体 |
| [可压缩 NS 层流](../QuickStart/navier_stokes_box_cuda.cfg) | 六种迎风、两种中心格式 | ✅ 显式、隐式 | ✅ 直接、双时间步 | ✅ | 常黏度或 Sutherland，常 Prandtl 数 |
| [RANS-SA](../QuickStart/rans_sa_box_cuda.cfg) | 流动和湍流可分别启用二阶 | ✅ 显式、隐式 | ⚠️ 仅双时间步 | ✅ | 标准 SA，`SA_OPTIONS= NONE` |
| [RANS-SST](../QuickStart/rans_sst_box_cuda.cfg) | 流动和湍流可分别启用二阶 | ✅ 显式、隐式 | ⚠️ 仅双时间步 | ✅ | `V1994m` 或 `V2003m`，无附加修正 |
| [不可压缩 Euler](../QuickStart/inc_euler_box_cuda.cfg) | 一阶 FDS | ⚠️ 仅显式 | ❌ | ❌ | 常密度、人工可压缩法、关闭能量方程 |
| [无反应被动组分](../QuickStart/species_box_cuda.cfg) | 组分一阶标量迎风 | ⚠️ 仅显式 | ❌ | ❌ | 仅与可压缩层流组合。输运 1～8 个质量分数，常扩散率，不裁剪，不反馈流体物性 |

可压缩流使用 `STANDARD_AIR` 或 `IDEAL_GAS`。黏性流的梯度采用 Green–Gauss 或加权最小二乘，`VISCOSITY_MODEL` 可选 `CONSTANT_VISCOSITY` 或 `SUTHERLAND`，导热模型要求 `CONSTANT_PRANDTL`。RANS 的流动、湍流方程必须同时显式或同时隐式，湍流对流格式为 `SCALAR_UPWIND`。

**❌ 未支持的物理模型**

- 不可压缩 NS 和 RANS、真实气体、热化学非平衡 NEMO、多相流。
- 转捩、LES、DES、DDES、IDDES、壁面函数。
- RANS 与组分联算、共轭传热、辐射、流固耦合、伴随和自动微分。
- 化学反应流暂缓开发。现有组分方程只描述被动输运。

## 2. 空间离散与通量计算

采用顶点中心有限体积法。判断一个选项是否属于通量格式时，可以看它负责计算梯度、求界面通量，还是修正重构状态、耗散或时间推进。

```text
节点流场
├─ 一阶对流路径    节点左右状态 → 对流通量
├─ 二阶对流路径    节点梯度 → 限制器（可选）→ MUSCL 左右状态 → 对流通量
└─ 黏性路径        速度、温度等变量的梯度 → 黏性通量

选定的对流通量和适用的黏性通量共同参与残差组装。
```

### 梯度与重构

| 方法 | 状态 | 在求解中的作用 |
| --- | :---: | --- |
| Green–Gauss | ✅ | 根据控制体表面积分计算梯度，用于二阶重构和黏性项 |
| 最小二乘 Least Squares | ⚠️ | 仅 `NUM_METHOD_GRAD_RECON= LEAST_SQUARES`，用于 MUSCL 重构 |
| 加权最小二乘 Weighted Least Squares | ✅ | 常规梯度和重构梯度均可选 `WEIGHTED_LEAST_SQUARES` |
| MUSCL 二阶重构 | ⚠️ | 可压缩迎风格式、SA 和 SST 可用，含匹配周期面。不可压缩和组分方程仍为一阶 |
| 边方向修正黏性梯度 | ✅ | 用于计算牛顿黏性应力和傅里叶热传导 |

`NUM_METHOD_GRAD` 和 `NUM_METHOD_GRAD_RECON` 分别涉及常规梯度和重构梯度。两者可以分别设置，例如常规梯度用 Green–Gauss，MUSCL 重构用加权最小二乘。一阶无黏 Roe 直接使用节点状态，不依赖 MUSCL 梯度。即使对流项只用一阶，黏性通量仍需要梯度。

### MUSCL 限制器

流动方程（`SLOPE_LIMITER_FLOW`）和 SA、SST（`SLOPE_LIMITER_TURB`）均支持下列选项。

| 选项 | 支持 | 说明 |
| --- | :---: | --- |
| `NONE` | ✅ | 不使用斜率限制器 |
| `VENKATAKRISHNAN` | ✅ | 按参考单元长度和 `VENKAT_LIMITER_COEFF` 平滑 |
| `VENKATAKRISHNAN_WANG` | ✅ | 采用每个变量的全域极差，多卡在设备间归约 |
| `BARTH_JESPERSEN` | ⚠️ | 使用机器精度平滑参数。SST 搭配 Green–Gauss 的敏感性测试有超差，见第 6 节 |
| `NISHIKAWA_R3`、`NISHIKAWA_R4`、`NISHIKAWA_R5` | ✅ | 三种不同的平滑限制函数 |
| `VAN_ALBADA_EDGE` | ✅ | 在边上对投影增量和左右差值进行限制 |
| `SHARP_EDGES` | ✅ | 靠近检测到的尖边时逐渐退回一阶 |
| `WALL_DISTANCE` | ✅ | 靠近壁面时逐渐退回一阶，需有对应壁面 |

`MUSCL_FLOW` 与 `MUSCL_TURB` 独立开关，两个方程可以使用不同的限制器。中心格式不做流动 MUSCL。流动和湍流方程均不支持 MUSCL 重构渐增。

⚠️ `LIMITER_ITER` 按从 0 开始的内迭代编号判断。超过该值后，流动方程沿用最后一次节点限制系数，流动的 Van Albada 仍按边计算。SA、SST 的输运变量转为不带限制的重构。双时间步进入下一个物理步时重新按内迭代编号判断。

`WALL_DISTANCE` 对 Euler 使用滑移壁距离，对层流和 RANS 使用黏性壁距离。只有远场或对称面时，SU2 的壁距为零，该选项会使重构退回一阶。`SHARP_EDGES` 使用初始化时检测到的尖边距离，两种距离修正均受 `ADJ_SHARP_LIMITER_COEFF` 控制。

### 对流数值通量

下表中的方法直接决定如何离散对流项，主要由 `CONV_NUM_METHOD_FLOW` 选择。

| 方法 | 状态 | 类型 |
| --- | :---: | --- |
| Roe | ✅ | 可压缩流的近似黎曼求解器 |
| FDS | ⚠️ | 当前用于不可压缩 Euler 的通量差分分裂 |
| [JST、JST-KE](../SU2_CFD/src/solvers/su2_jst.cuh) | ✅ | `JST`、`JST_KE`。支持匹配周期面，中心格式不使用流动 MUSCL |
| [HLLC](../SU2_CFD/src/solvers/su2_hllc.cuh) | ✅ | `HLLC`，含左右星区解析 Jacobian |
| [AUSM、AUSM+up](../SU2_CFD/src/solvers/su2_ausm.cuh) | ⚠️ | `AUSM`、`AUSMPLUSUP`。后者要求正参考马赫数，隐式只支持默认近似 Jacobian |
| [Steger–Warming、改进型 Steger–Warming](../SU2_CFD/src/solvers/su2_sw.cuh) | ✅ | `SW`、`MSW` 均支持显式、隐式及匹配周期面 |

上述八种可压缩格式适用于 Euler、层流、SA 和 SST，支持单机单卡与多卡、显式和隐式 Euler。被动组分算例的流动通量仍限定为 `ROE`。`AUSMPLUSUP2`、`JST_MAT` 和 `USE_ACCURATE_FLUX_JACOBIANS= YES` 的隐式 AUSM+up 未覆盖。

### 低马赫数处理与耗散控制

| 选项 | 状态 | 作用位置 |
| --- | :---: | --- |
| `LOW_MACH_PREC` | ✅ | 可压缩 Euler、NS、SA、SST 的隐式伪时间项。迎风和中心格式均可用 |
| `LOW_MACH_CORR` | ✅ | 同上四类流动的六种迎风格式，要求 `MUSCL_FLOW= YES`。在重构后修正速度并更新焓，支持显式、隐式 |
| `ROE_LOW_DISSIPATION` | ✅ | NS、SA、SST 的 Roe 通量。`NONE`、`FD`、`NTS`、`FD_DUCROS`、`NTS_DUCROS`，支持显式、隐式 |

三项可独立启用，也可按[低马赫数 SST 箱体](../QuickStart/rans_sst_low_mach_cuda.cfg)组合使用。单卡和多卡均在 [GPU](../SU2_CFD/src/solvers/su2_low_mach.cuh) 计算。`LOW_MACH_PREC` 与线性求解的 Jacobi 预条件器可同时使用。`ROE_DISSIPATION` 输出节点混合函数。FD 需要黏性壁距，没有黏性壁且壁距为零时保留标准 Roe 耗散。

❌ 独立通量 `TURKEL_PREC`、`L2ROE`、`LMROE`，高阶 DG 和混合 RANS/LES 模型仍未覆盖。

## 3. 时间推进与隐式求解

| 功能 | 状态 | 适用条件 |
| --- | :---: | --- |
| 定常推进、局部时间步 | ✅ | 固定迎角，支持固定或自适应 CFL，`CFL_ADAPT= YES` 启用自适应，`MGLEVEL= 0` |
| 显式 Euler | ✅ | 适用模型见第 1 节 |
| 隐式 Euler | ⚠️ | 可压缩 Euler、层流、SA、SST。普通或重启 FGMRES，块 Jacobi 或 ILU(0) |
| 直接物理时间推进 | ⚠️ | `TIME_STEPPING` 仅用于可压缩 Euler 和层流 |
| 双时间步 BDF1、BDF2 | ⚠️ | 可压缩 Euler、层流、SA、SST。见[非定常 SST 示例](../QuickStart/rans_sst_unsteady_cuda.cfg) |
| 非定常重启、按 CFL 调整物理时间步 | ❌ | 非定常须指定正的 `TIME_STEP` 和 `UNST_CFL_NUMBER= 0` |
| Runge–Kutta、多重网格 | ❌ | 当前 GPU 路径只提供上述 Euler 推进组合 |

隐式求解在 GPU 上完成残差与 Jacobian 组装、块 Jacobi 或 ILU(0) 预条件、FGMRES 正交化与再正交化、收敛判断和增量更新。RANS 分别求解流动系统与湍流系统。普通 FGMRES 的线性迭代上限为 1～1000。`RESTARTED_FGMRES` 的有效窗口为 1～1000，总迭代上限为 65535。`LINEAR_SOLVER_PREC= ILU` 只允许零填充。多卡采用分区块 Jacobi，各卡对本地子矩阵作 ILU(0)，全局矩阵乘法保留跨区耦合。详见[配置说明](GPU.md#自适应-cfl-和重启-fgmres)。

```ini
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= JACOBI
LINEAR_SOLVER_ITER= 8
```

RANS 还需设置 `TIME_DISCRE_TURB= EULER_IMPLICIT`。全流程 GPU 路径尚未支持带填充的 ILU、全局跨分区 ILU、LU-SGS、BiCGSTAB、AMG、Newton–Krylov 或混合精度。仅开启 `ENABLE_CUDA` 并关闭 `CUDA_FLOW` 时，使用 CPU 组装、GPU 加速线性求解的兼容路径，该路径已单独验证 ILU。

## 4. 物理边界

| 边界 | 可压缩 Euler | 可压缩层流、SA、SST | 配置与限制 |
| --- | :---: | :---: | --- |
| 远场 | ✅ | ✅ | `MARKER_FAR` |
| 对称面 | ✅ | ✅ | `MARKER_SYM`，投影法向动量、残差和隐式矩阵行，修正流动与湍流梯度，不计壁面载荷 |
| 滑移壁 | ✅ | ✅ | `MARKER_EULER`，与对称面共用流动约束，可监测压力载荷，无壁面摩擦力 |
| 总状态入口 | ✅ | ✅ | `MARKER_INLET` 配合 `TOTAL_CONDITIONS`，给定总温、总压和方向 |
| MASS_FLOW 入口 | ✅ | ✅ | 输入密度、速度大小和方向。总质量流率还取决于入口面积与法向速度 |
| 静压出口 | ✅ | ✅ | `MARKER_OUTLET`，局部超声速时使用内部状态 |
| 超声速进出口 | ✅ | ✅ | `MARKER_SUPERSONIC_INLET`、`MARKER_SUPERSONIC_OUTLET` |
| 无滑移绝热壁、指定热流壁 | — | ✅ | `MARKER_HEATFLUX`，零热流为绝热，支持给定积分热量 |
| 等温壁、对流换热壁 | — | ✅ | `MARKER_ISOTHERMAL`、`MARKER_HEATTRANSFER` |
| 平移、旋转周期面 | ⚠️ | ⚠️ | `MARKER_PERIODIC`，允许多对匹配面，支持一阶及二阶 |

- **不可压缩 Euler** 支持远场、滑移壁和对称面。**被动组分** 支持远场及零组分通量的黏性壁面。两者均不支持表中的进出口和周期面。
- **无滑移壁面** 要求壁面光滑、静止且热条件已知。可以和对称面组合。配置见[黏性通道](../QuickStart/navier_stokes_channel_cuda.cfg)。
- **❌ 未支持的边界** 包括运动壁、粗糙壁、壁面函数、入口剖面文件、非反射边界、Giles 边界、混合平面和滑移网格接口。

### 周期边界的组合限制

✅ 二维和三维、单卡和跨卡、显式和隐式都支持平移与旋转周期。每个点必须与另一侧的点一一配对，且变换后的坐标相符。求解器合并两侧残差和控制体积，隐式推进还会变换并合并 Jacobian 对角块、求解主动侧和同步被动侧。黏性流和 RANS 同时处理梯度与湍流变量。

- ✅ 六种迎风通量均可启用流动 MUSCL，JST 和 JST-KE 使用中心格式。匹配面支持定常和固定物理步长的非定常推进，RANS 非定常仅支持双时间步。
- ❌ 暂不支持非匹配网格、指定流向压降或总流量，也不能在周期面监测气动力。
- 旋转周期描述固定网格中两侧的坐标和物理量变换。旋转参考系、转子运动和旋转机械耦合仍未覆盖。

## 5. 网格、并行与数据驻留

| 能力 | 状态 | 说明 |
| --- | :---: | --- |
| 固定非结构网格 | ✅ | 二维、三维，32 位索引。已验证二维翼型、三维箱体和扇形网格 |
| 复杂混合单元组合 | ❓ | 尚未对各类单元及其组合进行系统验收 |
| 单机多卡 | ⚠️ | 单进程管理多张 GPU，已验证 1、2、4 卡。仅可压缩 Euler、层流、SA、SST |
| 图分区与 Halo 交换 | ✅ | 按需保留一至两层邻点，异步通信与内部行计算重叠。硬件允许时启用 P2P |
| 分布式 FGMRES | ✅ | 基向量留在所属 GPU，矩阵乘法交换首层方向向量，跨卡归约点积和范数 |
| 更多卡数 | ❓ | `SU2_CUDA_GPUS` 接受 1～64，还受可见设备数和节点数限制。参数上限不代表实测规模 |
| 多机多卡、CUDA-aware MPI、NCCL 集合通信、动态负载均衡 | ❌ | 当前不能通过增加 MPI 进程数启用多卡 |
| 动网格、网格变形、六自由度、重叠网格、多区、AMR、轴对称 | ❌ | 适用范围限于静止单区网格 |

默认 `SU2_CUDA_PARTITION=GRAPH`。[图分区器](../SU2_CFD/src/solvers/su2_graph_partition.hpp)比较候选划分与原始编号连续划分，优先减少首层交换节点数，随后比较切边数。没有改善时保留原划分。可设置 `SU2_CUDA_PARTITION=LINEAR` 固定原划分。实际设备顺序由 `CUDA_VISIBLE_DEVICES` 指定。

| 求解阶段 | 执行位置 |
| --- | --- |
| 解析配置、读取网格、几何预处理、初始壁面距离、分区、初值建立 | CPU |
| 原始变量、梯度、限制器、重构、对流和黏性通量、边界处理、湍流源项 | GPU |
| 时间步、残差、Jacobian、隐式求解、流场更新、气动力与力矩归约 | GPU |
| [跨卡交换](../SU2_CFD/src/solvers/su2_partition.cuh) | CPU 调度，GPU 打包和解包，实际传输路径取决于硬件与 CUDA 运行时 |
| 外层收敛监控与文件写入 | CPU。定常按输出需求下载全场，非定常每个物理步结束时回传一次全场 |

## 6. 验证与性能记录

求解器 `970b2bcd51` 在单卡、双卡和四卡上各通过 225 项 CPU/GPU 数值对照，共 675 组。另对每种卡数执行 3 项非法配置检查。四卡 Compute Sanitizer 在自适应 SST ILU、跨窗口长迭代、双周期 JST-KE、扇区旋转加轴向平移的 MSW 二阶 SST 和 Sutherland 进出口 5 个算例中均报告 0 个内存错误。

| 专项回归 | 每种卡数的通过数 | 验证内容 |
| --- | ---: | --- |
| [隐式求解与自适应 CFL](../TestCases/cuda_implicit_regression.py) | 39 | 37 次线性迭代、多个重启窗口、提前收敛、局部 CFL 和分区 ILU(0) |
| [Sutherland 变黏度](../TestCases/cuda_sutherland_regression.py) | 22 | 二维与三维、等温和热流壁面、进出口、SA/SST 及低耗散 |
| [中心格式与 MSW 周期面](../TestCases/cuda_center_periodic_regression.py) | 72 | 平移、二维和三维旋转，显式和隐式 |
| [多对周期与非定常](../TestCases/cuda_multi_periodic_regression.py) | 92 | 双向平移、旋转加平移交线、BDF1/BDF2、Euler 与 NS 直接时间推进 |

历史与场量采用相对容差 `1e-8`、绝对容差 `1e-12`，对数 RMS 先转回线性值。ILU(0) 比较满足线性阈值后的物理量，分区着色可能改变内迭代数。仅 Sutherland 专项的 NTS 和 NTS_DUCROS 诊断列 `Roe_Dissipation` 使用绝对容差 `1e-7`。近均匀远场中，CPU 入口马赫数变动一个浮点末位就能使该列变动约 `5e-8`。守恒量、气动力和其他场量的容差不变。

[联合算例](../QuickStart/rans_sst_implicit_cuda.cfg)也已在 1、2、4 卡与 CPU 对照。自适应重启求解的计时见[技术方案](GPU.md#自适应隐式迭代计时)。以下为先前版本的独立回归记录。

[低马赫数、耗散及对称面回归](../TestCases/cuda_low_mach_regression.py) 在 1、2、4 卡各通过 90 项，共 270 组 CPU/GPU 对照。检查逐步残差、气动力和重启场，每种卡数另对照 13 组节点耗散场，并检查箱体对称面上的法向动量。覆盖斜对称面、滑移壁压力载荷、平移和旋转周期面、SST 双时间步。四卡 Compute Sanitizer 检查 7 组工况，均报告 0 个内存错误。

额外低马赫数对照使用 NS、SA、SST 三维箱体，分别设置马赫数 0.05、0.01 和 0.001。同时开启预处理、重构修正、`FD_DUCROS` 和对称面，采用加权最小二乘、固定 CFL 0.02、FGMRES 最多 32 步。1、2、4 卡共 27 组通过 8 步数值对照。短程测试不能证明长期收敛性。

⚠️ 马赫数 0.08、零侧滑角的三维 Euler 箱体开启 `LOW_MACH_PREC` 后，`LINEAR_SOLVER_ITER= 6` 的两组额外试验逐步对照超差。同一算例仅改变 CPU 线程数，密度最大绝对差也可达 8.94×10⁻⁶。上限提高到 32 后，CPU 线程间差异降至 2.25×10⁻¹¹ 以内，三种卡数都通过原容差。此设置用于该箱体，其他算例请根据线性残差判断。

CPU 与 GPU 同步修正了层流 FD 所需的壁距计算，以及 `FD_DUCROS` 对近似均匀流舍入误差的响应。对显式 NS、SA、SST 箱体的来流马赫数施加一个浮点间隔的扰动，Green–Gauss 下密度最大绝对差从约 1.49×10⁻⁵ 降至 1.12×10⁻¹⁵ 以内。

[通量和梯度回归](../TestCases/cuda_flux_regression.py) 在 1、2、4 卡各通过 181 项，共 543 组 CPU/GPU 对照。检查逐步历史量和重启文件，覆盖二维翼型、三维箱体、超声速进出口、黏性通道、旋转周期 SST 及非定常 SST。相对容差为 `1e-8`，绝对容差为 `1e-12`，RMS 残差先从对数还原。

[限制器专项回归](../TestCases/cuda_limiter_regression.py) 在 1、2、4 卡各通过 66 项，共 198 组 CPU/GPU 对照，沿用上述容差。覆盖全部 10 个配置值、混用不同限制器、`LIMITER_ITER`、双时间步、平移和旋转周期面。四卡 Compute Sanitizer 检查了 6 组限制器工况，均报告 0 个内存错误。

⚠️ 另做的 12 步敏感性对照中，13 × 9 × 7 三维隐式 SST 箱体在流动和湍流均选 `BARTH_JESPERSEN`、两个 κ 均为 0.25 时，`GREEN_GAUSS` 重构配 HLLC 或 Roe 在 1、2、4 卡共 6 组超出上述容差。z 向动量最大绝对差分别为 1.70×10⁻⁹ 和 4.18×10⁻¹⁰。相同 HLLC 工况仅更改 CPU 线程数也观察到 3.22×10⁻⁹ 的差异。需要严格逐步对照时，建议设 `NUM_METHOD_GRAD_RECON= WEIGHTED_LEAST_SQUARES`，两种通量的 6 组对照均通过。

大规模计时使用箱体常规边界，周期面的正确性另用小网格验证。

- [基础回归](../TestCases/cuda_flow_regression.py)通过 24 项检查。CUDA 单元测试通过 1,757 项断言。
- [扩展回归](../TestCases/cuda_extended_regression.py)在 1、2、4 卡通过，比较 CPU 与 GPU 的逐步历史量和重启场。覆盖二维、三维旋转周期以及黏性和湍流平移周期。
- 四卡 Compute Sanitizer 内存检查覆盖 JST Euler、MSW 二阶 SST 和 HLLC 三维旋转周期 SST，各报告 0 个错误。

### 新增通量的百万节点迭代计时

2026-12-15，提交 `e2ceca116d`。三维 Euler 箱体使用 125 × 100 × 80 个节点、969,804 个六面体。固定 CFL 为 3，隐式 FGMRES/Jacobi 最多 8 次线性迭代。每组在共享主机上运行一次，累加全部 20 步的 `FlowIterTime(s)`，包含首步及跨卡同步，排除网格初始化、预处理和输出。

CPU 使用 Xeon Gold 6530 的 8 个物理核（32～39）。GPU 为 RTX 6000D，依次选用 5、4、3、2 号卡。分区策略为 `GRAPH`，实际双卡沿用连续编号，四卡采用图分区。表内时间单位为秒。加速比按同一行 CPU 时间除以 GPU 时间计算，并行效率为单卡时间除以卡数与多卡时间的乘积。

| 方案 | CPU 8 核 | 单卡 | 双卡 | 四卡 | 1 / 2 / 4 卡加速比 | 双卡效率 | 四卡效率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HLLC + MUSCL + WLS | 12.1608 | 0.7278 | 0.4073 | 0.2923 | 16.71× / 29.85× / 41.61× | 89.33% | 62.25% |
| JST | 10.0685 | 0.6084 | 0.3598 | 0.1815 | 16.55× / 27.98× / 55.47× | 84.54% | 83.80% |

[计时脚本](../TestCases/cuda_scaling.py) 同时核对每步残差、载荷及线性求解历史。两行采用不同离散格式，仅分别比较各自的 CPU 与 GPU 耗时。固定步数的结果不能推断达到相同误差所需时间。

### 既有 Roe 百万及千万节点强扩展结果

CPU 为 Xeon Gold 6530 的 8 个物理核，GPU 为 RTX 6000D。两组网格分别有 1,000,000 和 10,000,000 个节点，对应 969,804 和 9,860,649 个六面体。均用定常隐式 FGMRES/Jacobi，每次线性求解最多 8 步。

[计时脚本](../TestCases/cuda_scaling.py)累加完整 20 步的 `FlowIterTime(s)`，保留首步和跨卡同步，排除初始化、网格分区、初始上传、外层监控及文件输出。表中耗时单位为秒。相对 CPU 加速比为 `T_CPU / T_n`，并行效率为 `T_1 / (n × T_n)`，其中 `T_1` 是单卡耗时。

| 算例 | 节点 | CPU 8 核 | 单卡 | 双卡 | 四卡 | 相对 CPU 加速比（1 / 2 / 4 卡） | 双卡效率 | 四卡效率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 一阶 Euler | 1,000,000 | 8.4341 | 0.6218 | 0.3163 | 0.1705 | 13.56× / 26.66× / 49.48× | 98.3% | 91.2% |
| 一阶 Euler | 10,000,000 | 89.5735 | 6.4316 | 3.4849 | 1.6618 | 13.93× / 25.70× / 53.90× | 92.3% | 96.8% |
| 二阶 MUSCL SST | 1,000,000 | 11.4688 | 0.8035 | 0.4326 | 0.2489 | 14.27× / 26.51× / 46.09× | 92.9% | 80.7% |
| 二阶 MUSCL SST | 10,000,000 | 142.8494 | 7.8411 | 4.0246 | 2.0954 | 18.22× / 35.49× / 68.17× | 97.4% | 93.6% |

多卡计时版本为 `43457f3a57`，周期边界集成版本 `190e8d7088` 另行通过回归。主机共享，第四张卡跨 NUMA，每组取一次有效运行。四卡下图分区减少了切边和首层交换点，但百万节点对照中未观察到相对旧版的四卡耗时改善。表中加速比衡量的是相对 CPU 的收益。

## 7. 后续开发建议

以下为建议优先级，尚未纳入当前支持范围。

| 优先级 | 建议工作 |
| --- | --- |
| P0 | 入口剖面文件、二阶光滑解收敛阶验证 |
| P1 | 带填充 ILU、LU-SGS 与多重网格，不可压缩黏性流和 RANS，动网格、旋转参考系、双时间步重启 |
| P2 | 重叠网格、多机多卡、转捩与高保真湍流模拟 |

核对具体配置时，可查阅 [求解器与时间推进检查](../Common/src/CConfig.cpp)、[物理模型与边界检查](../SU2_CFD/src/solvers/CEulerGPU.cpp) 和 [GPU 迭代实现](../SU2_CFD/src/solvers/CEulerGPU.cu)。
