# SU2 GPU 功能覆盖与限制

**核对日期** 2026-12-15 · **分支** `feature/gpu` · **求解器提交** `085205f3ca` · **SU2 版本** 8.6.0

2026-12-27 补充　`gpu-oset` 的静态重叠网格支持见 [重叠网格与 W2 回归](GPU_Overset.md)。

本文适用于 `SU2_CFD` 的双精度 CUDA 驻留求解路径，要求同时设置 `ENABLE_CUDA= YES` 和 `CUDA_FLOW= YES`。适用范围为单区、二维或三维固定网格、直接求解。构建命令、配置示例和性能复现步骤见 [GPU 技术方案](GPU.md)。

**选型要点**　可压缩 Euler、层流、SA 和 SST 支持单机多卡、隐式推进与二阶 MUSCL。定常和非定常均可使用多对匹配周期面及迎风二阶重构，适用格式见第 10 节。不可压缩 Euler 和被动组分输运仅支持单卡定常显式求解。

**版本说明**　新增回归见第 14 节。先前版本的计时按原始配置和提交号保留。

| 状态 | 含义 |
| --- | --- |
| ✅ 支持 | 当前 GPU 路径已实现，仍需满足对应模型和配置条件 |
| ⚠️ 受限 | 仅部分组合可用。具体范围见表内说明 |
| ❌ 未支持 | 当前全流程 GPU 路径未覆盖，不代表 SU2 的 CPU 路径也缺少该功能 |
| ❓ 未验证 | 缺少对应规模、网格或配置的回归证据，不能据此判断一定可用或不可用 |
| — 不适用 | 该项对相应物理模型没有意义，例如无黏流的无滑移热壁面 |

- **物理与离散**　[1. 物理模型与适用组合](#1-物理模型与适用组合) · [2. 空间离散方法](#2-空间离散方法) · [3. 梯度计算方法](#3-梯度计算方法) · [4. MUSCL 二阶重构与限制器](#4-muscl-二阶重构与限制器)
- **通量与推进**　[5. 对流数值通量](#5-对流数值通量) · [6. 低马赫数处理与耗散控制](#6-低马赫数处理与耗散控制) · [7. 时间推进](#7-时间推进) · [8. 隐式线性求解器](#8-隐式线性求解器)
- **边界与并行**　[9. 物理边界条件](#9-物理边界条件) · [10. 周期边界专项](#10-周期边界专项) · [11. 网格及运动能力](#11-网格及运动能力) · [12. 多 GPU 并行能力](#12-多-gpu-并行能力)
- **执行与验证**　[13. CPU 与 GPU 计算分工](#13-cpu-与-gpu-计算分工) · [14. 数值正确性验证](#14-数值正确性验证) · [15. 性能测试与并行效率](#15-性能测试与并行效率) · [16. 后续开发计划](#16-后续开发计划)

## 1. 物理模型与适用组合

下表中的 NS 指可压缩 Navier–Stokes 层流。SA 和 SST 指可压缩 RANS 的两种湍流模型。后文的“被动组分”描述组分方程，载流相仍按 NS 计算。

| 模型 | 状态 | 空间离散 | 推进方式 | 非定常 | 多卡 | 主要条件 |
| --- | :---: | --- | --- | --- | :---: | --- |
| [可压缩 Euler](../QuickStart/euler_box_cuda.cfg) | ✅ | 六种迎风、两种中心格式 | ✅ 显式、隐式 | ✅ 直接、双时间步 | ✅ | 标准空气或理想气体 |
| [可压缩 NS 层流](../QuickStart/navier_stokes_box_cuda.cfg) | ✅ | 六种迎风、两种中心格式 | ✅ 显式、隐式 | ✅ 直接、双时间步 | ✅ | 常黏度或 Sutherland，均要求常 Prandtl 数 |
| [RANS-SA](../QuickStart/rans_sa_box_cuda.cfg) | ✅ | 流动和湍流可分别启用二阶 | ✅ 显式、隐式 | ⚠️ 仅双时间步 | ✅ | 标准 SA，`SA_OPTIONS= NONE` |
| [RANS-SST](../QuickStart/rans_sst_box_cuda.cfg) | ✅ | 流动和湍流可分别启用二阶 | ✅ 显式、隐式 | ⚠️ 仅双时间步 | ✅ | `V1994m` 或 `V2003m`，无附加修正 |
| [不可压缩 Euler](../QuickStart/inc_euler_box_cuda.cfg) | ⚠️ | 一阶 FDS | ⚠️ 仅显式 | ❌ | ❌ | 常密度、人工可压缩法、关闭能量方程 |
| [无反应被动组分](../QuickStart/species_box_cuda.cfg) | ⚠️ | 组分一阶标量迎风 | ⚠️ 仅显式 | ❌ | ❌ | 仅与可压缩层流组合。输运 1～8 个质量分数，常扩散率，不裁剪，不反馈流体物性 |

可压缩流使用 `STANDARD_AIR` 或 `IDEAL_GAS`。黏性流的梯度采用 Green–Gauss 或加权最小二乘，黏度模型可用 `CONSTANT_VISCOSITY` 或 `SUTHERLAND`，导热模型为 `CONSTANT_PRANDTL`。RANS 的流动、湍流方程必须同时显式或同时隐式，湍流对流格式为 `SCALAR_UPWIND`。

### 物性与模型选项

| 功能 | 状态 | 适用条件 |
| --- | :---: | --- |
| 标准空气 | ✅ | `FLUID_MODEL= STANDARD_AIR` |
| 理想气体 | ✅ | `FLUID_MODEL= IDEAL_GAS` |
| 常黏度 | ✅ | `VISCOSITY_MODEL= CONSTANT_VISCOSITY` |
| Sutherland 变黏度 | ✅ | `VISCOSITY_MODEL= SUTHERLAND`，要求 `MU_REF` 和 `MU_T_REF` 为正、`SUTHERLAND_CONSTANT` 非负 |
| 常 Prandtl 数 | ✅ | `CONDUCTIVITY_MODEL= CONSTANT_PRANDTL` |
| 标准 SA | ✅ | `SA_OPTIONS= NONE` |
| SA-neg | ❌ | 不支持负值版本及其他 SA 附加修正 |
| SST 1994 修订版 | ✅ | `SST_OPTIONS= V1994m` |
| SST 2003 修订版 | ✅ | `SST_OPTIONS= V2003m` |
| SST 附加修正 | ❌ | 不支持额外生产项、维持项或可压缩性修正 |
| 不可压缩 Euler 常密度 | ⚠️ | `KIND_INCOMP_SYSTEM= DENSITY_BASED`，`INC_DENSITY_MODEL= CONSTANT` |
| 不可压缩能量方程 | ❌ | 必须设置 `INC_ENERGY_EQUATION= NO` |
| 被动质量分数输运 | ⚠️ | `KIND_SCALAR_MODEL= SPECIES_TRANSPORT`，仅层流、常扩散率，剩余组分由 1 减去已输运质量分数之和得到 |
| 组分质量分数裁剪 | ❌ | 组分输运须关闭裁剪 |
| 组分对流体物性的反馈 | ❌ | 只做被动输运 |
| RANS 与组分联算 | ❌ | 当前组分模型要求 `NAVIER_STOKES` |

### 尚未覆盖的物理模型与求解模式

| 功能 | 状态 | 范围 |
| --- | :---: | --- |
| 不可压缩 Navier–Stokes | ❌ | `INC_NAVIER_STOKES` |
| 不可压缩 RANS-SA | ❌ | `INC_RANS` |
| 不可压缩 RANS-SST | ❌ | `INC_RANS` |
| 真实气体 | ❌ | 可压缩流只接受上表两种气体模型 |
| 热化学非平衡 NEMO | ❌ | 非平衡流动求解器 |
| 化学反应流 | ❌ | 暂缓开发，现有组分方程只描述被动输运 |
| 多相流 | ❌ | 多相耦合 |
| 转捩模型 | ❌ | 不接受额外转捩方程 |
| LES | ❌ | 大涡模拟 |
| DES | ❌ | 分离涡模拟 |
| DDES | ❌ | 延迟分离涡模拟 |
| IDDES | ❌ | 改进型延迟分离涡模拟 |
| 共轭传热 CHT | ❌ | 固体与流体温度耦合 |
| 辐射传热 | ❌ | 辐射方程 |
| 流固耦合 FSI | ❌ | 流体与结构联算 |
| 连续伴随 | ❌ | 仅直接求解 |
| 离散伴随 | ❌ | 仅直接求解 |
| 自动微分 | ❌ | 需要无自动微分的双精度 CUDA 构建 |

## 2. 空间离散方法

采用顶点中心有限体积法。判断一个选项是否属于通量格式时，可以看它负责计算梯度、求界面通量，还是修正重构状态、耗散或时间推进。

```text
节点流场
├─ 一阶对流路径    节点左右状态 → 对流通量
├─ 二阶对流路径    节点梯度 → 限制器（可选）→ MUSCL 左右状态 → 对流通量
└─ 黏性路径        速度、温度等变量的梯度 → 黏性通量

选定的对流通量和适用的黏性通量共同参与残差组装。
```

| 功能 | 状态 | 离散方式 |
| --- | :---: | --- |
| 顶点中心有限体积法 | ✅ | 守恒量存于节点，按边计算通量，按节点汇总残差 |
| 一阶迎风 | ✅ | 可压缩迎风格式可关闭 `MUSCL_FLOW`，不可压缩 Euler 使用一阶 FDS |
| 二阶迎风 | ⚠️ | 第 4 节分别列出流动、湍流与组分方程的限制 |
| 中心格式 | ⚠️ | JST 和 JST-KE 使用自身的耗散项，不做流动 MUSCL |
| 牛顿黏性应力 | ✅ | NS、SA、SST 使用修正后的速度梯度 |
| 傅里叶热传导 | ✅ | NS、SA、SST 使用修正后的温度梯度 |
| 高阶间断 Galerkin 方法（DG） | ❌ | 当前路径采用有限体积法 |

## 3. 梯度计算方法

| 方法 | 常规黏性梯度 | MUSCL 重构梯度 | 作用与限制 |
| --- | :---: | :---: | --- |
| [Green–Gauss](../SU2_CFD/src/solvers/su2_transport.cuh) | ✅ | ✅ | 根据控制体表面积分计算梯度 |
| [最小二乘 Least Squares](../SU2_CFD/src/solvers/su2_least_squares.cuh) | ❌ | ✅ | 仅支持 `NUM_METHOD_GRAD_RECON= LEAST_SQUARES` |
| [加权最小二乘 Weighted Least Squares](../SU2_CFD/src/solvers/su2_least_squares.cuh) | ✅ | ✅ | 两种梯度均可选 `WEIGHTED_LEAST_SQUARES` |
| 边方向修正黏性梯度 | ✅ | — | 用于计算牛顿黏性应力和傅里叶热传导 |
| 对称面梯度修正 | ✅ | ✅ | 处理速度的法向与切向导数，去除标量法向梯度 |
| 周期梯度变换 | ⚠️ | ⚠️ | 平移或旋转匹配面，详见第 10 节 |

`NUM_METHOD_GRAD` 和 `NUM_METHOD_GRAD_RECON` 分别涉及常规梯度和重构梯度。两者可以分别设置，例如常规梯度用 Green–Gauss，MUSCL 重构用加权最小二乘。一阶无黏 Roe 直接使用节点状态，不依赖 MUSCL 梯度。即使对流项只用一阶，黏性通量仍需要梯度。

## 4. MUSCL 二阶重构与限制器

| 功能 | 状态 | 条件与配置 |
| --- | :---: | --- |
| 可压缩流动方程二阶重构 | ✅ | `MUSCL_FLOW= YES`，适用于六种迎风格式 |
| SA 二阶重构 | ✅ | `MUSCL_TURB= YES`，输运一个湍流变量 |
| SST 二阶重构 | ✅ | `MUSCL_TURB= YES`，输运 k 和 ω |
| 不可压缩 Euler 二阶重构 | ❌ | 当前仅有一阶 FDS |
| 组分方程二阶重构 | ❌ | `MUSCL_SPECIES= NO` |
| 流动 U-MUSCL | ✅ | `MUSCL_KAPPA_FLOW` 控制混合系数 |
| 湍流 U-MUSCL | ✅ | `MUSCL_KAPPA_TURB` 独立设置 |
| 周期面二阶重构 | ⚠️ | 仅第 10 节所列匹配周期组合 |
| 一阶至二阶渐增 | ❌ | `RAMP_MUSCL= NO` |
| 非物理重构回退 | ✅ | [重构内核](../SU2_CFD/src/solvers/su2_reconstruction.cuh)检查压力、密度和 Roe 声速平方，发生非物理重构时对应边至少 20 步使用一阶状态 |

### MUSCL 限制器

| 限制器选项 | 流动方程（`SLOPE_LIMITER_FLOW`） | SA、SST 湍流方程（`SLOPE_LIMITER_TURB`） | 说明 |
| --- | :---: | :---: | --- |
| `NONE` | ✅ | ✅ | 不使用斜率限制器 |
| `VENKATAKRISHNAN` | ✅ | ✅ | 按参考单元长度和 `VENKAT_LIMITER_COEFF` 平滑 |
| `VENKATAKRISHNAN_WANG` | ✅ | ✅ | 采用每个变量的全域极差，多卡在设备间归约 |
| `BARTH_JESPERSEN` | ⚠️ | ⚠️ | 使用机器精度平滑参数。SST 搭配 Green–Gauss 的敏感性测试有超差，见第 14 节 |
| `NISHIKAWA_R3` | ✅ | ✅ | R3 平滑限制函数 |
| `NISHIKAWA_R4` | ✅ | ✅ | R4 平滑限制函数 |
| `NISHIKAWA_R5` | ✅ | ✅ | R5 平滑限制函数 |
| `VAN_ALBADA_EDGE` | ✅ | ✅ | 在边上对投影增量和左右差值进行限制 |
| `SHARP_EDGES` | ✅ | ✅ | 靠近检测到的尖边时逐渐退回一阶 |
| `WALL_DISTANCE` | ✅ | ✅ | 靠近壁面时逐渐退回一阶，需有对应壁面 |
| 限制器冻结（`LIMITER_ITER`） | ⚠️ | ❌ | 流动节点限制系数可冻结，边限制器仍计算。湍流方程超过阈值后取消限制 |

`MUSCL_FLOW` 与 `MUSCL_TURB` 独立开关，两个方程可以使用不同的限制器。中心格式不做流动 MUSCL。流动和湍流方程均不支持 MUSCL 重构渐增。

⚠️ `LIMITER_ITER` 按从 0 开始的内迭代编号判断。超过该值后，流动方程沿用最后一次节点限制系数，流动的 Van Albada 仍按边计算。SA、SST 的输运变量转为不带限制的重构。双时间步进入下一个物理步时重新按内迭代编号判断。

`WALL_DISTANCE` 对 Euler 使用滑移壁距离，对层流和 RANS 使用黏性壁距离。只有远场或对称面时，SU2 的壁距为零，该选项会使重构退回一阶。`SHARP_EDGES` 使用初始化时检测到的尖边距离，两种距离修正均受 `ADJ_SHARP_LIMITER_COEFF` 控制。

## 5. 对流数值通量

下表中的方法直接决定如何离散对流项，主要由 `CONV_NUM_METHOD_FLOW` 选择。这里的周期面指多对匹配面，详见第 10 节。

| 通量 | 状态 | 流动 MUSCL | 周期面 | 配置与限制 |
| --- | :---: | :---: | :---: | --- |
| [Roe](../SU2_CFD/src/solvers/su2_roe.cuh) | ✅ | ✅ | ✅ | `ROE`，可压缩流近似黎曼求解器 |
| [HLLC](../SU2_CFD/src/solvers/su2_hllc.cuh) | ✅ | ✅ | ✅ | `HLLC`，含左右星区解析 Jacobian |
| [AUSM](../SU2_CFD/src/solvers/su2_ausm.cuh) | ✅ | ✅ | ✅ | `AUSM` |
| [AUSM+up](../SU2_CFD/src/solvers/su2_ausm.cuh) | ⚠️ | ✅ | ✅ | `AUSMPLUSUP`，要求正参考马赫数，隐式仅支持默认近似 Jacobian |
| [Steger–Warming](../SU2_CFD/src/solvers/su2_sw.cuh) | ✅ | ✅ | ✅ | `SW`，通量矢量分裂 |
| [改进型 Steger–Warming](../SU2_CFD/src/solvers/su2_sw.cuh) | ✅ | ✅ | ✅ | `MSW`，支持匹配周期面 |
| [JST](../SU2_CFD/src/solvers/su2_jst.cuh) | ✅ | — | ✅ | `JST`，中心格式，支持匹配周期面 |
| [JST-KE](../SU2_CFD/src/solvers/su2_jst.cuh) | ✅ | — | ✅ | `JST_KE`，中心格式，支持匹配周期面 |
| FDS | ⚠️ | ❌ | ❌ | `FDS`，仅用于不可压缩 Euler 的通量差分分裂 |
| 湍流标量迎风 | ✅ | — | ⚠️ | `CONV_NUM_METHOD_TURB= SCALAR_UPWIND`，湍流二阶使用 `MUSCL_TURB` |
| 组分标量迎风 | ⚠️ | — | ❌ | `CONV_NUM_METHOD_SPECIES= SCALAR_UPWIND`，组分方程一阶 |
| AUSM+up2 | ❌ | — | — | `AUSMPLUSUP2` |
| 隐式 AUSM+up 精确 Jacobian | ❌ | — | — | `USE_ACCURATE_FLUX_JACOBIANS= YES` |
| JST 矩阵耗散 | ❌ | — | — | `JST_MAT` |
| SLAU | ❌ | — | — | `SLAU` |
| SLAU2 | ❌ | — | — | `SLAU2` |

前八种可压缩格式适用于 Euler、层流、SA 和 SST，支持单机单卡与多卡、显式和隐式 Euler。被动组分算例的流动通量仍限定为 `ROE`。中心格式不使用流动 MUSCL，SA 和 SST 可独立启用湍流二阶重构。

## 6. 低马赫数处理与耗散控制

| 选项 | 状态 | 作用位置 |
| --- | :---: | --- |
| `LOW_MACH_PREC` | ✅ | 可压缩 Euler、NS、SA、SST 的隐式伪时间项。迎风和中心格式均可用 |
| `LOW_MACH_CORR` | ✅ | 同上四类流动的六种迎风格式，要求 `MUSCL_FLOW= YES`。在重构后修正速度并更新焓，支持显式、隐式 |
| `ROE_LOW_DISSIPATION` | ✅ | NS、SA、SST 的 Roe 通量。`NONE`、`FD`、`NTS`、`FD_DUCROS`、`NTS_DUCROS`，支持显式、隐式 |

在各自适用范围内，三项可独立启用，也可按[低马赫数 SST 箱体](../QuickStart/rans_sst_low_mach_cuda.cfg)组合使用。单卡和多卡均在 [GPU](../SU2_CFD/src/solvers/su2_low_mach.cuh) 计算。`LOW_MACH_PREC` 与线性求解的 Jacobi 预条件器可同时使用。`ROE_DISSIPATION` 输出节点混合函数。FD 需要黏性壁距，没有黏性壁且壁距为零时保留标准 Roe 耗散。

| 耗散选项或独立通量 | 状态 | 说明 |
| --- | :---: | --- |
| `NONE` | ✅ | 标准 Roe，无额外低耗散函数 |
| `FD` | ✅ | 依据壁距、黏度和速度梯度计算屏蔽函数 |
| `NTS` | ✅ | 使用应变率、涡量和网格尺度，要求正参考长度及正 `DES_CONST` |
| `FD_DUCROS` | ✅ | FD 叠加压缩传感器，抑制近均匀流的舍入噪声 |
| `NTS_DUCROS` | ✅ | NTS 叠加 Ducros 传感器，多卡同步邻域最大值 |
| `TURKEL_PREC` | ❌ | 独立通量，与已支持的 `LOW_MACH_PREC` 开关分开配置 |
| `L2ROE` | ❌ | 独立低耗散通量 |
| `LMROE` | ❌ | 独立低马赫数通量 |

前五行是 `ROE_LOW_DISSIPATION` 的可选值。节点混合函数与边上的最终耗散权重含义不同。将 `ROE_DISSIPATION` 加入 `VOLUME_OUTPUT` 并设置 `WRT_RESTART_COMPACT= NO` 可在重启场中检查节点值。启用低耗散函数不会开启混合 RANS/LES 模型。

## 7. 时间推进

| 方法 | Euler | NS | SA | SST | 不可压缩 Euler | 被动组分 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 定常显式 Euler | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 定常隐式 Euler | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| 局部伪时间步 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 固定 CFL | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 自适应伪时间 CFL | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 直接物理时间推进 | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| 双时间步 BDF1 | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| 双时间步 BDF2 | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| 非定常重启续算 | ❌ | ❌ | ❌ | ❌ | — | — |
| 按 CFL 调整物理时间步 | ❌ | ❌ | ❌ | ❌ | — | — |
| Runge–Kutta | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| 几何多重网格 | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

- **定常推进**采用固定迎角、`MGLEVEL= 0`。固定 CFL 配置为 `CFL_ADAPT= NO`。`TIME_DISCRE_FLOW` 可选 `EULER_EXPLICIT` 或 `EULER_IMPLICIT`，具体范围见上表。被动组分与载流相同时显式推进。
- [自适应 CFL](../SU2_CFD/src/solvers/su2_adaptive_cfl.cuh) 在 `CFL_ADAPT= YES` 时依据残差和局部松弛更新节点 CFL，多卡共享全局判断。`CFL_ADAPT_PARAM` 的减小因子须在 0～1，增大因子至少为 1，最小 CFL 为正且不超过最大值。直接时间推进 `TIME_STEPPING` 禁止开启此项。
- **固定物理时间步**要求 `TIME_DOMAIN= YES`、正的 `TIME_STEP` 和 `UNST_CFL_NUMBER= 0`。`TIME_MARCHING= TIME_STEPPING` 仅用于可压缩 Euler 和层流。匹配周期面可用，动网格尚未支持。
- **双时间步**分别使用 `DUAL_TIME_STEPPING-1ST_ORDER` 与 `DUAL_TIME_STEPPING-2ND_ORDER`。`INNER_ITER` 设置每个物理步的伪迭代上限。BDF1 保留一层历史，BDF2 保留两层历史，起始两层使用相同初值。见[非定常 SST 示例](../QuickStart/rans_sst_unsteady_cuda.cfg)。

## 8. 隐式线性求解器

适用于可压缩 Euler、NS、SA、SST。已有 CPU 组装的兼容路径单列在表后。

| 功能 | 全流程 GPU | 配置、实现或限制 |
| --- | :---: | --- |
| GPU 残差组装 | ✅ | 从边通量和边界条件汇总各节点残差 |
| GPU 驻留 Jacobian 矩阵 | ✅ | 保留边两侧导数与节点对角块 |
| 分块稀疏矩阵向量乘法（SpMV） | ✅ | 按邻边读取非对角块，施加边界行约束 |
| 块 Jacobi 预条件 | ✅ | `LINEAR_SOLVER_PREC= JACOBI`，逐节点求逆与应用 |
| [FGMRES](../SU2_CFD/src/solvers/su2_krylov.cuh) | ✅ | `LINEAR_SOLVER= FGMRES`，零初值 |
| [分布式 FGMRES](../SU2_CFD/src/solvers/su2_partition.cuh) | ✅ | 每卡保存本地基向量，全局残差决定收敛 |
| Krylov 点积与范数 | ✅ | 设备归约，多卡交换标量 |
| Krylov 正交化 | ✅ | 将新向量投影到已有基向量 |
| Krylov 再正交化 | ✅ | 每个周期从第 6 列起追加一次正交化 |
| Givens 旋转 | ✅ | 更新 Hessenberg 矩阵和残差估计 |
| 线性迭代提前收敛 | ✅ | `LINEAR_SOLVER_ERROR` 控制容差，达到条件后由设备标志跳过后续有效计算 |
| GPU 回代 | ✅ | 在设备上解上三角系统 |
| 解增量更新 | ✅ | 按预条件方向组合增量并更新流场 |
| 流动与湍流分离隐式求解 | ✅ | SA 为单方程，SST 为 2 × 2 块，复用流动求解工作区 |
| 线性迭代上限 | ⚠️ | 普通 FGMRES 最多 1000 次，重启后总计最多 65535 次 |
| 重启 FGMRES | ✅ | `RESTARTED_FGMRES`，按窗口重算残差、复用基向量空间 |
| [单卡块 ILU(0)](../SU2_CFD/src/solvers/su2_ilu.cuh) | ✅ | `LINEAR_SOLVER_PREC= ILU`，`LINEAR_SOLVER_ILU_FILL_IN= 0`，多色分解和前后代入 |
| MPI 非均匀分区 | ✅ | ParMETIS 可按 `SU2_CUDA_RANK_WEIGHTS` 指定目标负载，默认等权 |
| 多卡分区预条件 | ✅ | 分区块 Jacobi，每卡仅分解本地子矩阵，矩阵乘法保留跨区耦合 |
| 跨分区全局 ILU 分解 | ❌ | 分区局部 ILU 不含远端消元 |
| 带填充的 ILU | ❌ | 不接受正填充级数 |
| [多色分块 LU-SGS](../SU2_CFD/src/solvers/su2_lusgs.cuh) | ✅ | `LINEAR_SOLVER_PREC= LU_SGS`，默认 `SU2_CUDA_LU_SGS=MULTICOLOR` |
| LU-SGS 依赖分层 | ✅ | `SU2_CUDA_LU_SGS=LEVEL`，保留分区内原始行序 |
| [Line LU-SGS](../SU2_CFD/src/solvers/su2_lusgs_line.cuh) | ⚠️ | `LINE`，子域内强连接线和线间多色扫掠，多卡待测 |
| [Jacobi 近似三角求解](../SU2_CFD/src/solvers/su2_lusgs_jacobi.cuh) | ⚠️ | `JACOBI`，可指定前后代各自执行的相同扫掠次数，多卡待测 |
| [一层重叠 Schwarz + LU-SGS](../SU2_CFD/src/solvers/su2_lusgs_ras.cuh) | ⚠️ | `RAS`，分区内逻辑子域重叠，无跨 GPU 重叠，多卡待测 |
| 跨分区全局 LU-SGS 扫掠 | ❌ | 多卡仅在分区内前后代入，跨区项由全局 FGMRES 处理 |
| 重算线性真残差 | ✅ | `SU2_CUDA_TRUE_RESIDUAL=1`，每次求解后以原始矩阵重算，AmgX 默认重算 |
| BiCGSTAB | ❌ | 当前仅使用 FGMRES 系列 |
| AmgX SIZE_2 / SIZE_4 / SIZE_8 聚合与显存配置 | ⚠️ | `SU2_CUDA_AMGX_SELECTOR` 可独立覆盖聚合大小，`SU2_CUDA_AMGX_PROFILE=COMPACT` 关闭额外预留，需 `SU2_CUDA_AMGX=AMG`。异步分配库与当前 MPI_DIRECT 组合有限制，详见 [运行说明](GPU.md) |
| [AmgX 聚合 AMG](GPU.md#amgx-分布式流动与湍流方程求解) | ⚠️ | MPI + AmgX 构建，可压缩隐式流动块，FGMRES 配 AMG 或块 Jacobi。SA、SST 输运默认同用 AmgX，设 `SU2_CUDA_AMGX_TURB=NATIVE` 可保留原生输运求解 |
| Newton–Krylov | ❌ | 主机配置检查拒绝 |
| 嵌套线性求解器 | ❌ | 要求 `LINEAR_SOLVER_INNER= NONE` |
| 混合精度求解 | ❌ | 当前驻留路径要求双精度 |

**迭代次数与显存**　[配置检查](../SU2_CFD/src/solvers/CEulerGPU.cpp)将 Krylov 子空间限制在 1～1000。普通 FGMRES 的子空间大小等于最大迭代次数。重启时取 `LINEAR_SOLVER_ITER` 与 `LINEAR_SOLVER_RESTART_FREQUENCY` 中的较小值，总迭代上限可超过一个窗口，最多 65,535。基向量显存随窗口增大。配置上限不代表实测规模，线性求解器重启也不提供非定常断点续算。

**已验证的基线配置**

```ini
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= JACOBI
LINEAR_SOLVER_ITER= 8
```

RANS 还需设置 `TIME_DISCRE_TURB= EULER_IMPLICIT`。设置 `ENABLE_CUDA= YES` 和 `CUDA_FLOW= NO` 时，使用 [CPU 组装、GPU 线性求解的兼容路径](GPU.md#兼容路径仅加速线性求解)。该路径已单独验证 ILU，测试结果不适用于新接入的驻留 ILU(0)。

## 9. 物理边界条件

下表分别列出四类可压缩流动模型。配置由[主机边界检查](../SU2_CFD/src/solvers/CEulerGPU.cpp)筛选，[边界算子](../SU2_CFD/src/solvers/su2_bc.cuh)和[载荷归约](../SU2_CFD/src/solvers/su2_loads.cuh)在 GPU 上执行。

| 边界条件 | Euler | NS | SA | SST | 配置与限制 |
| --- | :---: | :---: | :---: | :---: | --- |
| 远场 | ✅ | ✅ | ✅ | ✅ | `MARKER_FAR` |
| 对称面 | ✅ | ✅ | ✅ | ✅ | `MARKER_SYM`，投影法向动量、残差和隐式矩阵行，修正流动与湍流梯度，不计壁面载荷 |
| 滑移壁 | ✅ | ✅ | ✅ | ✅ | `MARKER_EULER`，与对称面共用流动约束，可监测压力载荷，无壁面摩擦力 |
| 无滑移绝热壁 | — | ✅ | ✅ | ✅ | `MARKER_HEATFLUX`，热流设为零 |
| 指定热流密度壁 | — | ✅ | ✅ | ✅ | `MARKER_HEATFLUX`，给定单位面积热流 |
| 指定积分热量壁 | — | ✅ | ✅ | ✅ | `INTEGRATED_HEATFLUX= YES`，按标记面积折算 |
| 等温壁 | — | ✅ | ✅ | ✅ | `MARKER_ISOTHERMAL`，给定壁温 |
| 对流换热壁 | — | ✅ | ✅ | ✅ | `MARKER_HEATTRANSFER`，指定换热系数和环境温度 |
| 总状态入口 | ✅ | ✅ | ✅ | ✅ | `MARKER_INLET` 配合 `TOTAL_CONDITIONS`，给定总温、总压和方向 |
| 质量流量入口 | ✅ | ✅ | ✅ | ✅ | `MARKER_INLET` 配合 `MASS_FLOW`，输入密度、速度大小和方向。总质量流率还取决于入口面积与法向速度 |
| 使用局部内法向的入口 | ✅ | ✅ | ✅ | ✅ | `INLET_USE_NORMAL= YES` |
| 静压出口 | ✅ | ✅ | ✅ | ✅ | `MARKER_OUTLET`，局部超声速时使用内部状态 |
| 超声速入口 | ✅ | ✅ | ✅ | ✅ | `MARKER_SUPERSONIC_INLET`，指定静温、静压和速度分量 |
| 超声速出口 | ✅ | ✅ | ✅ | ✅ | `MARKER_SUPERSONIC_OUTLET`，由内部状态外推 |
| 平移周期面 | ⚠️ | ⚠️ | ⚠️ | ⚠️ | `MARKER_PERIODIC`，支持多对匹配面，支持一阶及二阶 |
| 旋转周期面 | ⚠️ | ⚠️ | ⚠️ | ⚠️ | `MARKER_PERIODIC`，按给定旋转中心和角度变换 |
| 运动壁面 | ❌ | ❌ | ❌ | ❌ | 固定网格与静止壁面 |
| 粗糙壁面 | — | ❌ | ❌ | ❌ | 仅光滑壁面 |
| 壁面函数 | — | ❌ | ❌ | ❌ | 不支持壁面函数处理 |
| 入口剖面文件 | ❌ | ❌ | ❌ | ❌ | `SPECIFIED_INLET_PROFILE= YES` 未接入 |
| Riemann 边界 | ❌ | ❌ | ❌ | ❌ | 无独立 `MARKER_RIEMANN` 路径 |
| 非反射边界 NRBC | ❌ | ❌ | ❌ | ❌ | 无独立非反射边界 |
| Giles 边界 | ❌ | ❌ | ❌ | ❌ | 当前不支持叶排特征边界 |
| 混合平面 | ❌ | ❌ | ❌ | ❌ | 未接入叶排间数据传递 |
| 滑移网格接口 | ❌ | ❌ | ❌ | ❌ | 未接入运动网格之间的插值 |

- **不可压缩 Euler** 支持远场、滑移壁和对称面。**被动组分** 支持远场及零组分通量的黏性壁面。组分残差会跳过壁面，滑移壁和对称面与组分的组合尚无专项验收记录。两者均不支持表中的进出口和周期面。
- **无滑移壁面** 要求壁面光滑、静止且热条件已知。可以和对称面组合。配置见[黏性通道](../QuickStart/navier_stokes_channel_cuda.cfg)。

## 10. 周期边界专项

✅ 二维和三维、单卡和跨卡、显式和隐式都支持平移与旋转周期。每个点必须与另一侧的点一一配对，且变换后的坐标相符。求解器合并两侧残差和控制体积，隐式推进还会变换并合并 Jacobian 对角块、求解主动侧和同步被动侧。黏性流和 RANS 同时处理梯度与湍流变量。

| 功能 | 状态 | 条件与实现 |
| --- | :---: | --- |
| 平移周期 | ✅ | 每对面须一一匹配 |
| 旋转周期 | ✅ | [旋转算子](../SU2_CFD/src/solvers/su2_rotation.cuh)变换向量和张量 |
| 二维周期面 | ✅ | 平面平移或旋转 |
| 三维周期面 | ✅ | 空间平移或旋转 |
| 单卡周期面 | ✅ | 本地配对 |
| 跨卡周期面 | ✅ | 配对节点按所属卡交换 |
| 显式周期推进 | ✅ | 合并残差后更新 |
| 隐式周期推进 | ✅ | 主动侧求解，被动侧同步 |
| 周期残差合并 | ✅ | [周期算子](../SU2_CFD/src/solvers/su2_periodic.cuh)将两侧残差转入同一坐标系 |
| 控制体积合并 | ✅ | 伪时间项使用配对体积 |
| 周期 Jacobian 旋转 | ✅ | 变换并合并对角块 |
| 黏性梯度旋转 | ✅ | 变换速度梯度与标量梯度 |
| 湍流变量同步 | ✅ | 包括 SA、SST 的周期更新 |
| 一阶迎风周期 | ✅ | `ROE`、`HLLC`、`AUSM`、`AUSMPLUSUP`、`SW`、`MSW` |
| 流动 MUSCL 二阶周期 | ✅ | 上述六种迎风格式，`MUSCL_FLOW= YES` |
| 湍流 MUSCL 二阶周期 | ✅ | SA、SST 可设 `MUSCL_TURB= YES` |
| JST 周期 | ✅ | 合并两侧的压力传感器和未缩放的拉普拉斯差分项 |
| JST-KE 周期 | ✅ | 使用中心格式的周期传感器 |
| MSW 周期 | ✅ | 合并两侧压力传感器 |
| 非定常周期 | ✅ | 固定物理步长，RANS 仅双时间步 |
| 多对周期边界 | ✅ | 按配置顺序逐对合并，已验证双向平移以及旋转与轴向平移相交 |
| 非匹配周期网格 | ❌ | 变换后节点坐标必须一一对应 |
| 指定压降周期 | ❌ | 不支持流向压降驱动 |
| 指定流量周期 | ❌ | 不支持流量反馈驱动 |
| 周期面气动力监测 | ❌ | 周期标记不能加入 `MARKER_MONITORING` |

旋转周期描述固定网格中两侧的坐标和物理量变换。旋转参考系、转子运动和旋转机械耦合仍未覆盖。

## 11. 网格及运动能力

| 功能 | 状态 | 约束或验证范围 |
| --- | :---: | --- |
| 二维固定网格 | ✅ | 已验证二维翼型和扇形网格 |
| 三维固定网格 | ✅ | 已验证三维箱体和扇形网格 |
| 非结构网格 | ✅ | 按节点与边组织离散，使用 32 位索引 |
| 二维三角形 | ✅ | [NACA0012 翼型网格](../QuickStart/mesh_NACA0012_inv.su2) |
| 二维四边形 | ✅ | 矩形和二维周期扇形 |
| 三维六面体 | ✅ | 百万及千万节点箱体 |
| 复杂混合单元组合 | ❓ | 尚未对各类单元及其组合进行系统验收 |
| GPU 网格邻接关系存储 | ✅ | 节点行偏移、有向邻边索引、边表、控制体积和边界顶点常驻显存 |
| 动网格 ALE | ❌ | 仅固定网格 |
| 网格变形 | ❌ | 不能在推进过程中变形 |
| 六自由度运动 | ❌ | 未实现刚体运动耦合 |
| 旋转参考系 MRF | ❌ | 不支持旋转参考系源项 |
| 转子实际运动 | ❌ | 不更新转子坐标 |
| 旋转机械耦合 | ❌ | 不接受旋转机械求解模式 |
| 滑移网格 | ❌ | 不含运动接口搜索和插值 |
| 重叠网格 Overset / Chimera | ⚠️ | [静态单区](GPU_Overset.md)已验证单卡。主机读 DCI 或自动装配，GPU 执行节点插值。物理多卡待测 |
| 多区域 Multizone | ❌ | 限单区直接求解 |
| 自适应网格加密 AMR | ❌ | 邻接关系在初始化后固定 |
| 轴对称计算 | ❌ | 未接入轴对称源项 |

## 12. 多 GPU 并行能力

支持单进程多卡和 [MPI 一进程一卡](GPU.md#mpi-一进程一卡)。单进程用 `SU2_CUDA_GPUS` 指定卡数，MPI 由节点内进程序号或调度器选卡，每进程设为 1。多卡适用于可压缩 Euler、NS、SA、SST，支持第 7 节列出的定常与非定常组合。不可压缩 Euler 与被动组分仅限单卡。

| 功能 | 状态 | 约束或验证范围 |
| --- | :---: | --- |
| 单 GPU | ✅ | 默认使用第一张可见卡 |
| 双 GPU | ✅ | `SU2_CUDA_GPUS=2` |
| 四 GPU | ✅ | `SU2_CUDA_GPUS=4` |
| 六 GPU | ✅ | 已完成单进程多卡与 MPI 小网格数值对照 |
| 八卡及以上 | ❓ | 未提供该规模实测数据 |
| 其他未测卡数 | ❓ | `SU2_CUDA_GPUS` 接受 1～64，受可见设备数和网格节点数限制。参数上限不代表实测规模 |
| 图分区 | ✅ | `SU2_CUDA_PARTITION=GRAPH` |
| 连续编号分区 | ✅ | `SU2_CUDA_PARTITION=LINEAR` |
| 静态负载均衡 | ✅ | 单进程按自有节点数均衡，各卡最多相差 1。MPI 采用 SU2 原有分区，允许各进程点数不等 |
| 跨卡 Halo 交换 | ✅ | 所属卡更新自有点，邻卡接收所需状态 |
| 一层 Halo | ✅ | Krylov 矩阵乘法只交换第一层邻点的方向向量 |
| 两层 Halo | ✅ | 按梯度及重构模板需要保留第二层邻点 |
| GPU P2P 直连 | ⚠️ | 硬件允许时启用 peer access，实际传输路径取决于硬件及 CUDA 运行时 |
| 异步通信 | ✅ | 通信流执行打包和 `cudaMemcpyPeerAsync`，通过事件同步 |
| 通信与内部计算重叠 | ✅ | 先算矩阵内部行，收到邻点数据后再算边界行 |
| 分布式 Krylov 求解 | ✅ | FGMRES 基向量留在所属 GPU |
| 跨卡标量归约 | ✅ | 点积与范数先在本地归约，再交换标量 |
| 跨卡周期边界 | ⚠️ | 配对节点交换，适用范围见第 10 节 |
| 百万节点验证 | ⚠️ | 第 15 节为单进程数据，MPI 性能待测 |
| 千万节点验证 | ⚠️ | 第 15 节为单进程数据，MPI 性能待测 |
| MPI 一进程一卡 | ✅ | 1、2、4、6 卡，节点内按设备 UUID 防止进程重复占卡 |
| MPI 主机中转 | ✅ | SU2_CUDA_COMM=HOST，使用主机缓冲交换邻域数据 |
| 多机多卡 | ❓ | 仅验证同一台主机 |
| [CUDA-aware MPI](../SU2_CFD/src/solvers/su2_mpi_transport.cuh) | ✅ | `SU2_CUDA_COMM=MPI_DIRECT` 直接使用设备缓冲。AmgX 可通过 `SU2_CUDA_AMGX_COMM` 单独选择。仅验证单机 |
| [NCCL 设备通信](../SU2_CFD/src/solvers/su2_mpi_transport.cuh) | ✅ | 可选构建，邻域点对点收发、AllReduce 和 AllGather。AmgX 内部通信独立 |
| 计算中动态负载均衡 | ❌ | 运行中不重分区 |

单进程多卡默认 `SU2_CUDA_PARTITION=GRAPH`。[图分区器](../SU2_CFD/src/solvers/su2_graph_partition.hpp)比较候选划分与原始编号连续划分，优先减少首层交换节点数，随后比较切边数。没有改善时保留原划分。可设置 `SU2_CUDA_PARTITION=LINEAR` 固定原划分。实际设备顺序由 `CUDA_VISIBLE_DEVICES` 指定。

## 13. CPU 与 GPU 计算分工

表中的位置指 `CUDA_FLOW= YES` 时的主要工作。CPU 读取网格并准备初场。符合条件的三维网格在初始化时使用 GPU 计算面邻接、控制体和质量指标。迭代数据常驻 GPU，主机保留驱动、同步、外层监控和文件读写。

| 计算阶段 | CPU | GPU | 说明 |
| --- | :---: | :---: | --- |
| 配置文件解析 | ✅ | — | 核对求解器、物性和边界组合 |
| 网格读取 | ✅ | — | 读取文件或生成内置网格 |
| 初始几何重建 | ✅ | — | 单进程可复用编号一致的静态六面体网格及物理四边形面，跳过收发扫描，重编号同步更新点映射。边构建及边界标记保留在 CPU |
| 点到单元、点到点 CSR | ✅ | ✅ | 三维单进程纯六面体，每点最多 128 个关联单元，支持 CPU 或 GPU 建表。保留 CPU RCM 遍历，DeviceMesh 在 GPU 置换两张表 |
| `DeviceMesh` 常驻几何 | ✅ | ⚠️ | 单进程单卡、纯六面体、无周期边界。设备完成置换、方向、建边、控制体、稀疏边界法向和质量归一化。Line LU-SGS 与 AmgX 跳过常驻网格。可用 `SU2_CUDA_DEVICE_MESH=VERIFY` 核对拓扑 |
| 单元面匹配 | ✅ | ✅ | 单进程三维三角面、四边形面在 GPU 按顶点集合匹配 |
| 对偶控制体和网格质量 | ✅ | ✅ | 单进程静态三维纯六面体在 GPU 联合计算，边界及归一化在 CPU，详见[启用条件和回退](GPU.md#单进程三维静态网格初始化) |
| 初始壁面距离 | ✅ | ⚠️ | 编入 cuBQL 的三维 CUDA_FLOW 默认使用设备查询，显式 `ADT` 保留 CPU。FP64 [cuBQL](GPU.md#可选的-cubql-壁面距离) 支持混合面，直接写入分区显存。单卡实测，HL3 全网格与 CPU 的严格距离和面编号对照仍有差异 |
| SST 第一层高度及初始混合函数 | ✅ | ⚠️ | CUBQL 在设备初始化，复用常驻距离。ADT、VERIFY 仍用主机初始化。多卡代码未实测 |
| 图分区 | ✅ | — | 生成各卡的节点列表和交换索引 |
| 初始条件建立 | ✅ | ⚠️ | CPU 建立初始守恒量及标量。[常驻 SST](GPU.md#常驻-sst-求解器初始化) 满足条件时省去两遍 CPU 流场预处理及部分迭代数组，设备计算初始梯度。单卡实测 |
| 网格与初值上传 | ✅ | ✅ | 主机打包，设备保存 |
| LU-SGS 分区局部着色或依赖分层 | ✅ | — | 每次构建常驻求解器时生成一次 |
| LU-SGS 前代和回代 | — | ✅ | 流动、SA、SST 分别使用各自对角逆和受约束的边块 |
| ILU(0) 稀疏结构和着色 | ✅ | — | 初始化时生成局部顺序 |
| 原始变量计算 | — | ✅ | 根据守恒量更新 |
| 分子黏度计算 | — | ✅ | 常黏度或 Sutherland 关系 |
| 梯度计算 | — | ✅ | 常规梯度与重构梯度 |
| MUSCL 重构 | — | ✅ | 左右界面状态 |
| 限制器计算 | — | ✅ | 节点限制系数或边上限制 |
| 对流通量 | — | ✅ | 见第 5 节 |
| 黏性通量 | — | ✅ | 应力与热传导 |
| 边界条件 | — | ✅ | 特征边界、壁面、对称面和匹配周期面 |
| 湍流源项 | — | ✅ | SA、SST |
| 残差组装 | — | ✅ | 按节点累加 |
| Jacobian 组装 | — | ✅ | 隐式离散 |
| 时间步计算 | — | ✅ | 局部伪时间步或固定物理步 |
| 自适应 CFL 更新 | — | ✅ | 按全局趋势和局部松弛更新 |
| 预条件器数值构建 | — | ✅ | 块 Jacobi 逆或局部 ILU(0) 分解 |
| 隐式线性求解 | — | ✅ | 正交化、线性收敛判断和回代 |
| 流场更新 | — | ✅ | 推进守恒量 |
| 湍流与组分变量更新 | — | ✅ | 在流动更新后按相应模型推进 |
| 物理时间历史滚动 | — | ✅ | BDF1 或 BDF2 |
| 残差归约 | — | ✅ | RMS、最大残差及位置 |
| 气动力归约 | — | ✅ | 压力与黏性载荷 |
| 力矩归约 | — | ✅ | 使用各监控面的参考点 |
| [跨卡数据交换](../SU2_CFD/src/solvers/su2_partition.cuh) | 调度与同步 | ✅ | GPU 打包、传输和解包，传输路径受硬件与 CUDA 运行时影响 |
| 外层收敛判断 | ✅ | — | 主机根据设备返回的统计量判断 |
| 文件输出 | ✅ | — | 主机刷新输出字段，调用 SU2 写入器 |

定常按输出需求下载全场。非定常每个物理步结束时回传一次全场，供现有时间平均与输出机制使用。伪迭代仅回传统计量。流程实现见 [CFluidIteration](../SU2_CFD/src/iteration/CFluidIteration.cpp) 与 [CEulerGPU](../SU2_CFD/src/solvers/CEulerGPU.cu)。

<a id="6-验证与性能记录"></a>

## 14. 数值正确性验证

新增 CUDA-aware MPI 的双卡扩展回归全部通过（17 组）。SA、SST 输运接入 AmgX 后，在 1、2、4、6 卡通过 16 组回归，另有 8 组高精度、4 组 NCCL 与 MPI_DIRECT 混合通信和 4 组原生输运对照。真实网格的短程一致性不代表已收敛至实验值。

原基线的[一进程一卡与 AmgX](GPU.md#mpi-小网格正确性验证) 在 1、2、4、6 卡上分批通过 68 组原生求解、10 组主机中转和 48 组 AmgX 小网格对照。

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

## 15. 性能测试与并行效率

[分块 LU-SGS 单元测试](../TestCases/cuda_lusgs_test.cu)覆盖 2D/3D 流动、SA 和 SST，两种调度及三种依赖图共 36 组，含宽度为 387 的同层并行任务。同排序 CPU 三角求解与 CUDA 的最大绝对差为 1.56 × 10⁻¹⁵。另有 [36 组端到端测试](../TestCases/cuda_preconditioners.py)，包含单卡、MPI 双卡和单进程双卡。多卡各自执行局部扫掠，比较线性真残差与收敛结果时应保留分区信息。

三种新增调度在单卡上按相同分块和顺序与 CPU 参考解比较。测试涵盖二维、三维的流动、SA、SST 块，最大绝对误差见下表。另用二维、三维 Euler、SA、SST 小网格完成 18 组端到端测试，并在三维 SST 上运行全部 8 种预条件器。新增调度尚未做多卡实测。

| 核验 | 系统数 | 最大绝对误差 | Compute Sanitizer 内存错误 |
| --- | ---: | ---: | ---: |
| [Line LU-SGS](../TestCases/cuda_line_check.cu)，块三对角与单点混合，独立稠密参考解 | 6 | 2.23 × 10⁻¹⁶ 以下 | 0 |
| [三角 Jacobi](../TestCases/cuda_jacobi_check.cu)，每个方向 1～4 次扫掠，检查前代结果保留 | 72 | 1.67 × 10⁻¹⁶ 以下 | 0 |
| [重叠 Schwarz](../TestCases/cuda_ras_check.cu)，检查一环邻接、非空子域及核心回写 | 19 | 8.89 × 10⁻¹⁶ 以下 | 0 |

[自适应隐式迭代计时](GPU.md#自适应隐式迭代计时)列出重启 FGMRES 配合 Jacobi 和分区 ILU(0) 的 1、2、4 卡加速比、效率及达到同一密度残差降幅的耗时。千万点 ILU(0) 在第 20 步完成后触发不同的下一步 CFL 判断，复算过程见该节。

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

## 16. 后续开发计划

优先级和难度为工程建议。实测结果见第 14、15 节。

| 优先级 | 工作项 | 当前状态 | 难度估计 | 主要价值与验收重点 |
| --- | --- | :---: | :---: | --- |
| P0 | 入口剖面文件 | ❌ | 中 | 支持非均匀来流及湍流剖面 |
| P1 | 跨分区全局 LU-SGS | ❌ | 高 | 多卡使用分区内求解，跨区耦合由外层 FGMRES 保留 |
| P1 | 几何多重网格 | ❌ | 高 | 检查层间守恒、限制和延拓 |
| P1 | 不可压缩 NS | ❌ | 高 | 覆盖低速黏性内外流 |
| P1 | 不可压缩 RANS-SA | ❌ | 高 | 验证单方程湍流输运和壁面处理 |
| P1 | 不可压缩 RANS-SST | ❌ | 高 | 验证双变量输运和近壁处理 |
| P1 | 动网格 | ❌ | 高 | 验证运动网格的几何守恒 |
| P1 | 旋转参考系 | ❌ | 高 | 接入旋转源项与参考系变换 |
| P1 | 双时间步重启 | ❌ | 中 | 重启后与连续推进的历史场对照 |
| P2 | 重叠网格 | ⚠️ | 高 | GPU 挖洞与供体搜索、动态连接、跨网格守恒校核仍待开发 |
| P2 | 多机多卡 | ❌ | 高 | 多进程通信和跨节点扩展效率 |
| P2 | 转捩模型 | ❌ | 高 | 核对转捩位置与附加方程 |
| P2 | LES | ❌ | 高 | 验证非定常统计量及亚格子模型 |
| P2 | DES | ❌ | 高 | 验证 RANS 与 LES 的切换 |
| P2 | DDES | ❌ | 高 | 验证边界层屏蔽函数 |
| P2 | IDDES | ❌ | 高 | 验证近壁长度尺度和混合区域 |

核对具体配置时，可查阅 [求解器与时间推进检查](../Common/src/CConfig.cpp)、[物理模型与边界检查](../SU2_CFD/src/solvers/CEulerGPU.cpp) 和 [GPU 迭代实现](../SU2_CFD/src/solvers/CEulerGPU.cu)。
