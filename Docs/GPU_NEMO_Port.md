# NEMO 双温流动的 GPU 求解与验证

`gpu-nemo` 基于 SU2 8.6.0 的 `feature/gpu` 分支。这里说明直接求解器 `NEMO_EULER` 和 `NEMO_NAVIER_STOKES` 的范围。设备上保留每个节点的组分分密度、动量、总能量和振动电子能量。二维有 `nSpecies + 4` 个守恒量，三维有 `nSpecies + 5` 个。求解采用 FP64。

对已经支持的配置，一次迭代中的状态恢复、化学反应、能量交换、空间离散、物理时间项、隐式装配、线性求解、解更新和节点统计都在设备上进行。主机仍负责输入、网格与边界拓扑、物性表准备、调度、MPI 操作、部分标量统计和写文件。这里的 GPU 常驻指迭代状态和大数组常驻，含义不延伸到整个 SU2 的预处理和后处理。

2026-12-29 更新见[双卡通信、Full-MG、限制器和性能验证](GPU_NEMO_P0_P1.md)。原生 AIR-5 的[长程守恒和强扩展](GPU_NEMO_Scaling.md)与[弱梯度限制器](GPU_NEMO_Limiter.md)另列。以下带日期的历史记录保留各次测试当时的覆盖范围。

## 如何使用

先在原 CPU 算例上确认气体模型、组分次序、初场和边界一致。在双精度 CUDA 构建中同时打开以下两个选项。

```ini
ENABLE_CUDA= YES
CUDA_FLOW= YES
```

只打开 `ENABLE_CUDA` 走通用的 GPU 线性求解路径。要跑原 CPU，请将两个选项都设成 `NO`，或使用未添加这些选项的原版配置。查看启动日志的 `[CUDA_NEMO] PCI=` 行，确认物理卡地址、气体、冻结状态、节点数、通量、显隐式和维度。隐式日志另有线性方法、预条件、窗口、归约方式与暂存字节数。不要用设备在进程内的逻辑编号推断物理卡号。

下面是原生 AIR-5 隐式迎风算例的**配置片段**，需配合已有的来流、网格和物理边界。两个 `NEMO_MUSCL_*` 选项在 CPU 和 GPU 都有效。为便于与未改动 SU2 比较，两项默认关闭。以下片段启用两项来减轻零组分和激波区的数值敏感性。

```ini
SOLVER= NEMO_EULER
MATH_PROBLEM= DIRECT
FLUID_MODEL= SU2_NONEQ
GAS_MODEL= AIR-5
GAS_COMPOSITION= (0.77,0.23,0,0,0)
FROZEN_MIXTURE= NO
REF_DIMENSIONALIZATION= DIMENSIONAL
INIT_OPTION= TD_CONDITIONS
CONV_NUM_METHOD_FLOW= AUSM
MUSCL_FLOW= YES
NUM_METHOD_GRAD= GREEN_GAUSS
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
NEMO_MUSCL_POSITIVITY= YES
NEMO_MUSCL_PRESSURE_JACOBIAN= YES
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= LU_SGS
LINEAR_SOLVER_ITER= 25
LINEAR_SOLVER_ERROR= 1E-10
CFL_NUMBER= 2.0
CFL_ADAPT= NO
HISTORY_OUTPUT= (ITER, RMS_RES, RMS_RES_PER_VOLUME, LINSOL, CFL_NUMBER, FLOW_ITER_TIME)
HISTORY_WRT_FREQ_INNER= 1
OUTPUT_PRECISION= 16
ENABLE_CUDA= YES
CUDA_FLOW= YES
```

## 能力与限定条件

✅ 表示有设备实现并完成代表性对照。⚠️ 表示有条件或只做了部分验证。❌ 表示此路径不可用。各行独立描述能力，不能由一行的通过推导出所有组合都已验证。

| 求解环节 | 状态 | 范围 |
|---|:---:|---|
| 直接有限体积 | ✅ | 单区、静止二维或三维网格、SI 量纲。支持 Euler 和层流 Navier–Stokes，二维可用轴对称源项 |
| SU2_NONEQ | ✅ | 原生 `ARGON`、`N2`、`AIR-5`、`AIR-7`。复用 SU2 物性、能级、速率参数和碰撞数据，按气体模型恢复温度、压力、声速和比热 |
| AIR-5 外部动力学表 | ⚠️ | [仅替换动力学](GPU_NEMO_AIR5_Kinetics.md)支持显式推进。配套[双温热力学与能量源项](GPU_NEMO_AIR5_Thermal.md)可用显式或隐式 Euler，限中性无黏 AIR-5、一阶 AUSM。默认 NATIVE 不变。 |
| 化学与能量 | ✅ | 冻结或有限速率、反应生成率、振动平动松弛、振动电子能量源、源项限幅。冻结组成时仍可发生模态能量交换 |
| 原生输运 | ✅ | Wilke、Sutherland、Gupta–Yos，含黏性应力、组分扩散与焓输运、双温导热。原生 AIR-7 黏性流沿用 CPU 的 Gupta–Yos 限定 |
| Mutation++ | ⚠️ | 可选构建，所列双温模型支持显式与[隐式 Euler](GPU_NEMO_Mutation_Implicit.md)。机理、输运和催化壁仍有限制 |
| 对流通量 | ✅ | `AUSM`、`AUSMPLUSUP2`、`AUSMPLUSM`、`ROE`、`MSW` 和 `LAX-FRIEDRICH`。后者为中心格式 |
| 迎风重构 | ✅ | 一阶与 MUSCL 二阶、MUSCL 渐进、Green–Gauss、加权最小二乘和独立最小二乘重构梯度。支持原版及组分保正算法 |
| 限制器 | ✅ | 不限制、Barth–Jespersen、Venkatakrishnan、Wang、Nishikawa R3/R4/R5、Van Albada 边限制，以及壁距和尖边修正。后两者用初始化阶段准备的距离 |
| 基本边界 | ✅ | Euler 滑移壁、对称面、远场、超声速入口与出口、内部监测面、指定出口压力和 `GRAVITY_FORCE` 出口高程修正。超声速入口须给出完整组分及所需温度 |
| 黏性边界 | ✅ | 非催化定热流、等温壁、Smoluchowski–Maxwell 滑移。等温催化可用完全催化或显式部分催化，取决于气体模型 |
| 催化与电离 | ❌ | 原生 AIR-7 催化、催化定热流、隐式部分催化，以及 `IONIZATION= YES` 时的温度壁不具备完整的原生 NEMO 对照。请勿以非催化或定温替代所要求的物理条件 |
| 周期 | ⚠️ | 平移配对、守恒量、周期体积、梯度、限制器、残差和线性接口。需要一一对应。原版 NEMO 拒绝旋转周期，分支 CPU 修正了将纯平移误判成旋转的路径 |
| 时间推进 | ✅ | 稳态局部步长、固定及自适应 CFL、直接物理步、双时间步 BDF1/BDF2、显式 Euler、多级 RK、经典 RK4、原生和 Mutation++ 隐式 Euler |
| 线性求解 | ✅ | FGMRES、重启 FGMRES、BCGSTAB、CG、SMOOTHER。可用零容差关闭常规早停。支持柔性外迭代中的 BCGSTAB 或 SMOOTHER 内迭代。一般非对称流动矩阵不宜盲选 CG |
| FGCRODR | ⚠️ | CUDA 12.8 及以上且构建检测到 cuSOLVER。设备计算小型特征问题，MPI 共享同一个回收子空间。上限 200 列，普通 FGMRES 窗口上限 1,000 列 |
| 预条件 | ✅ | `NONE`、块 Jacobi、按原局部编号分层的块 LU-SGS、ILU(k) 与 LINELET。LU-SGS 使用 `SU2_CUDA_LU_SGS=LEVEL`。多分区 LU-SGS 在前扫后交换分区结果，回扫包括跨区上三角块。ILU 和 LINELET 使用分区内因子，外层矩阵乘保留跨区耦合 |
| 非线性与多重网格 | ⚠️ | Newton–Krylov 矩阵自由乘积、启动与内求解。另有几何多重网格的各层平滑、限制、粗网格强迫、延拓、修正及 Full-MG 启动。网格层次和循环计划由主机建立。不要将两个途径的单独验证视为联合求解验证 |
| MPI | ⚠️ | 每个 MPI 进程一张物理卡。默认 `SU2_CUDA_COMM=HOST` 使用主机中转。`MPI_DIRECT` 要求运行库确认支持 CUDA。可选 `NCCL` 在同一计算流上交换设备数据。同机 2 张物理卡已核对三种后端，跨主机未测。详见[双卡结果](GPU_NEMO_P0_P1.md) |
| 输出 | ✅ | 原有 RMS、MAX、各组分及两种能量的[首步相对单位体积残差](ResidualPerVolume.md)、力和力矩、热流、摩擦、重启和双精度场。常规监控传回统计量，完整场由输出回调按需取回 |
| 仍有限制 | ❌ | 单进程控制多卡、旋转周期、动态网格、运动坐标系、多区耦合、NEMO 湍流和转捩、通用亚声速入口、壁面函数、伴随与自动微分、PaStiX 外部直接求解和常规流动路径的 AmgX 均未纳入此实现 |

[块预条件器](../SU2_CFD/src/solvers/nemo_block_solve.cuh)保留原始局部编号和每个分量的 FP64 求和顺序。LU-SGS 和 ILU 的前后扫将同一行分给一个线程组，依赖层之间用协作网格屏障。ILU 的因子构造将同一块的不同元素分给同一个线程块。启动时依据两次扫掠和因子构造各自的寄存器、共享内存及设备驻留上限选网格，宽层采用跨步循环。`SERIAL` 保留一线程一行的实现，各行仍按依赖分层并行。

CPU 的 NEMO MPI 隐式路径在 `NONE`、`IDENTITY` 和 `Q_IDENTITY` 下增加了一次线性右端项的邻区同步。原流程清空了邻区向量，单位预条件又跳过了通常伴随预条件的通信。当初解为零时，首个 Krylov 向量直接来自右端项，第一次矩阵乘会漏掉邻区贡献。这一修正仅在 NEMO、多进程、上述三种选择同时满足时生效。

`Q_JACOBI`、`Q_LU_SGS`、`Q_IDENTITY` 在 NEMO 中依次等价于 `JACOBI`、`LU_SGS`、`IDENTITY`。原版 `CNEMOEulerSolver` 创建稀疏矩阵时没有打开量化，分支 GPU 也保留 FP64 块，接受这些输入并明确打印 `quantization=OFF`。不能用这三个名称推断显存节省。

CPU 入口也存在适用边界。例如 `CNEMOEulerSolver::BC_Inlet` 和 `CNEMONSSolver::BC_HeatFluxCatalytic_Wall` 在原版中直接报错，不能把绕过这些检查称作完成了相应物理模型。额外的体力、外部源项、流固/热耦合、自定义 Python 物理源项等未接入常驻求解器。各分区需要非空的本地节点和边，局部点、边索引采用 32 位。

## 黏性组分梯度与催化壁焓

两项修复在 CPU 与 CUDA_FLOW 中默认启用。需要复现此前的算例时，可以分别打开[配置模板](../config_template.cfg)中的对照开关。两项均设为 `YES` 会恢复这两处的旧行为。

```ini
NEMO_LEGACY_SPECIES_GRADIENT= NO
NEMO_LEGACY_MPP_WALL_ENTHALPY= NO
```

| 选项 | 默认 `NO` | 对照 `YES` |
|---|---|---|
| `NEMO_LEGACY_SPECIES_GRADIENT` | 黏性 Green–Gauss 已生成质量分数梯度，直接用于扩散和催化壁热流。加权最小二乘从分密度梯度转换一次 | 将 Green–Gauss 生成的梯度也按分密度梯度处理，复现重复转换 |
| `NEMO_LEGACY_MPP_WALL_ENTHALPY` | CPU 催化壁残差使用该节点缓存的焓。GPU 输出快照按顶点分密度、T 和 Tve 刷新 Mutation++ 后计算焓 | 恢复 CPU 壁面残差与 GPU 快照读取宿主混合物上次状态的逻辑，可能产生错误的壁面热流 |

[梯度类型判断](../Common/include/CConfig.hpp)取决于物理梯度 `NUM_METHOD_GRAD`，独立的 MUSCL 重构梯度不决定传输通量的转换方式。[CPU 扩散](../SU2_CFD/src/numerics/NEMO/NEMO_diffusion.cpp)和[CUDA 扩散](../SU2_CFD/src/solvers/nemo_diffusion.cuh)同时保留沿边修正，未修正面及给定外态边界也按相同约定处理。组分扩散通量还进入总能、振动能及相关隐式矩阵项。输出时的[主机热流](../SU2_CFD/include/solvers/CFVMFlowSolverBase.inl)和[设备热流积分](../SU2_CFD/src/solvers/nemo_loads.cuh)遵循同一梯度约定。

Mutation++ 的组分焓接口使用内部状态。[CPU 壁面残差](../SU2_CFD/src/solvers/CNEMONSSolver.cpp)复用 SetPrimVar 保存的焓。[GPU 快照](../SU2_CFD/src/solvers/CNEMOGPU.cpp)在已有输出数据上按催化壁顶点恢复状态，未增加每步体场回传。独立的内部面焓对照 `SU2_NEMO_MPP_FACE_ENTHALPY` 保留原有设置。

### 回归测试

- [CPU 解析测试](../UnitTests/SU2_CFD/solvers/CNEMOEulerSolver_tests.cpp)用 `test_driver '[Diffusion]'` 运行。[CUDA 解析测试](../UnitTests/SU2_CFD/fluid/cuda_nemo_points.cpp)用 `test_driver '[.cuda-nemo-diffusion]'` 运行。两种方法都在非正交面上检验非零密度、组分梯度和零净扩散质量通量。CUDA 还检查总能、振动能和选定的温度雅可比项。
- [CPU/GPU 流场回归](../TestCases/cuda_nemo_regression.py)包含 `closed_ns_{gg,wls}_{2d,3d}`。使用双温反应 AIR-5、相同非均匀初场、封闭对称边界、固定物理时间步 1 ns。按独立网格对偶体积积分，逐步检查总质量、氮元素质量、氧元素质量和总能量。10 步中任一相对漂移达到 1e-11 即失败。反应时单个组分质量和振动能可以变化。
- 编入 Mutation++ 并指定 `--mpp` 时增加 `mpp_wall_{gg,wls}_{partial,super}`。逐顶点比较 `Heat_Flux`，同时检查独立计算的总热流和热流峰值历史。单项可用 `--case mpp_wall_gg_partial` 选择。

2026-12-28 在 RTX 6000D 物理 GPU 5 上的 26 组短程对照全部通过。非正交面解析组分通量为 0.001764，旧 Green–Gauss 在沿边修正后得到 0.0013264，新实现与解析值一致。二维 air_5 等温催化壁四组的第 5 步最大热流差除以 CPU 峰值从 0.634%～7.681% 降到 7.91e-13 以内。四组封闭流场的两个后端最大相对漂移小于 8.04e-18，采用长双精度累加。上述结果验证短程数值行为，未评价长期收敛或多卡通信。

## 热化学与输运的实现

- [原生数据准备](../SU2_CFD/src/fluid/CNEMOGasTable.cpp)在初始化时以 CPU 库的组分次序生成只读参数。迭代使用[设备热化学](../SU2_CFD/include/fluid/cuda/NEMOThermochemistry.cuh)和[输运函数](../SU2_CFD/include/fluid/cuda/NEMOTransport.cuh)，不对每个网格点调用主机气体库。
- [Mutation++ 数据准备](../SU2_CFD/src/fluid/CNEMOMutationTable.cpp)读取混合物、RRHO 振动与电子态、质量、配分数据、反应和第三体效率。可反应机理需要受支持的 Arrhenius 速率、每侧至多 3 个参与项、至多 100 条反应、每组分至多 24 个振动模态。初始化阶段构建碰撞积分近似表，覆盖 50 至 80,000 K。设备查询及组分和模态计算见 [NEMOMutation.cuh](../SU2_CFD/include/fluid/cuda/NEMOMutation.cuh)。
- 带 Mutation++ 的构建支持 Euler 二维 1–15 种、三维 1–14 种，黏性二维 1–13 种、三维 1–12 种。这是原始变量静态容量 25 的上限。组分数在范围内仍需核对热力学数据库、机理与输运兼容性，不能把维数覆盖当作任意机理验证。
- 外部库支持 Wilke 和 Chapman–Enskog 输运。所测库版本可用 Gupta–Yos 黏度，缺少对应的导热算法。单组分取零扩散系数，纯 N₂ 的原始外部库有 0/0 的情况。无电子极限下，外部库个别高温纯 CO₂ 样本会返回非有限电子导热贡献。单点验证对这些样本单独核查重粒子项，不能报告为与 NaN 相等。
- `SU2_NEMO_MPP_FACE_ENTHALPY=REFERENCE` 为默认值，复现原 CPU 数值通量读取的初始化混合物焓。`LOCAL` 用局部热力状态，改变了离散取值，必须单列。`SU2_NEMO_STRICT=1` 可在非物理解恢复失败时终止。通常按 CPU 的状态处理逻辑恢复，日志的 `restored`、`equilibrated`、`clipped` 和 `fallback` 需要与残差一起检查。

### Mutation++ 隐式推进

设置 `TIME_DISCRE_FLOW=EULER_IMPLICIT`。CPU 和 CUDA 使用一致的二阶差分规则计算组分及振动电子能源项偏导，再通过双温反演的链式法则组装守恒变量雅可比。冻结组分时仍计算振动弛豫。测试入口、数值限制和结果见[隐式推进说明](GPU_NEMO_Mutation_Implicit.md)。下文历史气体矩阵中的 96 项仍是显式测试。

### 电离气体的面状态

原生 AIR-7 和 Mutation++ 的电子能量定义有差别。[边界状态](../SU2_CFD/src/solvers/nemo_boundary.cuh)和[特征通量](../SU2_CFD/src/solvers/nemo_convection.cuh)共用面能量计算。原生 `ComputeMixtureEnergies` 对所有重粒子按转动自由度计算平动和转动能，电子平动能进入振动电子能方程。Mutation++ 的双温模型还将这一贡献计入总内能。不能直接用温度反演时存下来的 `Cvtrs` 代替原生混合物能量，AIR-7 最后一种重粒子 NO⁺ 对应的取值范围有区别。比热比按原始 `ComputerhoCvtr` 的循环范围计算。

本次也修正了 CPU 对照中影响可重复性的面状态问题。Roe、MSW 和 Lax 使用自己的气体对象。若只提供振动电子温度，刚创建的 Mutation++ 对象仍可能带着零组分密度和零平动温度。在显式 `air_11` 的 Roe、MSW 算例中，第一次取组分能量就得到了非有限值。MSW 还会连续取两个指向同一组内部数组的引用。

- [ComputeFacePressureDerivatives](../SU2_CFD/src/fluid/CNEMOGas.cpp) 用当前面的组分密度和两个温度更新对象，立即消费组分模态能量，再处理另一个面。压力导数使用当前状态的电子密度和温度，显式初始化原重粒子循环未赋值的槽。中性气体不再计算可能产生 `0/0` 的电子修正。
- 保留 SU2 已有的重粒子循环范围和近似线性化。这里验证的是与该离散实现的一致性，不等同于给电离等离子体导出了新的精确雅可比。
- [单元测试](../UnitTests/SU2_CFD/solvers/CNEMOEulerSolver_tests.cpp)交替计算两个面，再次计算第一个面，对照全部导数，另查电子密度的倍增关系与零振动热容的中性极限。旧程序在首步退出时，报告中明确使用修正后的分支 CPU 基线。

## 多进程与通信

每个 MPI 进程持有本地网格、状态、稀疏块和一份物性参数。求解器在同一节点按 MPI 本地序号选择设备。如果调度系统已经让每个进程只看到一张卡，直接使用该设备。生产程序会核对本机各进程的设备 UUID，拒绝重复占用同一张物理卡。每个进程设置 `SU2_CUDA_GPUS=1`。

`SU2_CUDA_COMM` 在所有进程上必须一致。`HOST` 通过锁页内存和 MPI 中转，`MPI_DIRECT` 用能识别 CUDA 指针的 MPI。编译时指定 `-Dcuda-nccl-root=/path/to/nccl`，运行时可设 `SU2_CUDA_COMM=NCCL`，NCCL 需要支持点对点的版本。节点、线性列、MUSCL 的两侧标志和周期数据走分组发送与接收。Krylov 内积与步长等归约使用双精度集合操作，FGCRODR 的回收变换由根进程广播。NCCL 和打包、解包核使用同一 CUDA 流，避免中途等待主机。MPI 仍负责初始化、控制参数和主机监控数据。使用 NCCL 不保证更改分区和进程数后位级相等。

在同一台主机上复验多卡时，给 `cuda_nemo_regression.py` 指定 `--mpiexec mpiexec --transport HOST`，再用 `--device` 和 `--pci` 各传入逗号分隔的设备 UUID 和 PCI 地址。进程数由清单长度确定，CPU 参考使用相同的进程数并隐藏 GPU。每种通信方式需要独立输出目录。程序核验实际通信日志和 PCI 地址集合。设备数量、软件版本和 MPI 归约树变化后，应先做容差对照。

## 从初场到输出

1. [主机入口](../SU2_CFD/src/solvers/CNEMOGPU.cpp)逐层核对求解选项，构造有向邻接、壁面和外部状态、分区及周期映射，上传气体参数与初始守恒量。诊断输出提供真实的求解路径。未支持的组合应明确终止，不应在计时中悄悄退回 CPU。
2. [设备步进](../SU2_CFD/src/solvers/CNEMOGPU.cu)维护新旧解、时间层、热力学状态和工作区。按守恒量反解双温和导数，形成 [MUSCL 左右状态](../SU2_CFD/src/solvers/nemo_reconstruction.cuh)。[对流](../SU2_CFD/src/solvers/nemo_convection.cuh)、[黏性和热壁](../SU2_CFD/src/solvers/nemo_viscous.cuh)、[轴对称源](../SU2_CFD/src/solvers/nemo_axisymmetric.cuh)及反应源共同决定节点残差。
3. 显式法按级更新。隐式法使用[面雅可比](../SU2_CFD/src/solvers/nemo_jacobian.cuh)、局部伪时间对角块和边界约束形成[块系统](../SU2_CFD/src/solvers/nemo_implicit.cuh)。设备上执行矩阵向量乘、预条件、Krylov 迭代和解更新。可选 [ILU](../SU2_CFD/src/solvers/nemo_ilu.cuh)、[LINELET](../SU2_CFD/src/solvers/nemo_linelet.cuh)、[FGCRODR](../SU2_CFD/src/solvers/nemo_gcrodr.cuh)、[Newton–Krylov](../SU2_CFD/src/solvers/nemo_newton.cuh)与[几何多重网格](../SU2_CFD/src/solvers/nemo_multigrid.cuh)各有独立实现。
4. [分区交换](../SU2_CFD/src/solvers/nemo_exchange.cuh)同步求解所需的邻区值和归约标量。[周期边界](../SU2_CFD/src/solvers/nemo_periodic.cuh)合并贡献和约束重复行。多进程时迭代次数、收敛状态和退出决定必须在所有分区一致。相同设备、程序、网格编号和启动参数下的位级核验见[确定性归约](GPU_NEMO_FGMRES.md)。
5. 设备计算[壁面积分](../SU2_CFD/src/solvers/nemo_loads.cuh)，主机组合标记、投影力系数和合并 MPI 统计。体场、表面和重启文件按 SU2 输出时点同步。普通分析面只回传标量。自定义节点输出和逆设计会增加场同步。仅统计迭代时请使用 `HISTORY_WRT_FREQ_INNER=1` 并累加 `FlowIterTime(s)`，不要拿含网格初始化及写文件的进程用时替代。

### 压力出口、限制器和重启

`MARKER_OUTLET` 使用局部总速度对应的马赫数。亚声速分支保留向外传播的声学不变量，并施加指定背压。`GRAVITY_FORCE= YES` 时，按 CPU 的 `BC_Outlet` 公式先减去末坐标乘标准重力加速度，再除以参考压力。静止网格的这一步在打包出口数据时完成。超声速分支向外推整个流场。原生 `CSource_NEMO` 没有随该选项加入体积重力源，不能用它模拟带全场重力源的流动。

默认 `NEMO_LIMITER_REGULARIZATION=NO` 保留原算法。近常量方向的逐点系数对舍入敏感时，可在 CPU 和 GPU 同时设置 `NEMO_LIMITER_REGULARIZATION=YES`。该选项改变弱梯度处的限制因子，适用范围和误差见[限制器对照](GPU_NEMO_Limiter.md)。

原有 `LIMITER` 字段保留了单组分历史标签，依次对应原始量数组最前面的几个槽。例如 AIR-5 二维的旧 `Limiter_Momentum_x` 读取的是组分 1 的限制器。查看 NEMO 二阶重构请使用以下配置。

```ini
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE, NEMO_LIMITER)
```

`NEMO_LIMITER` 输出各组分密度、平动温度、振动电子温度、速度、压力、混合物密度、焓、声速、两种体积热容对应的限制因子和逐点最小值。也可单独请求 `NEMO_LIMITER_MIN`。流场在边上取两个端点最小值，再应用可选的组分保正投影。该输出只适用于使用节点模板限制器的迎风 MUSCL，Van Albada 的边限制和组分保正投影没有等价的单节点值。只在请求这些字段或兼容组 `LIMITER` 时保存各分量供输出。

[重启读取](../SU2_CFD/src/solvers/CSolver.cpp)对文本和二进制文件都直接使用完整路径。回归覆盖嵌套目录，避免较长的算例路径在读取前被定长文件名缓冲区截断或中止。`--restart` 使用上一侧输出的文件，BDF2 同时传递两个物理时间层。

### 内部监测面与分析面

内部监测面由网格文件中的实际面单元定义。以下示例用网格中名为 `plane` 的内部切面统计质量流量。该面不参与物理边界通量、边界时步、壁面载荷或边界梯度修正。它不截断原来的网格邻接，也不施加壁面条件。质量流量的符号由网格法向决定。

```ini
MARKER_INTERNAL= (plane)
MARKER_ANALYZE= (plane)
MARKER_ANALYZE_AVERAGE= MASSFLUX
HISTORY_OUTPUT= (ITER, RMS_RES, LINSOL, CFL_NUMBER, FLOW_COEFF, FLOW_ITER_TIME)
```

若要分别检查入口与出口，可改成 `MARKER_ANALYZE= (exit,inlet)`，在历史输出列表中追加 `FLOW_COEFF_SURF`。两个标记的顺序会影响压差。除了 `MASSFLUX`，还可指定面积加权 `AREA`。注意 `Avg_Temp` 与总温、总压遵循原版 `CFlowOutput` 的诊断公式，使用配置气体常数与比热比。要观察双温非平衡本身，应另看流场的平动温度和振动电子温度。

[表面积分内核](../SU2_CFD/src/solvers/nemo_loads.cuh)按标记对归属本分区的节点作两级双精度归约。轴对称面使用与 CPU 相同的轴线修正。每个分析标记在每个进程传回 13 个双精度积分量，共 104 字节。[输出模块](../SU2_CFD/src/output/CFlowOutput.cpp)沿用原有跨分区合并、量纲换算和派生量。此字节数仅指分析面积分。气动力、残差、写文件等仍有各自的数据传输。自定义节点输出和逆设计仍可能需要完整场。

### 线性迭代预算与 Full-MG 启动

- `LINEAR_SOLVER_ERROR= 0` 关闭普通容差早停。零右端、精确解和 Krylov 退化有独立处理，不能保证任意系统一定完成指定步数。回归选择非零右端的 AIR-5 算例，分别检查 FGMRES、重启 FGMRES、FGCRODR、BCGSTAB、CG 与 SMOOTHER 的迭代计数。历史量 `LinSolRes` 与重新计算的真实残差有区别。原版零容差 SMOOTHER 的最后一次解更新后没有再更新残差向量。
- `MGCYCLE= FULLMG_CYCLE` 在活跃粗层完成平方和归一化和开方，残差供启动晋级和历史输出共用。启用 `MG_SMOOTH_EARLY_EXIT` 时复用平滑器已归约的结果。粗层的监测值沿用 CPU 最后一次平滑时的原始量。第 0 层在循环结束后重新恢复原始量。
- 进入细层时从上一层的实际 CFL 开始爬升。最后一次恢复目标值时重新启用自适应，每个粗层按本层线性收敛情况和节点松弛量调整 CFL。达到上下限时应用多重网格比例。只有第 0 层跟踪非线性残差历史。
- 首次层间传递后的状态恢复可以使用原有旧解。粗网格修正量暂存于已使用完的粗层残差缓冲区，不再覆盖旧解。严格模式仍会报告非法状态。
- 原版 NEMO 的 Euler 壁面多重网格投影混用了原始量和守恒量下标。默认分支按组分数定位动量。使用 `SU2_NEMO_MG_LEGACY_WALL=1` 仅复现旧投影的下标，不保证复现原版对非法状态的后续处理。旧投影可能改写能量，三维算例尤其需要查看非物理点警告。

### 诊断和对照开关

| 环境变量 | 作用 |
|---|---|
| `SU2_CUDA_FGMRES_REDUCTION=DETERMINISTIC` | NEMO 默认采用两级固定树。`ATOMIC` 保留同一二进制内的原子累加对照 |
| `SU2_NEMO_BLOCK_SOLVE=AUTO` | 具备协作启动能力和可驻留网格时用 `COOPERATIVE`，否则使用 `SERIAL`。显式指定 `COOPERATIVE` 但运行条件不满足时会明确报错 |
| `SU2_NEMO_LINEAR_REPORT=1` | 打印线性迭代及残差、空间重构和守恒诊断。计时前取消该环境变量 |
| `SU2_NEMO_OUTPUT_REPORT=1` | 记录完整场回传时点，以及分析面所在层、标记数和积分量字节数 |
| `SU2_NEMO_OUTPUT_EVERY_STEP=1` | 仅供稳态 CUDA 回归使用，强制包含索引 0 的场输出。逐步校验独立运行，避免污染性能统计 |
| `SU2_NEMO_MG_LEGACY_WALL=1` | 对照旧的多重网格壁面分量索引。通常应按组分数确定动量起始位置 |
| `SU2_CUDA_GPUS=1` | 每个进程只使用一张卡。多进程要分别分配设备，保持每个进程的物理设备唯一 |

## 构建与复验

下面的示例使用已备齐依赖的源码树、Meson、Ninja 和装有 NumPy 的 Python。`sm_120` 用于本次实测卡。更换设备时要同时更改目标架构、UUID 和 PCI 地址。默认 CPU 测试无需设备，GPU 测试需显式启用并指定一张设备。

```bash
meson setup build-nemo --buildtype=release -Dwith-mpi=disabled -Dwith-omp=true \
  -Denable-cuda=true -Dcuda-arch=sm_120 -Denable-tests=true \
  -Denable-nemo-gpu-tests=true -Denable-nemo-wedge-tests=true
ninja -C build-nemo SU2_CFD/src/SU2_CFD UnitTests/test_driver UnitTests/nemo_wedge_reference
export CUDA_VISIBLE_DEVICES=GPU-53218074-1851-bf22-4336-746561194348
export SU2_NEMO_TEST_PCI=0000:1f:00.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SU2_CFD="$PWD/build-nemo/SU2_CFD/src/SU2_CFD"
build-nemo/UnitTests/test_driver '[NEMO]'
build-nemo/UnitTests/test_driver '[.cuda-nemo]'
meson test -C build-nemo --no-rebuild --suite nemo-wedge-reference
meson test -C build-nemo --no-rebuild --suite nemo-gpu
python3 -B TestCases/cuda_nemo_regression.py --binary "$SU2_CFD" \
  --restart --parity --archive-root run-nemo
```

- [综合回归](../TestCases/cuda_nemo_regression.py)自动生成网格和配置，逐项检查 CPU 和 GPU 输出变量、历史、线性迭代数、目标设备与后端。`--restart` 另查 CPU 写入 GPU 续算和 GPU 写入 CPU 续算。`--case` 可重复指定。`--time-combinations` 增加双时间步、直接物理时间、重启、轴对称、热壁、周期与多重网格交叉测试。`--outlets` 增加亚声速背压、超声速外推、重力修正与多种气体出口。`--spatial` 增加梯度组合、全部限制器、单独输出最小值以及含电离组分的通量。`--blocks` 增加 18 个协作式与串行块预条件对照，逐项检查相同设备上两条路径的二进制场、非计时历史和 Krylov 诊断。没有相应 cuSOLVER 接口时，单独运行脚本需加 `--omit-fgcrodr`。
- 配置 `-Denable-mpp=true` 后，设置外部库的 `MPP_DATA_DIRECTORY`，给脚本增加 `--mpp`。带库的测试程序还可用 `'[.nemo-mutation-host]'` 检查主机对照。生产 MPI 构建另设 `-Dwith-mpi=enabled`。本页回归命令使用支持 `-t 1` 的单进程版本。
- [压缩楔回归](../TestCases/nemo_wedge/wedge_regression.py)用独立的[前缘参考程序](../TestCases/nemo_wedge/reference/reference.cpp)检查激波角、前缘位置、压力及网格加密趋势。`meson test -C build-nemo --no-rebuild --suite nemo-wedge` 运行长程用例。性能和重复性另用 [fgmres_repeat.py](../TestCases/nemo_wedge/fgmres_repeat.py) 检查。

### 气体与通量交叉回归

`--gas-matrix` 单独运行气体、通量、维度、方程和时间推进的笛卡尔积。每项 5 步、CFL 0.02，网格和初场由脚本生成。此处用小 CFL 检查装配和更新，不能替代长期收敛试验。运行前指定上文中的 GPU UUID、PCI 地址及两个可执行程序的绝对路径，Mutation++ 另需 `MPP_DATA_DIRECTORY`。

```bash
python3 -B TestCases/cuda_nemo_regression.py --binary "$SU2_CFD" \
  --gas-matrix --out matrix-native
python3 -B TestCases/cuda_nemo_regression.py --binary "$SU2_CFD_MPP" \
  --gas-matrix --mpp --out matrix-mpp
```

- 原生 192 项，ARGON、N2、AIR-5、AIR-7 分别组合六种通量、二维及三维、Euler 及层流、显式及隐式 Euler。隐式使用 FGMRES 和 LU-SGS。AIR-7 打开电离，黏性壁为零热流壁。
- Mutation++ 96 项，选取 air_5 的两种输运设置、air_11 和冻结 CO2_8，均为显式。Euler 不使用黏性输运，两个 air_5 设置在 Euler 中不代表两种不同物理模型。
- `summary.json` 记录程序哈希、设备、各物理量归一化差、残差及用时。每个量在每个输出时刻按全场最大绝对差除以 `max(1, max(abs(CPU)))`，再跨时刻取最大值。该量与压缩楔报告中逐点计算的相对压力误差定义不同。

### 限制器原始系数和物理场

`--spatial` 同时测试均匀来流和非均匀脉冲。两端读取同一份数值内容的初始数据，脚本逐字节核对脉冲重启文件。严格对照保留每个系数的原始误差。若输入近乎均匀，邻点差值和梯度投影会同时接近零。极小的状态扰动可能明显改变系数，而该系数与重构增量的乘积仍很小。可按下列方式检查。

```bash
python3 -B TestCases/cuda_nemo_limiter_audit.py --binary "$SU2_CFD" \
  --archive spatial-run --out sensitivity
```

`spatial-run` 为单进程 `--spatial` 的输出目录。脚本离线读取已有 CPU、GPU 输出，单独检查物理场、历史和线性迭代计数。对均匀来流另用 CPU 将来流压力改成相邻的两个双精度数，比较各自的最大差与节点编号。报告 `sensitivity.json` 保留所有超过原阈值的字段，不会改写综合回归的判定。相同模板的算子检查用 `test_driver '[.cuda-nemo-limiter]'`，在两端给定相同原始变量、坐标、梯度和邻接关系，系数与边因子允许绝对差 2×10⁻¹³。

### 主机 Green–Gauss 宽变量修复

三维 air_11 需要 22 个原始量梯度，旧主机循环用 20 个槽的局部数组暂存通量。现在[每次就地使用一个标量](../SU2_CFD/include/gradients/computeGradientsGreenGauss.hpp)，保留原有分量次序。[回归](../UnitTests/SU2_CFD/gradients.cpp)同时检查 22 分量整体和从第 20 号槽开始的子区间，确认低编号分量未被覆盖。另对主机 NEMO 求解和数值通量相关编译单元启用 AddressSanitizer 和 bounds 检查，二维及三维 air_11 黏性流共 12 项完成。该检查不覆盖所有第三方库或 CUDA 设备代码。

## 2026-12-27 原版选项与 Full-MG 回归

运行 `TestCases/cuda_nemo_regression.py --parity` 时同时指定前述二进制、UUID、PCI 和输出目录。启用 Meson 的 `enable-nemo-gpu-tests` 也会包含这批案例。分支 CPU 对照关闭 CUDA 并隐藏设备。GPU 为物理 0，PCI `0000:1f:00.0`，只向进程暴露这张卡。单进程，OpenMP 1 线程，FP64。本轮标准套件通过 82 组 CPU/GPU 对照，另有 5 组无效输入按预期被拒绝。以下 30 组为其中的新增部分。

| 新增测试 | 通过 | 最大终场差异 | 重点核对 |
|---|---:|---:|---|
| 零线性容差 | 6/6 | 1.63×10⁻¹² | 5 次外迭代，各算法每步内迭代数依次为 7、7、7、5、2、3 |
| Full-MG | 14/14 | 9.05×10⁻¹³ | 二维 1 或 2 个粗层，三维 2 个粗层，Euler 与 NS，固定或自适应 CFL，另含两组平滑提前停止配置 |
| 入口和出口分析 | 4/4 | 1.53×10⁻¹⁴ | 两种权重、轴对称与三维，逐步核对 13 个合计量、压差和每面 13 项，共 40 项 |
| 内部切面及其无切面对照 | 6/6 | 2.47×10⁻¹¹ | 二维显式与隐式各 22 条边，三维隐式 NS 为 44 个四边形。每个后端在插入切面前后终场 VTU 均逐字节相同 |

误差按每个数值场的最大绝对差除以 `max(1, max(abs(CPU)))` 后取最大值。RMS 历史先将对数还原，再按同一公式比较。新增 30 组的 RMS 最大差为 1.53×10⁻¹¹，分析量为 5.00×10⁻¹²，线性迭代计数全部一致。单卡重复性和 CPU/GPU 容差对照是两种检验。这里没有要求跨后端逐位相同。线性求解器的对数估计值 `LinSolRes` 单列记录。三维黏性切面测试的最大对数差为 0.186，还原之后最大绝对差为 1.41×10⁻¹⁴。零容差 FGCRODR 这两个差值分别为 0.0140 和 2.44×10⁻¹⁰。

复现修改前的同一二粗层二维 NS 自适应案例，终场差异为 1.78×10⁻²。前 8 步的动量畸变和二次流强度与均匀性之比出现非有限值。修正后终场差异为 2.35×10⁻¹³，历史各项有限。5 步双面分析测试中，完整场回传从 5 次降为末步写文件时的 1 次，每步额外传回两份分析积分共 208 字节。这里没有测量长程性能收益。

### 与未修改的 SU2 CPU 分开对照

原版 CPU 使用 `6c0e5c5c72` 串行构建。原版 OpenMP 在部分多重网格配置首步超时。原版运行去掉分支特有的 `FLOW_ITER_TIME` 输出，数值设置和网格不变。

- 30 组中有 23 组原版 CPU 和分支 CPU 的终场与非计时历史相同。这些案例均通过默认 GPU 的对照。
- 余下 7 组都是 Full-MG Euler。分支 CPU 与 GPU 默认投影动量，彼此一致，但与原版的投影下标不同。单独用 `SU2_NEMO_MG_LEGACY_WALL=1` 对照原版，二维 5 组通过，三维 2 组未通过。不要把分支内部的 30/30 报成原版 CPU 的通过数。
- 三维旧投影在两种 CFL 设置下均从第 6 步出现明显分离。原版 CPU 末步均报告 207 个非物理点，旧投影 GPU 分别报告 131 和 129 个。压力场归一化差异分别为 0.695 和 0.737。默认分支 CPU 和 GPU 均未报告非物理点。
- 另做两组诊断，把楔面从 `MARKER_EULER` 切换到 `MARKER_SYM`。二者在该 NEMO 通量边界中调用相同的对称面函数，后者绕开 Euler 专用层间壁面投影。原版 CPU 与 GPU 终场差异最大 8.14×10⁻¹³，均无非物理点。这两组不替代前面的旧投影失败项。

这批为单卡短程测试，验证配置、离散推进和监控路径。没有覆盖 MPI 多卡、长期收敛、外部 Mutation++ 的新增组合或全量限制器矩阵。


## 2026-12-27 隐式差异定位

在物理 GPU 0 上使用相同网格、相同初值与离散参数，CPU 单线程，GPU 单卡。原生交叉测试首先得到 166/192 项通过。其余 26 项来自两个部分重叠的集合。以下两项均进入默认短回归，分别为 `implicit_plusup2` 与 `argon_adiabatic`。

1. **CPU 的 AUSM+up2 面马赫数。** [原生面通量](../SU2_CFD/src/numerics/NEMO/convection/ausm_slau.cpp)计算左右马赫数时声明了两个局部变量，遮蔽基类成员。显式通量使用了当前面的数值，但隐式近似雅可比会读到未赋值的成员。现将当前面结果写回成员，保持显式公式不变。单独更换 CPU 后，16 项隐式 AUSM+up2 中有 14 项与未改动的 GPU 结果通过对照，另两项为下述氩气黏性问题。修正后的 CPU 与原始发行版应区分。
2. **GPU 的单原子氩气源项。** 原生单组分 ARGON 固定振动电子温度，[CPU 残差装配](../SU2_CFD/src/solvers/CNEMOEulerSolver.cpp)跳过化学与振动松弛。原 GPU 的显式振动源为零，但[对角块装配](../SU2_CFD/src/solvers/nemo_implicit.cuh)仍添加了该源项的导数。绝热壁附近平动温度升高后，电子热容使该导数出现明显贡献。二维 AUSM 第 5 步的节点 0，振动电子能量密度从 CPU 的约 2.71×10⁻²⁰ J/m³ 变成 GPU 的 58.86 J/m³。现仅在原生多组分模型装配源项雅可比。这一修改保留 N₂、空气等混合物中原子组分的能量贡献，也保留冻结混合物的振动松弛。

两项分别覆盖 16 和 12 组，其中 2 组重叠。短回归修正后的最大归一化场差为 3.64×10⁻¹⁵ 和 1.14×10⁻¹⁵。

### 限制器结果的解释

同一原始量和梯度模板的 CUDA 单测通过。12 组脉冲初场均通过，最大归一化场差为 3.97×10⁻¹⁰。均匀来流的 12 组中，Venkatakrishnan、Barth–Jespersen、Nishikawa R3/R4/R5 和三维 Venkatakrishnan 的原始系数超过 10⁻⁹，按原准则记为 6 项失败。各组的物理场、线性迭代计数、残差和力系数检查通过，物理场最大归一化差为 9.04×10⁻¹¹。

以 Barth–Jespersen 为例，节点 4 的最小系数绝对差约 0.00781。仅在 CPU 上将 49,000 Pa 向上或向下调整一个可表示间隔，系数全场最大差分别为 0.00580 和 0.00261。这说明系数对输入舍入敏感，不能据此把所有差异都归结为舍入，也不能用短程物理量一致来保证激波附近的长程一致性。重复性和独立激波参考见[压缩楔测试](GPU_NEMO_FGMRES.md)。

### 交叉测试实测

| 路径 | 通过数 | 最大归一化场差 | 最大归一化 RMS 差 |
|---|---:|---:|---:|
| 原生，修复前 | 166/192 | — | — |
| 原生，修复后 | 192/192 | 6.13×10⁻¹⁵ | 2.45×10⁻¹⁴ |
| 原生，修复后独立无 CUDA 构建的 CPU 对照 | 192/192 | 6.13×10⁻¹⁵ | 2.45×10⁻¹⁴ |
| Mutation++ 显式 | 96/96 | 1.48×10⁻¹¹ | 1.77×10⁻¹¹ |

原生修复后程序哈希前缀为 `be5e5dd6663a0593`。独立 CPU 构建来自同一修正分支，不代表与未修改的上游代码逐位一致。RMS 差用还原到线性尺度的残差计算。Mutation++ 使用此前单独构建的 `9fd2c354c60f72ef`，不走本节修正的两条隐式路径。另测 13 组 Mutation++ 出口、气体和电离通量，均通过。外部动态库需在运行时可见，移动二进制后应核对库的搜索路径。

综合回归与交叉测试分开统计。修复前的原生综合回归中有 158 项 CPU/GPU 对照通过，其中包含 18 组协作块与串行块对照、10 组重启互读。另有 5 项按预期拒绝不支持的配置，6 项限制器原始系数未通过。补充的 12 项脉冲测试另计。上述统计不能解读为所有配置或多卡均已验证。

### 修复后逐步复现

在 `be5e5dd6663a0593` 上按相同设置再次独立运行二维和三维压缩楔各两次。每个维度都完成 880 步，逐步比较 FP64 VTU 原始字节为 880/880 相同，非计时历史、线性诊断和重构统计也相同。逐步场文件哈希同时匹配先前协作块版本的存档。两项修正不改变这两组使用标准 AUSM 和 AIR-5 的压缩楔。逐步写文件只为验证，计时对比见[协作块与归约分项](GPU_NEMO_FGMRES.md)。
