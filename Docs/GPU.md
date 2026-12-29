# SU2 全流程 GPU 求解方案

查阅 [GPU 功能覆盖与限制](GPU_Coverage.md)，可按物理模型、数值方法和边界条件核对配置组合。

本分支以 SU2 8.6.0（`6c0e5c5c72`）为基线。GPU 路径覆盖定常可压缩和不可压缩无黏流、可压缩层流、SA 和 SST 湍流及被动组分输运。可压缩 Euler、层流与 RANS 还支持单进程多卡、MPI 一进程一卡和固定步长非定常推进。每步从原始变量、通量、边界条件到更新流场、归约残差和计算气动力均在 GPU 上完成。文件读写仍在主机上执行。单进程三维静态网格的部分初始化可在 GPU 上完成。外层收敛与输出调度继续使用原有监控器，根据 GPU 返回的统计量判断。

| 配置组合 | 计算位置 | 适用场景 |
| --- | --- | --- |
| `ENABLE_CUDA= NO` 且 `CUDA_FLOW= NO` | 常规 CPU | 默认配置及数值基准 |
| `ENABLE_CUDA= YES` 且 `CUDA_FLOW= NO` | CPU 组装和更新，GPU 加速线性求解 | 需要保留已有离散、模型或多重网格时，见文末的混合路径 |
| **两项均为 `YES`** | **求解迭代在 GPU 上，流场与矩阵常驻显存** | 下文的二维翼型和三维箱体。超出支持范围时直接报错 |

`gpu-oset` 分支已接入静态单区重叠网格。配置、适用条件、通信和 W2 结果见 [GPU 重叠网格](GPU_Overset.md)。

## 构建与运行

在仓库根目录执行以下命令。标准构建使用 SU2 的 Meson 包装器，首次使用需准备或下载子模块。使用本机 RTX 6000D 时指定 `sm_120`。其他设备可以使用 `-Dcuda-arch=auto`，无卡编译节点需要显式指定目标架构。确保 `nvcc` 在 PATH 中，多版本 Toolkit 环境需让 `CUDA_PATH` 与 `nvcc` 一致。

```bash
python3 meson.py setup build-gpu --buildtype=release \
  -Denable-cuda=true -Dcuda-arch=sm_120 -Dwith-mpi=disabled -Dwith-omp=true \
  -Denable-tests=true -Denable-tecio=false -Denable-cgns=false
./ninja -C build-gpu SU2_CFD/src/SU2_CFD UnitTests/test_driver
export PATH="$PWD/build-gpu/SU2_CFD/src:$PATH"
export CUDA_VISIBLE_DEVICES=0
build-gpu/UnitTests/test_driver '[CUDA]'
python3 TestCases/cuda_regression.py build-gpu/SU2_CFD/src/SU2_CFD --threads 4
```

### 运行完整 GPU 迭代

从仓库根目录执行。两个算例分开运行，防止覆盖已有结果。

```bash
python3 TestCases/cuda_flow_regression.py build-gpu/SU2_CFD/src/SU2_CFD
python3 TestCases/cuda_low_mach_regression.py build-gpu/SU2_CFD/src/SU2_CFD --gpus 1
out=$(mktemp -d)
mkdir "$out/airfoil" "$out/box"
cp QuickStart/inv_NACA0012_cuda.cfg QuickStart/mesh_NACA0012_inv.su2 "$out/airfoil/"
cp QuickStart/euler_box_cuda.cfg "$out/box/"
(cd "$out/airfoil" && SU2_CFD -t 4 inv_NACA0012_cuda.cfg)
(cd "$out/box" && SU2_CFD -t 8 euler_box_cuda.cfg)
```

启动时检查日志中的 `CUDA resident`、模型名称、维数、点数、边数和推进方式。要对照 CPU，将两个开关一起改为 `NO`，其余参数保持不变。[二维示例](../QuickStart/inv_NACA0012_cuda.cfg)使用一阶 Roe、固定 CFL 和单层网格，和仓库原来的 JST 多重网格示例采用不同离散。两份算例的气动力不能直接互比。[三维示例](../QuickStart/euler_box_cuda.cfg)使用内置网格，无需下载数据。

### 已实现的物理模型与数值方法

所有路径使用双精度、单区、固定二维或三维网格，求直接问题。离散采用节点中心有限体积、局部伪时间步，支持固定或自适应 CFL，要求 `MGLEVEL= 0`。压缩流采用标准空气或理想气体。以下算例均为独立配置，建议每个配置单独使用一个输出目录。

| 物理模型 | GPU 上的离散与推进 | 边界和示例 |
| --- | --- | --- |
| 可压缩无黏流 `EULER` | 六种迎风或两种中心格式，显式 Euler 或隐式 Euler。隐式用普通或重启 FGMRES，块 Jacobi、ILU(0) 或分块 LU-SGS，无嵌套求解 | 滑移壁、对称、远场、总状态或质量流量入口、静压出口和超声速进出口。支持定常和非定常的多对平移或旋转周期面。[二维翼型](../QuickStart/inv_NACA0012_cuda.cfg) 和 [三维箱体](../QuickStart/euler_box_cuda.cfg) |
| 不可压缩无黏流 `INC_EULER` | 常密度、人工可压缩法，`KIND_INCOMP_SYSTEM= DENSITY_BASED`，一阶 FDS，显式 Euler，关闭能量方程 | 滑移壁、对称、远场。[不可压缩箱体](../QuickStart/inc_euler_box_cuda.cfg) |
| 可压缩层流 `NAVIER_STOKES` | 六种迎风或两种中心格式，Green–Gauss 或加权最小二乘原始变量梯度，边方向修正、牛顿黏性应力和傅里叶热传导，显式或隐式 Euler | 对称面、滑移壁、光滑静止无滑移热壁面、远场、总状态或质量流量入口、静压出口和超声速进出口。支持定常和非定常的多对平移或旋转周期面。[黏性箱体](../QuickStart/navier_stokes_box_cuda.cfg) |
| 可压缩湍流 `RANS` | 上述黏性离散加 Spalart–Allmaras 单方程，`KIND_TURB_MODEL= SA`、`SA_OPTIONS= NONE`，标量一阶或 MUSCL 二阶迎风，流动和 SA 同时采用显式或隐式 Euler | 对称面、滑移壁、光滑静止无滑移热壁面、远场、总状态或质量流量入口、静压出口和超声速进出口。支持定常和非定常的多对平移或旋转周期面。[SA 箱体](../QuickStart/rans_sa_box_cuda.cfg) |
| 可压缩湍流 `RANS` + `SST` | Menter k–ω SST，`SST_OPTIONS= V1994m` 或 `V2003m`（默认）。流动和湍流可分别启用二阶重构，均用显式或均用隐式 Euler | 对称面、滑移壁、光滑静止无滑移热壁面、远场、总状态或质量流量入口、静压出口和超声速进出口。支持定常和非定常的多对平移或旋转周期面。[二阶隐式 SST 箱体](../QuickStart/rans_sst_box_cuda.cfg) |
| 无反应多组分 `NAVIER_STOKES` + `SPECIES_TRANSPORT` | 层流速度场驱动 1 到 8 个被动质量分数，标量一阶迎风、常扩散率和显式 Euler，无质量分数裁剪。剩余组分由 1 减去已输运质量分数之和确定 | 壁面零组分通量、远场给定质量分数。[两个输运方程的示例](../QuickStart/species_box_cuda.cfg) |

### 低马赫数与 Roe 耗散

[低马赫数 SST 箱体](../QuickStart/rans_sst_low_mach_cuda.cfg)使用内置网格，来流马赫数为 0.1。底面为绝热无滑移壁，两侧为对称面。下面三项可以独立启用，也可以按示例组合使用。

| 配置 | GPU 路径 | 适用范围 |
| --- | --- | --- |
| `LOW_MACH_PREC= YES` | 在隐式伪时间对角块中加入与局部马赫数及 `MAX_ROE_TURKEL_PREC` 有关的修正。物理时间项和 FGMRES 的块 Jacobi 预条件器保持原定义 | 可压缩 Euler、层流、SA 和 SST，要求 `EULER_IMPLICIT` |
| `LOW_MACH_CORR= YES` | MUSCL 重构后，按两侧马赫数的较大值缩小速度跳跃，保持压力和密度，更新焓 | 上述四类流动的六种迎风格式，要求 `MUSCL_FLOW= YES`，显式和隐式均可 |
| `ROE_LOW_DISSIPATION` | `NONE` 为标准 Roe。`FD` 用壁距和局部速度梯度计算屏蔽函数，`NTS` 用应变率、涡量和网格尺度控制耗散。`FD_DUCROS`、`NTS_DUCROS` 叠加压缩感知 | 可压缩层流、SA 和 SST，要求 `CONV_NUM_METHOD_FLOW= ROE`。显式和隐式均可，未加入 LES 或 DES 湍流模型 |

[设备端实现](../SU2_CFD/src/solvers/su2_low_mach.cuh)将内部边的 Roe 耗散权重下限设为 0.05。使用 Ducros 时，多卡仅需为此额外交换第一层邻点的传感器最大值。输出节点混合函数时，把 `ROE_DISSIPATION` 加入 `VOLUME_OUTPUT`。如需写入 ASCII 重启文件，还要设置 `WRT_RESTART_COMPACT= NO`。节点函数与最后施加在边上的耗散权重含义不同。

CPU 和 GPU 对层流 FD 都计算黏性壁距。没有黏性壁且壁距为零时，FD 保留标准 Roe 耗散。两端的 [FD_DUCROS 压缩判据](../SU2_CFD/include/numerics/flow/convection/ducros.hpp)忽略局部速度变化量处于双精度舍入范围的压缩信号，以免均匀流误触发阈值。

低马赫数预处理可能需要更多线性迭代。马赫数 0.08、零侧滑角的 Euler 箱体把 `LINEAR_SOLVER_ITER` 从 6 提高到 32 后，通过了 CPU 与 GPU 的逐步对照。建议同时查看线性残差和流动残差。多卡验证时，让 `CUDA_VISIBLE_DEVICES` 包含四张卡，并将上方回归命令的参数改为 `--gpus 1 2 4`。

### 对称面、滑移壁、进出口和热壁面

可压缩 Euler、层流、SA 和 SST 允许在同一网格上组合远场、入口和出口。[通道示例](../QuickStart/navier_stokes_channel_cuda.cfg)同时演示总状态入口、静压出口和等温底壁。

| 标记 | 输入及实现 |
| --- | --- |
| `MARKER_FAR` | 基于来流和局部特征量的远场。不可压缩无黏流使用 FDS |
| `MARKER_EULER`、`MARKER_SYM` | Euler、层流、SA 和 SST 均投影法向动量和残差，隐式时也投影矩阵行。对称面不计壁面载荷，滑移壁可监测压力载荷。两者均不施加无滑移热壁条件 |
| `MARKER_INLET` | `INLET_TYPE= TOTAL_CONDITIONS`，给定总温、总压和方向，方向归一化或使用内法向。由内部特征量恢复静态量，SA、SST 使用入口湍流参数 |
| `MARKER_INLET` | `INLET_TYPE= MASS_FLOW`，给定密度、速度大小和方向。压力由内部声学特征量恢复。支持 `INLET_USE_NORMAL= YES` |
| `MARKER_OUTLET` | 给定静压，亚声速时由内部熵和特征量构造出口状态，超声速时采用内部状态。湍流量从内部外推 |
| `MARKER_SUPERSONIC_INLET` | 按静温、静压和速度分量指定完整外部状态。速度分量保留大小。SST 入口湍动能由速度和入口湍流强度计算 |
| `MARKER_SUPERSONIC_OUTLET` | 从内部外推状态。黏性流包括出口反射点的黏性通量和近似导数 |
| `MARKER_PERIODIC` | 一对平移或旋转匹配面。支持单卡、多卡定常可压缩 Euler、层流、SA 及 SST，五种迎风格式，允许二阶重构，显式或隐式 |
| `MARKER_HEATFLUX` | 光滑静止无滑移壁，零热流表示绝热。非零热流按面积积分，`INTEGRATED_HEATFLUX= YES` 时先将给定总热量除以标记面积 |
| `MARKER_ISOTHERMAL` | 给定壁温，用法向邻点温度和距离计算热流 |
| `MARKER_HEATTRANSFER` | 给定换热系数与环境温度，按壁面局部温差计算热流 |

可在通道示例中替换以下两行以测试质量流量入口。在 SI 制下，前两个数分别为密度（kg/m³）和速度大小（m/s）。面积分得到的总质量流率取决于入口面积和法向速度。默认将给定的方向向量归一化。设置 `INLET_USE_NORMAL= YES` 时使用局部内法向。

```ini
INLET_TYPE= MASS_FLOW
MARKER_INLET= (x_minus, 1.18, 149.0, 2.0, 0.12, -0.04)
```

热壁面用于黏性流。被动组分仍要求壁面零组分通量。不可压缩流和被动组分不支持上述进出口。未实现入口剖面文件、粗糙壁和运动壁。

对超声速进出口，可在通道示例中移除原有 `MARKER_INLET`、`INLET_TYPE` 和 `MARKER_OUTLET`，将马赫数调整到 1.85，并加入以下标记。使用这些边界前应确认入口及出口的流动方向和马赫数适用。

```ini
MARKER_SUPERSONIC_INLET= (x_minus, 290.0, 100000.0, 645.0, 0.0, 12.0)
MARKER_SUPERSONIC_OUTLET= (x_plus)
```

对平移周期面，可在 [Euler 箱体](../QuickStart/euler_box_cuda.cfg) 中移除 `MARKER_SYM`，替换为以下配置。两侧必须一一匹配。六种迎风通量均支持 `MUSCL_FLOW= YES`，中心格式 `JST` 和 `JST_KE` 关闭流动重构，RANS 可独立启用 `MUSCL_TURB`。周期面支持定常及下述固定物理步长组合。每对标记在同一个 `MARKER_PERIODIC` 中依次填写，允许平移与旋转相交。不支持非匹配面、指定压降或流量的流向周期模型，也不能在周期面上监测气动力。

```ini
MARKER_PERIODIC= (y_minus, y_plus, 0, 0, 0, 0, 0, 0, 0, 0.8, 0)
```

旋转算例使用以 (0.3, −0.2, 0) 为中心、绕 z 轴旋转 30° 的扇形网格。两侧标记为 `start` 和 `end`。[扩展测试](../TestCases/cuda_extended_regression.py) 的 `write_sector` 可生成二维和三维网格。

```ini
MARKER_PERIODIC= (start, end, 0.3, -0.2, 0, 0, 0, 30, 0, 0, 0)
```

每对节点取本侧与配对侧时间步的较小值，按总体积更新。动量残差先转入接收侧坐标系。隐式求解把供体对角块按 `Q J Qᵀ` 变换后相加，只在主动侧求解，随后同步被动侧。梯度计算合并两侧 Green–Gauss 积分或最小二乘矩阵与右端项，旋转速度梯度的两个指标以及温度和湍流标量的空间梯度。SA 和 SST 另行合并标量残差和对角块。跨卡周期通信仅打包远端配对点，首层邻点落在周期面时还会补齐另一侧的梯度模板。

### 可压缩通量和梯度

以下配置可以替换 [SST 箱体](../QuickStart/rans_sst_box_cuda.cfg) 中的同名选项。启动日志会显示实际选用的通量。计时示例将 8 个 OpenMP 线程绑定到本机的物理核 32～39，在其他机器上需按 CPU 拓扑调整。

```ini
CONV_NUM_METHOD_FLOW= HLLC
MUSCL_FLOW= YES
NUM_METHOD_GRAD= GREEN_GAUSS
NUM_METHOD_GRAD_RECON= WEIGHTED_LEAST_SQUARES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
```

- 迎风格式有 `ROE`、`HLLC`、`AUSM`、`AUSMPLUSUP`、`SW` 和 `MSW`。隐式 AUSM+up 使用默认的 `USE_ACCURATE_FLUX_JACOBIANS= NO`，参考马赫数必须为正。被动组分算例要求流动通量为 `ROE`。
- 中心格式 `JST` 和 `JST_KE` 采用 Roe 开放边界，设置 `MUSCL_FLOW= NO` 并移除 `NUM_METHOD_GRAD_RECON`。两者均计算压力传感器和谱半径，只有 JST 需要用未归一化的拉普拉斯差分计算四阶耗散。两种中心格式和 MSW 需要额外的邻点信息，多卡分区补齐周期配对及第二层邻点。周期交线使用完整控制体积。JST 系列在归一化前合并压力传感器的分子、分母，JST 还变换和合并拉普拉斯项。MSW 按两侧邻域计算最大压力变化指标。
- [最小二乘算子](../SU2_CFD/src/solvers/su2_least_squares.cuh) 在固定网格初始化时分解几何矩阵，二维每点缓存 3 个双精度数，三维缓存 6 个。常规梯度与重构梯度方法相同时复用同一份数据。

```bash
python3 TestCases/cuda_flux_regression.py build-gpu/SU2_CFD/src/SU2_CFD --gpus 2
out=$(mktemp -d)
taskset -c 32-39 python3 TestCases/cuda_scaling.py build-gpu/SU2_CFD/src/SU2_CFD "$out/hllc" \
  --flux HLLC --reconstruction WEIGHTED_LEAST_SQUARES --mesh 125 100 80 \
  --threads 8 --gpus 1 2 4 --steps 20 --repeat 1
```

### 固定时间步的非定常推进

设置 `TIME_DOMAIN= YES`、正的 `TIME_STEP`、`UNST_CFL_NUMBER= 0` 和 `TIME_ITER`。可压缩 Euler 与层流支持 `TIME_MARCHING= TIME_STEPPING`。这两个模型及 SA、SST 还支持 `DUAL_TIME_STEPPING-1ST_ORDER` 和 `DUAL_TIME_STEPPING-2ND_ORDER`，用 `INNER_ITER` 指定每个物理步的最大伪迭代数。暂不支持从非定常重启场续算、随 CFL 变化的物理步长、不可压缩流及组分输运的非定常推进。

[非定常 SST 示例](../QuickStart/rans_sst_unsteady_cuda.cfg)运行 5 个物理步，每步最多 4 次隐式伪迭代。BDF1 采用一层历史，BDF2 使用两层历史，与 SU2 CPU 相同，起始两层取相同初值。历史量驻留显存，仅在物理步完成后滚动。为兼容 SU2 时间平均及输出，一个物理步结束时回传一次全场，伪迭代仅回传统计量。非定常计算建议设置 `HISTORY_WRT_FREQ_INNER= 1`，按 `Time_Iter` 汇总该步的 `FlowIterTime(s)`。

### MPI 一进程一卡

在支持 MPI 的双精度 CUDA 构建中，可压缩 Euler、层流、SA 和 SST 可用一个本地 MPI 进程管理一张 GPU。进程通过节点内序号选卡，若调度器只暴露一张卡则使用逻辑设备 0。启动时按 UUID 拒绝本节点内的重复分配。每个进程使用一个主机线程，通信库可能创建辅助线程。以下示例中的 CPU 和 GPU 编号应按节点拓扑调整。

```bash
./meson.py setup build-mpi --buildtype=release -Dwith-mpi=enabled \
  -Denable-cuda=true -Dcuda-arch=sm_120 -Dwith-omp=true \
  -Dcuda-nccl-root=/opt/nccl
ninja -C build-mpi SU2_CFD/src/SU2_CFD
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 SU2_CUDA_GPUS=1
export SU2_CUDA_COMM=NCCL
mpiexec -n 2 python3 TestCases/su2_gpu_rank.py --cpus 0,1 --gpus 0,1 -- \
  "$PWD/build-mpi/SU2_CFD/src/SU2_CFD" -t 1 QuickStart/euler_box_cuda.cfg
```

已有调度器绑核时可直接用 `mpiexec -n N SU2_CFD -t 1 run.cfg`。启动器中的 GPU 编号指当前可见列表中的位置。日志应逐进程显示 PCI 地址、拥有点数、邻点数及通信方式。使用和编译时相同的 MPI 实现。自定义 MPI 构建需保证 nvcc 也能找到对应的 mpi.h 和 MPI 库。

- 网格沿用 SU2 的 MPI 分区。为匹配单线程 GPU 基准，SA/SST 的非守恒扩散雅可比依据全网格的自然边分组效率选取，避免各分区分别触发不同策略。启动时按所属进程和行号请求必要的邻点、二层重构数据及周期匹配信息。各进程仅更新拥有的行。跨区矩阵乘法先算内部行，再算依赖邻域的行。ILU(0) 只分解分区内子矩阵，Krylov 点积和停止判断覆盖全局。
- 可选 NCCL 安装前缀含 `include/nccl.h` 和 `lib/libnccl.so` 或 `lib64/libnccl.so`。启用后默认通过 NCCL 交换设备场与进行归约。省略该构建选项或指定 `SU2_CUDA_COMM=HOST` 时使用 MPI 和主机中转缓冲区，无需 CUDA-aware MPI。网格预处理、少量监控数据和输出仍使用主机。
- `SU2_CUDA_COMM=MPI_DIRECT` 使用 CUDA-aware MPI。SU2 直接向 MPI 传递设备指针，邻点收发、全局归约和收集都走此路径。MPI 库可能根据拓扑和消息大小自行中转。初始化用通信缓冲区建立 NCCL 或 CUDA-aware MPI 连接，不会推进物理状态。
- 所有进程应加载相同的 MPI。使用支持 `MPIX_Query_cuda_support()` 的 MPICH 或带 CUDA 扩展的 Open MPI。运行时检测失败会中止，避免把设备指针传给仅支持主机的库。本机验证用 MPICH 4.3.2、CUDA 13.4、ROMIO 和 `sm_120`。系统 MPICH 4.0 的 CUDA 查询为 0。
- 使用 MPI_DIRECT 时，启动器保持各进程可见的 GPU 顺序一致，SU2 按节点内进程号选卡并检查 UUID。若调度器已限定每进程仅一张 GPU，启动器保留分配范围，并默认设置 `MPIR_CVAR_CH4_IPC_GPU_P2P_THRESHOLD=2147483647`，避免 MPICH 4.3.2 访问掩码以外的 CUDA IPC 设备。可预先设定该变量覆盖默认值。
- `SU2_CUDA_PARTITION` 只控制下节的单进程分区。MPI 模式下让 `SU2_CUDA_GPUS` 保持 1 或不设置。多节点未验证。CPU 组装的混合线性求解路径、不可压缩和组分输运仍限单进程。
- 正确性回归使用 `python3 TestCases/cuda_mpi_regression.py /path/to/mpi/SU2_CFD --serial /path/to/original/SU2_CFD --mpiexec mpiexec.mpich --gpus 1 2 4 6 --extended`。在同一节点比较 CPU、原单进程 GPU 和 MPI 的非计时历史列及按坐标匹配的重启场。分区 ILU 的线性步数可变，单独核对线性收敛容差。
- 可压缩流可选 [首步归一化的单位体积残差](ResidualPerVolume.md)。将 `RMS_RES_PER_VOLUME` 加入 `HISTORY_OUTPUT`，双时间步在每个物理步重新取首个内迭代作参考。
- 选择 `HISTORY_OUTPUT=(ITER,FLOW_ITER_TIME,RMS_RES)` 可记录每步最慢进程的求解时间。计时前同步，区间包含 GPU 计算和求解内通信，排除初始化、监控与写文件。强扩展统计应使用各步 `FlowIterTime(s)` 的和。

### 不同显存容量的 MPI 分区

启用 `CUDA_FLOW` 并使用 ParMETIS 划分有限体积网格时，默认各进程等权。可在 MPI 第 0 进程的环境中设置 `SU2_CUDA_RANK_WEIGHTS=60,40`，为两张卡请求 60% 和 40% 的图负载。权重按全局 MPI 进程编号依次给出，每项须为有限正数，个数必须与进程数一致。第 0 进程归一化后广播，各进程从同一目标划分图。用 `cuda_preconditioners.py` 时传入 `--counts 2 --weights 60 40`。

目标负载使用 SU2 对点和边的组合权重。实际拥有的点数以 `CUDA MPI rank` 日志为准。幽灵层、矩阵格式与多重网格层次会额外占用显存。该选项不探测可用容量，也不保证显存充足。改变权重会改变分区边界及分区局部预条件器，性能结果应与等权结果分开列出。

### AmgX 分布式流动与湍流方程求解

可选的 [NVIDIA AmgX](https://github.com/NVIDIA/AMGX) 接口用于可压缩流动的隐式线性系统。在上面的 MPI 构建参数里增加 `-Dcuda-amgx-root=/opt/amgx`，安装前缀应包含 `include/amgx_c.h` 和 `lib/libamgxsh.so` 或 `lib64/libamgxsh.so`。AmgX 与 SU2 要使用相同的 MPI 实现。安装后的运行环境需要能找到动态库。

```bash
export SU2_CUDA_GPUS=1 OMP_NUM_THREADS=1
export SU2_CUDA_COMM=MPI_DIRECT
export SU2_CUDA_AMGX=AMG
mpiexec -n 2 build-mpi/SU2_CFD/src/SU2_CFD -t 1 QuickStart/rans_sst_box_cuda.cfg
unset SU2_CUDA_AMGX SU2_CUDA_COMM
```

| 选择方式 | 隐式流动方程 | SA 和 SST 输运方程 |
| --- | --- | --- |
| 不设置 `SU2_CUDA_AMGX` | 原生 FGMRES 或重启 FGMRES，Jacobi、ILU(0) 或分块 LU-SGS | 原生求解器 |
| `SU2_CUDA_AMGX=JACOBI` | AmgX FGMRES，块 Jacobi | AmgX FGMRES，块 Jacobi |
| `SU2_CUDA_AMGX=AMG` | AmgX FGMRES，聚合 AMG 的 V 循环，块 Jacobi 平滑 | AmgX FGMRES，聚合 AMG |
| 另设 `SU2_CUDA_AMGX_PROFILE=COMPACT` | 关闭 AmgX 设备缓冲区额外预留，默认使用 SIZE_8 | 同步应用于 AmgX 湍流求解 |
| 另设 `SU2_CUDA_AMGX_SELECTOR=SIZE_2`、`SIZE_4` 或 `SIZE_8` | 仅覆盖聚合大小，保留当前显存分配策略 | 同步应用于 AmgX 湍流求解 |
| 另设 `SU2_CUDA_AMGX_TURB=NATIVE` | 保持所选 AmgX 后端 | 原生 FGMRES，Jacobi |

AmgX 模式需要 `TIME_DISCRE_FLOW=EULER_IMPLICIT`、`LINEAR_SOLVER_PREC=JACOBI`、`LINEAR_SOLVER=FGMRES` 或 `RESTARTED_FGMRES`。环境变量决定流动和输运块的实际预条件器。迭代上限、重启窗口与容差来自 SU2 配置。在线性迭代数耗尽时保留当前近似解，检查历史列 `LinSolRes` 和 `LinSolResTurb` 确认是否达到目标。库报错或发散会中止。单进程多卡、不可压缩和组分输运不能启用本选项。

[适配代码](../SU2_CFD/src/solvers/su2_amgx.cuh)使用双精度块 CSR，流动方程二维为 4×4，三维为 5×5。SA 为 1×1，SST 为 2×2。两个系统复用通信域、AmgX 资源和分区索引，各自持有矩阵、向量、求解器和预条件器。按每个进程的拥有行数做前缀和，把邻点映射到全局列号。稀疏结构只上传一次，GPU 每步按壁面和周期约束打包矩阵值，更新系数并重新建立预条件器。每次解出增量后用 SU2 的分布式算子独立复算 `||b − AΔU||₂ / ||b||₂`，历史输出是该值的十进对数。零右端使用绝对残差。

当前需要额外的块矩阵和 AmgX 工作区。AmgX 仅负责隐式线性系统，通量、湍流源项和物理更新仍由 SU2 的 GPU 内核完成。AmgX 调用和复算残差的成本均在迭代计时内。

仅在 `SU2_CUDA_AMGX=AMG` 时可设置 `SU2_CUDA_AMGX_PROFILE` 和 `SU2_CUDA_AMGX_SELECTOR`。省略 PROFILE 或指定 `DEFAULT` 使用库的默认分配策略，默认聚合为 SIZE_2。`COMPACT` 设置 `device_alloc_scaling_factor=0`，默认聚合为 SIZE_8。显式 SELECTOR 优先，例如设置 `SU2_CUDA_AMGX_PROFILE=COMPACT SU2_CUDA_AMGX_SELECTOR=SIZE_4` 可关闭额外预留并使用 SIZE_4。所有 MPI 进程的分配策略和实际聚合大小须一致。聚合改变会影响粗网格、迭代次数和峰值显存。此选项不能单独保证消除显存不足。

**千万节点复测条件**　使用以 `-DUSE_CUDAMALLOCASYNC` 编译的独立 AmgX 2.5.0 库，配合 `COMPACT`，多卡设置 `SU2_CUDA_COMM=NCCL` 与 `SU2_CUDA_AMGX_COMM=MPI`，后者为 AmgX 内部的主机缓冲通信。此编译开关由 AmgX 控制，SU2 的配置不会自动切换库。当前机器上异步分配库配合 AmgX MPI_DIRECT 的双卡小网格复现了段错误。默认分配库与 MPI_DIRECT 在小网格、百万节点测试通过。以下命令假设已经选择异步分配版本的库并正确设置 MPI 路径。

```bash
python3 TestCases/cuda_preconditioners.py ./build/SU2_CFD/src/SU2_CFD ./amgx-10m \
  --methods amg --amgx-compact --transport NCCL --grids 10M --steps 40 --target 0.4 \
  --counts 2 --ids 5 4 --cpus 42 43 --weights 82 18
```

- `SU2_CUDA_AMGX_COMM=MPI_DIRECT` 选择 AmgX 库内的 CUDA-aware MPI，`MPI` 选择主机缓冲。省略时仅在 `SU2_CUDA_COMM=MPI_DIRECT` 下自动启用前者。可显式组合 SU2 的 NCCL 和 AmgX 的 MPI_DIRECT。
- 当前 AmgX 的双精度 RELATIVE_INI 判据存在 1e-12 的提前收敛阈值。若 `LINEAR_SOLVER_ERROR < 1e-12` 且线性迭代上限至少为 2，先按全局右端范数进行二次幂缩放，避免极小输运残差触发 AmgX 的绝对停机阈值。第一轮完成后，从其解重新计算残差，第二轮沿用同一预条件器，求解结束后撤销缩放。每轮预算为总上限的一半向下取整，历史记录两轮迭代数之和及最终真实残差。较松容差仍使用单轮。全局范数收敛不能保证近壁 ω 的逐点相对误差。

可在仓库根目录运行以下检查。脚本比较每步物理量和重启场，并逐步核对真实线性残差。不同预条件器可能需要不同的迭代次数。

```bash
python3 TestCases/cuda_amgx_regression.py build-mpi/SU2_CFD/src/SU2_CFD \
  --mpiexec mpiexec.mpich --gpus 1 2 4 6 --prec JACOBI AMG
```

增加 `--cases sa sst --rans-tolerance 1e-14` 可以验证严格容差，增加 `--native-turbulence` 可对照旧路径。

### MPI 小网格正确性验证

2026-12-15 加入 SA/SST 和 CUDA-aware MPI 后，按不同的物理模型、预条件器与卡数组合计数。新回归独立验证日志中的设备通信方式、流动与湍流求解后端、线性真实残差、每步物理量和重启场。

| 路径 | 通过数 | 范围 |
| --- | ---: | --- |
| 原生 MPI_DIRECT | ✅ 17/17 | 双卡完整扩展集，含非定常、旋转周期和多对周期 |
| MPI_DIRECT + AmgX | ✅ 16/16 | SA、SST，块 Jacobi 和聚合 AMG，1、2、4、6 卡。最大真实相对残差为流动 7.96e-12，输运 8.99e-12 |
| MPI_DIRECT + AmgX 高精度 | ✅ 8/8 | 1、2 卡，SA、SST，两种预条件，线性目标 1e-14，实测最大 2.42e-16 |
| SU2 NCCL + AmgX MPI_DIRECT | ✅ 4/4 | 双卡 SA、SST，两种预条件 |
| AmgX 流动 + 原生输运 | ✅ 4/4 | 双卡 SA、SST，两种预条件 |

以下为切换湍流后端之前的基线。2026-12-15 在单机 RTX 6000D、MPICH、CUDA 13.4 上按 1、2、4、6 卡分批对照。下表记录通过的不同组合，不重复累计复测。单进程单卡是对照组。

| 路径 | 通过数 | 验证内容 |
| --- | ---: | --- |
| [原生 MPI 求解](../TestCases/cuda_mpi_regression.py) | 68/68 | 每种卡数 17 例，含非结构翼型、三维箱体、旋转扇区、显隐式、Jacobi、ILU(0)、二阶 SST、双周期、BDF2、自适应 CFL |
| MPI 主机中转 | 10/10 | 2、4、6 卡各测重启 FGMRES、SST MUSCL 及 Euler 周期，另测 2 卡旋转周期 SST |
| [AmgX 流动块](../TestCases/cuda_amgx_regression.py) | 48/48 | 每种卡数 6 例 × 2 种预条件，含二维翼型、三维 Euler、NS、SA、SST 和平移周期 |

场量按相对容差 1e-8、绝对容差 1e-12 比较。原生求解对照单线程 CPU 及相同卡数的单进程 GPU。AmgX 对照单线程 CPU，逐步复算真实线性相对残差。二维翼型线性容差设 1e-12，其余 1e-11。块 Jacobi 与 AMG 实测最大值分别为 7.96e-12 和 2.50e-12 以下。本次只检查短程数值一致性，没有测量 MPI 大网格性能。

### 单进程多卡

默认使用首张可见卡。设置环境变量 `SU2_CUDA_GPUS` 选择数量，设备顺序由 `CUDA_VISIBLE_DEVICES` 决定。仅适用于同一主机上的可压缩 Euler、层流及 SA、SST，支持上述显式、隐式、定常和非定常组合。下述模式保持单进程。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export SU2_CUDA_GPUS=2
cfg="$PWD/QuickStart/rans_sst_unsteady_cuda.cfg"
out=$(mktemp -d)
(cd "$out" && SU2_CFD -t 1 "$cfg")
python3 TestCases/cuda_extended_regression.py build-gpu/SU2_CFD/src/SU2_CFD --gpus 2
unset SU2_CUDA_GPUS
```

双卡日志应有 `CUDA partitions: 2`。默认启用 `SU2_CUDA_PARTITION=GRAPH`。[图分区器](../SU2_CFD/src/solvers/su2_graph_partition.hpp)以网格邻接关系递归二分，在各坐标轴下界选取种子，用多源广度优先搜索扩展到目标点数。优先减少按接收设备去重的首层交换节点数，其次减少跨区边数。最终与 SU2 原编号连续划分比较，没有改善时保留原划分。各卡自有点数最多相差 1。分区在计时开始前完成。用 `SU2_CUDA_PARTITION=LINEAR` 固定原划分，日志给出实际选择、切边数、交换节点数及定向链路数。

[跨卡通信](../SU2_CFD/src/solvers/su2_partition.cuh)只由所属卡更新每个节点并计入统计。跨区边由两侧各算一次。按需保留一至两层邻点，使用 `cudaMemcpyPeerAsync` 传递守恒量，在接收卡重建原始变量。湍流更新只传输标量和涡黏度。三维 SST 的流动与湍流两次状态交换合计从每个邻点 17 个双精度数降至 8 个，不含 Krylov 向量、周期面专用交换及归约。最大残差位置及输出场恢复为 SU2 原编号。主机负责调度与同步。

各卡只存储所属节点的 FGMRES 基向量和预条件方向。每次矩阵乘法只交换一层邻点的预条件方向。通信流打包、复制数据时，计算流同时处理内部行。收发事件确保边界行只在收到所需方向后求值，且上一轮的缓冲区不被提前覆盖。允许直连时启用 CUDA peer access。

各卡先计算局部点积和范数平方，再交换当前列所需的标量。每个设备按相同顺序求和，以同一全局残差决定何时结束。小型 Hessenberg 矩阵和回代在各卡重复计算。大向量留在所属卡，正交化、二次正交化和增量更新均在当地执行。首卡仅负责合并监控量。当前标量交换采用全互连方式，设备数增加时通信开销也会增加。未实现多机或多进程 GPU 通信。

扩展回归默认使用一张卡，传入 `--gpus 2` 或 `--gpus 4` 可检查双卡或四卡。使用同一可执行文件以单 CPU 线程生成参照，核对三维箱体的物理步与伪迭代序号、残差、时间步、气动力及各输出时刻重启场，并复查二维非结构翼型。时间列只检查有效性，不比较耗时。

周期面测试对照每步 CPU 结果，并检查三维箱体的 91 对节点和二维矩形的 9 对节点的密度、动量和能量。旋转测试在二维及三维扇形上分别核对 Euler、层流、SA、SST 的显式和隐式历史量及完整重启场。超声速进出口覆盖 Euler 显式、隐式、层流和双时间 SA、SST。

### 二阶隐式 RANS

直接运行 `SU2_CFD -t 1 /path/to/QuickStart/rans_sst_box_cuda.cfg`。示例采用双精度、固定 CFL 和分离式隐式求解。日志应包含 `RANS-SST`、`implicit FGMRES/Jacobi`、`MUSCL` 和 `MUSCL_TURB`。在此配置基础上切换模型时，SA 使用 `KIND_TURB_MODEL= SA` 和 `SA_OPTIONS= NONE` 并删除 `SST_OPTIONS`，同时将屏幕上的 `RMS_TKE, RMS_DISSIPATION` 换为 `RMS_NU_TILDE`。

| 配置 | 作用与限制 |
| --- | --- |
| `MUSCL_FLOW= YES` | 可压缩迎风格式作面值重构。`SLOPE_LIMITER_FLOW` 可选择全部 10 个选项，含 `NONE` |
| `MUSCL_TURB= YES` | SA、SST 的 `SCALAR_UPWIND` 重构。`SLOPE_LIMITER_TURB` 与流动方程的选项相同，可独立选择。组分输运仍为一阶 |
| `NUM_METHOD_GRAD` | 常规梯度可选 `GREEN_GAUSS`、`WEIGHTED_LEAST_SQUARES` |
| `NUM_METHOD_GRAD_RECON` | 迎风格式重构可另选 `LEAST_SQUARES`、`WEIGHTED_LEAST_SQUARES` 或 `GREEN_GAUSS`。支持 `MUSCL_KAPPA_FLOW` 和 `MUSCL_KAPPA_TURB`，不开启重构渐增 |
| `TIME_DISCRE_FLOW= EULER_IMPLICIT` | RANS 同时设置 `TIME_DISCRE_TURB= EULER_IMPLICIT`。`FGMRES` 或 `RESTARTED_FGMRES` 配合 `JACOBI`、`ILU` 或 `LU_SGS`，无内层求解器 |
| `HISTORY_OUTPUT= (ITER, FLOW_ITER_TIME, RMS_RES, LINSOL, AERO_COEFF)` | 同时检查流动和湍流两次求解的迭代数、相对残差以及整步时间 |

[限制器选项表](GPU_Coverage.md#muscl-限制器)列出了每种方法的作用。例如，可对流动方程和 SST 使用不同的限制器。

```ini
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN_WANG
MUSCL_TURB= YES
SLOPE_LIMITER_TURB= VAN_ALBADA_EDGE
```

对于隐式 SST 配 Barth–Jespersen，建议使用加权最小二乘重构。Green–Gauss 的逐步误差见[敏感性对照记录](GPU_Coverage.md#6-验证与性能记录)。

Wang 方法需要每个变量在全部节点上的极差。每张卡只归约本分区拥有的点，再交换最小值与最大值。多卡沿用分布式 FGMRES 的设备通信缓冲区，显式推进也可使用。尖边距离和壁距在固定网格初始化时准备，GPU 在每次更新节点限制器时应用几何修正。

超过 `LIMITER_ITER` 后，流动节点限制系数冻结，流动边限制器继续生效，湍流输运变量改用无限制重构。可用以下命令核对 CPU 和 GPU 的逐步历史量与重启场。

```bash
python3 TestCases/cuda_limiter_regression.py build-gpu/SU2_CFD/src/SU2_CFD --gpus 1 2 4
```

**适用限制**　黏性路径可用 `VISCOSITY_MODEL= CONSTANT_VISCOSITY` 或 `SUTHERLAND`，导热模型为 `CONSTANT_PRANDTL`。Sutherland 使用正的 `MU_REF` 和 `MU_T_REF`、非负 `SUTHERLAND_CONSTANT`。GPU 由局部温度计算黏度，用于扩散通量、热传导、时间步、壁面应力和湍流输运。RANS 和多组分输运分别可用，当前不支持同时开启。组分不反馈密度、黏度或热物性，未加入化学反应。不可压缩黏性流、SST 的附加修正选项、壁面函数、变黏度、动网格、多区、伴随及多机求解未覆盖。Runge–Kutta、自适应 CFL 和多重网格也不在完整 GPU 路径内。旧的线性求解加速路径单独保留。

**运行和验收**　在独立目录用 `SU2_CFD -t 1 /path/to/QuickStart/rans_sa_box_cuda.cfg` 等命令运行内置箱体。启动日志应显示 `CUDA resident` 和对应的模型名称。基础输运箱体示例为 13 × 9 × 7 的非均匀流场验证，均运行 20 步，不能据此推断收敛速度。上面的回归脚本会对每个模型再生成一个二维翼型配置，比较两端每步的残差、气动力、力矩等非计时列，以及重启场的所有列。SA、SST 和多组分测试还要求输运变量非负且空间变化非零。输入超出已支持的配置时应修正输入，不要把不同模型的测时混用。

### 单进程三维静态网格初始化

启用全流程 CUDA 求解、单区、无网格运动或变形且 `MGLEVEL=0` 时，以下优化默认开启。各阶段独立判断适用范围。单进程使用当前 CUDA 设备，不跨卡分配网格初始化任务。MPI 多进程保留原网格路径。设置对应环境变量为 `0` 可单独关闭，四个都关闭时使用原有 CPU 网格流程，求解仍在 GPU 上进行。

| 环境变量 | 优化及限制 | 启用时的日志 |
| --- | --- | --- |
| `SU2_CUDA_FAST_MESH` | CPU 跳过单进程不需要的分区邻接图。纯六面体网格在点和单元编号一致、点全部本地所有、无周期或作动盘且只有物理四边形边界时，复用读入的点、单元和边界面，省去收发扫描及边界面重建 | `reusing single-rank geometry` |
| `SU2_CUDA_MESH_POINTS` | [点连接 CSR](../SU2_CFD/src/drivers/mesh_points.cpp) 支持全部点由本进程拥有的静态三维纯六面体。`GPU` 或 `1`（默认）使用设备建表，`CPU` 使用主机直接建表，`0` 使用原先的两次建表 | `GPU point CSR` 或 `CPU point CSR` |
| `SU2_CUDA_MESH_FACES` | [GPU 面匹配](../SU2_CFD/src/drivers/mesh_faces.cu)按完整顶点集合稳定排序，支持三角形和四边形面。非流形、重复顶点或超出索引范围时交回原算法 | `matched element faces` |
| `SU2_CUDA_MESH_VOLUME` | [GPU 控制体与质量统计](../SU2_CFD/src/drivers/mesh_volume.cu)限全域点均为本地所有的纯六面体网格。按边、点分别汇总法向、体积、正交性和面积与子体积极值。DeviceMesh 可在 GPU 上处理边界法向、面积和质量归一化。CPU 负责极值输出和长双精度体积累加 | `computed dual volumes and quality` |

这些日志均带 `CUDA mesh:` 前缀。独立网格阶段使用临时缓冲区，常驻几何的生命周期见下节。面记录数上限为 `INT_MAX`，控制体内核的展开索引使用 32 位无符号整数。面匹配与控制体写回前的临时缓冲区分配失败时，该阶段回退，输入的几何错误仍由原 SU2 路径处理。未改变读文件、点重编号、边界关联、壁面距离和迭代计时。比较初始化请从程序启动计时到第一次求解步之前，`FlowIterTime(s)` 不包含这部分。

单进程复用路径会输出 `reusing physical boundaries without MPI exchange`。它在建立连续编号映射时检查点引用、全局编号与归属，重编号时同步更新逆映射。物理边界仍逐项更新配置、壁面类型及节点标志。含通信边界、非连续编号或多进程的算例保留原流程。

两种 CSR 路径均保留 CPU RCM 的种子选择、稳定排序、反序和坐标置换。先按节点统计关联单元数并做前缀和，再填充点到单元表。GPU 的原子写入顺序不确定，需按原单元角点索引排回输入顺序。每个角只取三条棱的邻点，去重并按点号升序排列。RCM 得到置换后，直接搬移两张表的行，对邻点做逆置换并重新升序排序，保留单元序，省去第二次全网格搜索。RCM 阶段包含这次表置换。LU-SGS 的依赖分层仍独立执行。

点连接以 32 位索引处理，要求节点数小于 `INT_MAX`、单元数不超过 `INT_MAX / 24`，每点关联 1–128 个单元。混合单元、超限、无效角点或设备建表失败时仍走原有两次建表流程。初始化日志中出现 `point CSR, permuting rows during RCM` 表示已启用。该开关仅控制 CUDA_FLOW 的网格准备，`CPU` 模式仍在 GPU 求解。

控制体输入按行完整写入，不预先清零整个数组。大型下载缓冲区由 CPU 线程分段触页，成功下载后才提交结果。面积与子体积的最大值分别复用最终面积比、体积比数组，计入边界面积后再原地归一化。CPU 回退路径仍按原值初始化累加器。下列回归脚本覆盖关闭点 CSR 时其余三个开关的八种组合，以及 CPU 和 GPU 建表分别搭配其余三项全开、全关的四种组合。

在仓库根目录用已选定的一张可见 GPU 验证。将架构和可执行文件路径换成本机构建的值。

```bash
nvcc -std=c++17 -O3 -arch=sm_120 TestCases/cuda_mesh_faces_test.cu SU2_CFD/src/drivers/mesh_faces.cu -o /tmp/su2_mesh_faces
/tmp/su2_mesh_faces
nvcc -std=c++17 -O3 -arch=sm_120 TestCases/cuda_mesh_points_test.cu SU2_CFD/src/drivers/mesh_points.cu -o /tmp/su2_mesh_points
/tmp/su2_mesh_points
python3 TestCases/cuda_mesh_regression.py build/SU2_CFD/src/SU2_CFD
```

### GPU 常驻网格与二进制输入

`SU2_CUDA_DEVICE_MESH` 默认在单进程、单 GPU、三维纯六面体、无周期边界的适用算例中启用，设为 `0` 可关闭。`DeviceMesh` 在 RCM 前建立设备网格，保留原 CPU RCM 排序结果，在设备上置换坐标、单元连接和两张点 CSR 表。随后在同一对象中完成方向检查、建边、控制体、边界法向、法向邻点、Marker 面积、质量归一化以及纯四边形表面的曲率字段初始化。主机保留输出和未迁移功能所需的几何对象及一份拓扑镜像，供 ILU、LU-SGS 和分区调度使用。

设备边表、节点行偏移、有符号邻边、坐标和控制体一直保留到求解器析构。单元中心、面法向、质量统计及其他预处理临时数组在进入求解器前释放。单卡 `ResidentEuler` 直接引用这些指针，不再从主机几何重复打包和上传。`SU2_CUDA_GPUS>1`、MPI 多进程、周期边界、Line LU-SGS、AmgX、混合单元或其他不支持组合不保留 DeviceMesh。其他网格阶段仍按各自开关选择。网格初始化失败时按阶段回退到原 CPU 实现。日志中的 `resident edge topology`、`resident orientation checks` 和 `solver reused resident geometry` 分别表示建边、方向检查及最终复用已启用。

常驻路径要求点 CSR 与控制体阶段都可用。设置 `SU2_CUDA_DEVICE_MESH=VERIFY` 额外逐行核对 RCM 邻点、有符号边编号及边界面角映射，日志应含 `verified resident RCM rows and signed edges`。普通模式保留行界和索引范围检查。该开关独立于壁距的 VERIFY。遇到内部或通信边界时不使用常驻网格。

- 每个 Marker 的边界顶点独占一个法向槽，同一空间点属于多个 Marker 时分别计算。按面角 CSR 和输入面顺序累加两个子面，避免按全域节点数乘以 Marker 数分配法向。设备端完成边界和质量计算并成功下载后才更新主机法向。边法向仅下载一次，主机拓扑和几何对象共享下载结果。
- 仅在单卡、非分区、非 AmgX 且确认所有节点的流动和标量初值逐位相同时，冷启动可广播初值。重启、局部进气及其他非均匀场逐节点上传。日志显示 `CUDA initial state: uniform broadcast.` 或 `CUDA initial state: per-node upload.`。
- [网格回归](../TestCases/cuda_mesh_regression.py)检查常驻路径日志、VERIFY、关闭常驻和 Line LU-SGS。另用 181 个 Marker 验证 769 个独立法向槽。MPI 构建以单进程运行时仍可用常驻网格，CUDA 和 C++ 须使用一致的 MPI、METIS、ParMETIS 宏以保证几何对象布局相同。带 AmgX 的 MPI 构建可追加 `--amgx` 核对后端及跳过常驻的行为。[SST 回归](../TestCases/cuda_sst_startup.py)逐列对照冷启动、重启和局部进气的历史及全场输出。

原生 SU2 二进制网格读取可直接用于减少 ASCII 解析开销。使用 `OUTPUT_FILES= (MESH_BINARY)` 写出 `.su2b` 后，在后续运行中设置 `MESH_FORMAT= SU2B` 和相应的 `MESH_FILENAME`。二进制文件应与原网格和配置配套保存，几何、编号和边界一致性仍需通过逐步历史及重启场核对。直接使用 `MESH_BINARY` 写出时，运行目录还需提供与原网格对应的 `boundary.dat`，其中包含各 Marker 的标签、单元数、`SEND_TO` 和边界连接。

#### SU2B 的 CPU 读取优化

配置沿用 `MESH_FORMAT= SU2B`。每次启动都会读取文件，不产生额外缓存文件。操作系统的文件页缓存会影响首次和重复运行的时间。

| 环节 | 实现与适用范围 |
|---|---|
| 坐标读取 | FVM 按每块最多 262,144 个点连续读入坐标和编号，解包时跳过编号。按文件端序处理 FP64 坐标，支持 32 位编号引起的非对齐记录和 64 位编号。 |
| 单元读取 | 单进程按每块最多 131,072 个单元读入，直接填入预分配的连接表。即使编译了 MPI，也跳过向本进程发送单元的操作。多进程保持原有分发和交界单元复制。 |
| OpenMP | 主线程读取文件，工作线程按行解包坐标、单元连接并写入点对象。大块并行，小块串行，未编入 OpenMP 时按串行执行。 |
| 六面体存储 | `SU2_CUDA_FAST_MESH` 适用的单进程三维静态 SU2B 网格，若全部体单元为六面体且全局编号逐行等于从零开始的行号，CPU 按每块最多 16,384 个对象分配，内嵌顶点及邻接数组，省去逐单元哈希映射。日志显示 `SU2B: pooled`。 |
| 兼容路径 | 混合单元、乱序编号和多进程使用普通对象和映射。如后续点归属或物理边界检查未通过，先重建编号映射再按原流程分发。`SU2_CUDA_FAST_MESH=0` 关闭单进程几何复用及内存池，仍使用批量读取。 |

这些步骤在 CPU 上完成，保留原有 RCM 排序和设备上传流程。读取阶段的日志计时从 `Geometry Preprocessing` 到 `reusing single-rank geometry`，包括文件读取、解包、点和单元载入、边界载入及复用条件检查。只有走单进程几何复用路径时才有该结束标记。

[SU2B 回归脚本](../TestCases/su2b_mesh_regression.py) 自动生成二维混合网格和三维六面体网格，以同一可执行程序读取 ASCII 后的重启文件为基准，逐字节比较两种编号宽度、两种端序和乱序单元的结果。运行 `python3 TestCases/su2b_mesh_regression.py /path/to/SU2_CFD` 可测试 CPU。MPI 构建可加 `--ranks 2`，已隔离单张 GPU 的 CUDA 构建可加 `--cuda`。


### 常驻 SST 求解器初始化

使用 `CUDA_FLOW=YES` 且编入 cuBQL 时，设备壁距默认启用，`SU2_CUDA_WALL_DISTANCE=CUBQL` 也可显式指定。[初始化条件](../SU2_CFD/include/solvers/resident_init.hpp)决定是否跳过两次主机流动预处理。日志包含 `CUDA resident SST startup: device gradients, no host flow sweeps.` 即为启用。适用于定常、单区、单层、从自由来流启动的压缩 RANS-SST、普通 Roe、标准空气或理想气体，且无独立重构梯度、周期、转捩、混合 RANS/LES、组分和特殊启动条件。其余 CUDA_FLOW 限制依然适用。重启、显式 ADT 与 VERIFY 使用原来的主机构造路径。

- P0 保留 RCM 和 GPU LU-SGS 分层。常规路径不再为 CPU 通量装配构造边分组表。由于 SST 扩散项的隐式对角块受 CPU 归约策略影响，[SST 构造函数](../SU2_CFD/src/solvers/CTurbSSTSolver.cpp)仍按原来的线程数、分组大小及空余工作量选择公式。单线程直接计算末组填充，多线程只统计各组大小，使用每节点 64 位冲突掩码。超出掩码容量时复用原着色函数判定。MPI 继续由全局边数决定。
- P1 在主机保留初值、旧解、残差输出空间、原始变量及其梯度、输出用限制器、涡量、应变率和湍流黏度等。省去 CPU Krylov 解向量、截断误差、限制器极值、SST 梯度及混合函数等迭代工作数组。初值及部分输出数组并行写入，间距、初始梯度和混合函数在设备端计算。输出前由设备覆盖主机残差。
- 在已选定一张可见 GPU 且已启用 cuBQL 的构建环境中，运行 `python3 TestCases/cuda_sst_startup.py /path/to/SU2_CFD`。脚本检查小网格冷启动、历史、全场输出及重启。性能计时从 `Solver Preprocessing` 到 `Numerics Preprocessing`，该段不含网格读取、GPU 上传、壁距查询或求解迭代。

### 可选的 cuBQL 壁面距离

启用设备壁距需要完整双精度的 CUDA 正向构建，Meson 增加 `-Dcuda-cubql-root=/path/to/cuBQL`，该目录下应有 `cuBQL/bvh.h`。测试的 cuBQL 版本为 `97a3918`。编入 cuBQL 后，以下适用的三维有限体积 CUDA_FLOW 算例在需要壁距时默认使用 GPU；显式设置 `SU2_CUDA_WALL_DISTANCE=ADT` 可保留 CPU ADT。不指定目录时没有 cuBQL 依赖，仍使用 CPU ADT。以下选项独立于单进程静态网格开关，沿用 `CUDA_FLOW= YES` 的单区限制。

**三角形投影在编译时选择。** CPU ADT 与 CUDA cuBQL 复用[同一个实现](../Common/include/adt/triangle_distance.hpp)。默认叉积投影保留 SU2 原有的面内参数容差，近乎平行时改用第三条边计算法向，退化面及面外投影取三条线段的最短距离。原版 Gram 公式用于对照，极扁三角形可能出现大误差。切换后需重新编译。

| Meson 配置 | CPU 和 GPU 的三角形投影 |
| --- | --- |
| `-DSU2_ADT_LEGACY_TRIANGLE=false`（默认） | 叉积，日志显示 `cross-product triangle projection` |
| `-DSU2_ADT_LEGACY_TRIANGLE=true` | 定义 `SU2_ADT_LEGACY_TRIANGLE`，日志显示 `Gram triangle projection` |

既有构建若已在 `cpp_args` 或 `cuda_args` 中手动传入 `-DSU2_ADT_LEGACY_TRIANGLE`，Meson 也会向另一种语言传递该宏。恢复默认时清除手动宏。运行时用下表的环境变量选择壁距后端。

| `SU2_CUDA_WALL_DISTANCE` | 行为 |
| --- | --- |
| 未设置 | 编入 cuBQL 的适用 CUDA_FLOW 默认使用下述 GPU 查询；未编入或不适用的路径使用 CPU ADT |
| `ADT` | 显式使用 CPU ADT，按编译选项选择三角形投影 |
| `CUBQL` | 每个源区将三角面、四边形放入同一棵 FP64 二叉 BVH。使用保守包围盒剪枝和[最近面回调](../Common/src/geometry/wall_search.hpp)，四边形保留双线性曲面、Newton 求解、细分和边投影 |
| `VERIFY` | 使用已汇总的全局壁面在各进程本地构造同一投影方式的 CPU ADT，不重复收集。逐点核对最近源区、距离、所属进程、标记与面编号。距离容差为 `32 ε max(1, d_cpu, d_gpu)`，编号需完全一致。验证通过时日志包含 `cuBQL FP64 verified against CPU ADT` |

**常驻模式**　编入 cuBQL 的适用 CUDA_FLOW 默认启用，也可显式设置 `SU2_CUDA_WALL_DISTANCE=CUBQL`。主机只提取壁面、处理 MPI 汇总并保留源区面片。求解器完成分区后，[设备初始化](../SU2_CFD/src/solvers/CEulerGPU.cu)直接使用各卡最终编号的坐标，覆盖自有节点与各层 halo。每个源区在每张卡上一次查询全部本地节点，多源区按距离取最小值。所有卡都需要完整壁面和树。无壁面时设备壁距置零。

[查询内核](../Common/src/geometry/wall_query.cu)把 FP64 距离写入求解器的 `v.distance`，每节点 8 字节。最近面编号仅用于线程内的等距判定。常规路径不分配全场 `Hit`，不回传距离、面编号或第一层高度，也不再把壁距从主机重新上传。主机节点上的壁距和最近面信息在此模式下不可用。需要主机几何字段时使用 ADT 或 VERIFY。普通场输出和迭代监控的传输规则不变。

**SST**　GPU 对每个自有无滑移壁面节点，取相邻非黏性壁面节点中大于 EPS 的最小壁距。若找不到，则用两倍控制体积（含周期体积）除以黏性壁面积法向量之和的模。第一层高度直接写入 `face.spacing`。首次迭代前，GPU 根据壁距和初始梯度计算混合函数和涡黏度。输出时使用与壁面摩擦力相同的剪应力、密度和分子黏度，将各壁面顶点的摩擦速度与运动黏度之比送至设备，乘以常驻第一层高度。仅回传各自有壁面顶点的 Y+，不回传距离、第一层高度或面编号。仅覆盖现有 CUDA_FLOW 支持的光滑壁面，未新增粗糙壁面或壁函数。

**验证模式**　`VERIFY` 保留完整的 `Hit` 回传和 CPU ADT 逐点对照。此时主机回写节点字段并计算 SST 间距，用于对照常驻模式的求解历史。严格验证会报告共享边或顶点的最近面编号差异，距离满足容差仍可能失败。cuBQL 失败不自动重建 ADT。

**遍历和计时**　使用 cuBQL `97a3918` 的内部 `points::detail::traverseDouble` 单循环遍历，叶节点仍执行 SU2 精确面投影。定义 cuBQL 的 `CUBQL_USE_LEGACY_POINT_TRAVERSAL` 可改回通用遍历。每个原始面在 GPU 上生成 FP64 AABB，扩展量为 `max(1e-25, 1e-6 × 该轴跨度)`。保留空指针、数量与大小溢出、面类型和 64 层栈限制。建树临时内存可用时使用同流分配。cuBQL 建树内部仍逐层回读节点计数。

设置 `SU2_CUDA_WALL_TIMING=1` 输出设备阶段耗时（毫秒）。`faces_h2d`、`aabb`、`bvh_build_refit`、`resident_query`、`sst_spacing` 和 `sst_blend_eddy` 为相邻 CUDA 事件的时间差，可包含首次模块加载和主机提交的空隙。计时复用现有完成点。主机时钟的 `host_pack` 和 `device_setup` 分别覆盖 CEulerGPU 构造中的参数处理与打包、设备求解器创建。常驻查询包含在 `device_setup` 内，勿重复相加。验证模式另列验证坐标上传和结果下载。

[单卡测试](../TestCases/cubql_wall_gpu_test.cu)独立编译，包含生产查询内核。使用实际目标架构和本地 cuBQL 路径替换示例参数。构建 Gram 对照版本时再加 `-DSU2_ADT_LEGACY_TRIANGLE`。在配置好设备可见性的环境中运行。

```bash
nvcc -std=c++17 -O3 --extended-lambda -arch=sm_120 -I/path/to/cuBQL TestCases/cubql_wall_gpu_test.cu -o wall_test
./wall_test
```

在已构建的 CPU 双精度 MPI 版本上运行以下离线测试。脚本复用 Meson 和 Ninja 的编译及链接参数，以 cuBQL 的 CPU 建树替代 CUDA 建树，复用生产代码的查询回调和 MPI 接口。

```bash
python3 TestCases/cubql_wall_offline.py build-cpu /path/to/cuBQL
```

### 迭代和数据流

1. [CFluidIteration::Solve](../SU2_CFD/src/iteration/CFluidIteration.cpp) 在预处理后创建 [CEulerGPU](../SU2_CFD/src/solvers/CEulerGPU.cpp)。主机将网格打包为边表、按节点排列的有符号邻边索引、控制体积和边界顶点表。保留角点处的标记顺序、修正后的对称面法向和力矩参考点。网格和初始守恒量仅上传一次。
2. [CEulerGPU.cu](../SU2_CFD/src/solvers/CEulerGPU.cu) 为二维及三维分别实例化显式和隐式内核，单卡录制完整单步 CUDA Graph，多卡录制本地更新或组装部分。每个分区按所选格式对每条内边计算一次通量与谱半径，隐式时还计算两侧的分块导数。节点线程按边方向累加，避免全场残差原子加。
3. [边界算子](../SU2_CFD/src/solvers/su2_bc.cuh) 先加入远场和进出口特征通量，再对滑移壁和对称面的法向动量、残差与矩阵行作投影。每个节点计算本地伪时间步。隐式路径给对角块加上伪时间项，再构建块 Jacobi 逆或分区 ILU(0) 因子。矩阵向量乘法直接读取边导数，投影非对角乘积，ILU 另存局部因子。
4. [FGMRES](../SU2_CFD/src/solvers/su2_krylov.cuh) 从零初值开始，预条件、矩阵向量乘法、点积归约、正交化、Givens 旋转、停止判断和回代均在 GPU 上。单卡图按最大迭代数录制，达到阈值后的剩余内核读取设备标志并跳过运算。显式模式直接推进。隐式模式按密度和内能变化限制更新量，再恢复原始变量。遇到非物理状态或求解失败时终止，建议先降低 CFL。
5. [两阶段归约](../SU2_CFD/src/solvers/su2_report.cuh) 计算更新前的残差 RMS、最大值及位置和时间步极值。[壁面载荷](../SU2_CFD/src/solvers/su2_loads.cuh) 使用更新后的压力计算各监控面和总气动力、力矩。CPU 每步接收一份报告和每个监控面及总计的系数，由原有 SU2 监控器处理历史记录及外层停机条件。
6. 非定常算例在每个物理步结束时，定常算例仅在命中输出频率或退出求解时下载流场、残差、本地时间步及启用的标量。主机端刷新写文件需要的原始变量和压力系数缓存。下一步仍读取显存中的流场，无需重新上传。频繁写全场文件会增加主机同步和 I/O 时间。

新增模型共用上述网格打包、图调度和归约框架。[输运算子](../SU2_CFD/src/solvers/su2_transport.cuh) 在设备上归约最大速度以设置人工可压缩系数。黏性计算保留节点梯度，时间步同时受对流和扩散谱半径限制。壁面牵引力、压力和总载荷分别归约，主机接收各监控面的系数和分离指标。SA、SST 和被动组分方程在流动更新后读取新流场。更新后的涡黏度用于下一步。标量 RMS 和最大值在设备上归约。写文件时主机刷新输出缓存，GPU 内部的状态继续用于下一步。

[MUSCL 重构](../SU2_CFD/src/solvers/su2_reconstruction.cuh) 沿边投影节点梯度。关闭 `LOW_MACH_CORR` 时，`ROE`、`MSW` 从温度和压力恢复密度并修正焓。其余迎风格式以及启用低马赫数修正的迎风格式直接重构速度、压力、密度和焓。滑移壁和对称面先修正梯度。重构压力、密度或 Roe 声速平方无效时，对应边至少 20 步使用一阶值，关闭 `LOW_MACH_CORR` 的 Roe 还会增强熵修正。黏性项和谱半径继续使用节点值。隐式矩阵包括黏性应力、热传导、应力做功和远场边界的近似导数，无滑移壁的动量行施加强约束。

[湍流推进](../SU2_CFD/src/solvers/su2_turbulence.cuh) 在流动更新后组装 SA 单方程或 SST 的 2×2 耦合块，使用独立的 FGMRES 求解和松弛更新。矩阵与 Krylov 工作区复用流动求解的显存。SA 非对称扩散及 SST 交叉扩散按行方向计算，对角块遵循 SU2 标量求解器的着色或列求和策略。SST 在状态方程中扣除湍动能，在远场焓中计入自由流湍动能，壁面 ω 取决于最近邻距离。更新后重新计算混合函数、涡黏度和下一步所需的热力学量。

**三维流动线性算子**　原生 FGMRES 的流动 SpMV 和 `SU2_CUDA_LU_SGS=LEVEL` 的流动前后代使用[线程束内协作](../SU2_CFD/src/solvers/su2_flow_rows.cuh)。每个线程束同时处理 6 个块行，每行 5 个线程，分别负责密度、三个动量分量和能量。组内通过 shuffle 交换分量，保留原有边顺序及块内点积顺序。SpMV 在累加非对角项后施加边界投影，LU-SGS 对每个有符号的非对角块先施加行约束。分区 SpMV 包括跨区邻居，LU-SGS 仅访问本地依赖。沿用已有边 Jacobian，不额外分配完整的 LDU 矩阵。二维、SA/SST 输运和其他预条件器的三角扫掠保留各自的执行方式。可用[算子测试](../TestCases/cuda_lusgs_test.cu)核对原内核、协作内核及串行参考解。

**SpMV 与分层 LU-SGS 的共享索引**　使用三维可压缩流原生隐式求解器，且配置了 `LINEAR_SOLVER_PREC= LU_SGS` 和 `SU2_CUDA_LU_SGS=LEVEL` 时，默认在各分区的 GPU 上构建一次共享索引。构建在第一次迭代和 CUDA Graph 捕获之前完成。两个算子共用已有的有符号边号和行偏移，仅新增每个有向邻接项的邻点编号及每个自有节点的上下三角分界，各占 4 字节。SpMV 按原顺序遍历完整行。分层 LU-SGS 在下三角项连续排在前面时只扫描对应区间，遇到交错行则扫描整行并逐项判断，两种情况都排除跨区邻点和自身。索引不含矩阵数值，更新 Jacobian 时无需重建。

显存紧张或需要对照时，在启动前设置 `SU2_CUDA_FLOW_INDEX=0` 可关闭共享索引，仍使用每行 5 线程的协作内核。默认启用时，主进程日志中的 `CUDA shared flow index for SpMV and LEVEL LU-SGS` 给出本地条目数与分配字节数。其他预条件器和二维求解不分配此索引。

**单卡显存预算**　令点数为 P，边数为 E，每点未知量数为 N（二维 4，三维 5），FGMRES 有效窗口为 m。双精度隐式路径相比显式路径主要增加 `16N²(E + P) + 16N(m + 1)P` 字节，包含边导数、对角块及逆、基向量、预条件方向和解增量。ILU 另需约 `16N²E_local` 字节保存非对角因子，其中 E_local 为分区内部边数。另需网格、索引、状态、残差、归约、Hessenberg 矩阵、CUDA 上下文与图的空间。先按网格估算，再实测峰值。m 增大同时增加显存、正交化和图中内核数量。当前按 32 位索引打包，边数不能超过 2³¹−1。

### 自适应 CFL 和重启 FGMRES

[可直接运行的三维 SST 周期箱体](../QuickStart/rans_sst_implicit_cuda.cfg)同时启用 Sutherland、二阶 MUSCL、分离式隐式求解及以下配置。将 `SU2_CUDA_GPUS` 设为 1、2 或 4 即可切换卡数。

```ini
CFL_ADAPT= YES
CFL_ADAPT_PARAM= (0.5, 1.15, 0.1, 1.0, 0.1, 1)
LINEAR_SOLVER= RESTARTED_FGMRES
LINEAR_SOLVER_RESTART_FREQUENCY= 4
LINEAR_SOLVER_ITER= 20
LINEAR_SOLVER_ERROR= 1E-11
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ILU_FILL_IN= 0
```

- [自适应 CFL](../SU2_CFD/src/solvers/su2_adaptive_cfl.cuh)在设备上根据全局线性残差、残差变化趋势和逐点松弛更新伪时间步。多卡共享全局判断，各卡更新本地节点。双时间步在物理步切换时重置历史。`TIME_STEPPING` 禁用自适应 CFL。
- `FGMRES` 的窗口等于总迭代上限。`RESTARTED_FGMRES` 取重启频率与总上限中的较小值，重启时用累计解重新计算 `b − Ax`。有效窗口为 1～1000，重启总上限 65535。提前收敛后内核跳过有效计算，仍有图调度及多卡通信开销。建议按需要设置上限。
- [ILU(0)](../SU2_CFD/src/solvers/su2_ilu.cuh) 在初始化阶段由 CPU 建立局部稀疏结构并着色。GPU 每次组装后进行数值分解、前代和回代。多卡采用无重叠的分区块 Jacobi，每卡仅分解本地子矩阵。矩阵向量乘法保留跨区耦合。不同着色或分区的线性步数可不同，比较时需检查线性收敛阈值和物理量。正填充级数和全局跨分区消元尚未实现。
- 双向平移以及扇区旋转与轴向平移相交的回归见 [多对周期测试](../TestCases/cuda_multi_periodic_regression.py)。匹配点按配置顺序逐对处理，周期供体与普通邻点使用独立的交换索引。

### 常驻分块 LU-SGS

在隐式 `CUDA_FLOW` 中设置 `LINEAR_SOLVER_PREC= LU_SGS`，可搭配 `FGMRES` 或 `RESTARTED_FGMRES`。RANS 还需设置 `TIME_DISCRE_TURB= EULER_IMPLICIT`。使用原生求解器时不设置 `SU2_CUDA_AMGX`。

| 环境变量 | 执行顺序 |
| --- | --- |
| `SU2_CUDA_LU_SGS=MULTICOLOR`（默认） | 在分区内复用 ILU 的图着色，按颜色前代，按逆序回代。重排行会改变预条件器 |
| `SU2_CUDA_LU_SGS=LEVEL` | 对本地编号的下三角与上三角分别计算依赖层。保持原行序的代数结果，深度大的网格将启动更多内核 |
| [`SU2_CUDA_LU_SGS=LINE`](../SU2_CFD/src/solvers/su2_lusgs_line.cuh) | 按几何耦合提取强连接线，线内求解块三对角系统，线间按颜色前代和回代 |
| [`SU2_CUDA_LU_SGS=JACOBI`](../SU2_CFD/src/solvers/su2_lusgs_jacobi.cuh) | 并行近似两个三角求解。`SU2_CUDA_LU_SGS_SWEEPS` 指定每个方向的 Jacobi 次数，默认 3，范围 1–64 |
| [`SU2_CUDA_LU_SGS=RAS`](../SU2_CFD/src/solvers/su2_lusgs_ras.cuh) | 每个 GPU 的自有点分为多个逻辑子域，扩展一环并分别做多色 LU-SGS，只回写核心区。`SU2_CUDA_RAS_DOMAINS` 默认 4，范围 2–64 |
| `SU2_CUDA_TRUE_RESIDUAL=1` | 解出增量后重新计算 `‖b−AΔx‖₂/‖b‖₂`，右端为零时记录绝对范数。检查包括通信并计入迭代时间。原生求解器保留迭代估算值判断 Krylov 停止和自适应 CFL，复算值用于历史输出 |

[LU-SGS 内核](../SU2_CFD/src/solvers/su2_lusgs.cuh)以原始对角块 D、下三角 L、上三角 U 顺序求解 `(D+L)y=r` 和 `(D+U)z=Dy`。复用边矩阵和边界行约束，流动块为 4×4 或 5×5，SA 为 1×1，SST 为 2×2。单进程多卡和每进程一卡均采用分区块 Jacobi 组合，每张卡独立完成前后代，跨区耦合留在分布式 FGMRES 的矩阵向量乘中。构建求解器时只做一次符号调度，MPI 日志仅显示第 0 分区的层数。

**三种扩展方法**　均用于原生 FGMRES，流动、SA 和 SST 共用拓扑，各自使用本方程的块系数。多卡时每个分区内部独立使用这些预条件器，跨 GPU 的矩阵项保留在外层矩阵向量乘中。三种扩展的多卡执行路径尚待实机验证。

- LINE 以对偶面面积除以点间距离估计强度。候选边至少达到两个端点各自最强连接的一半。按强度贪心建线，限制每条线最多 32 个节点，不成线的点保留为单点块。线内仅保留相邻线点构成的块三对角，其他同线边仍参与外层算子。线之间着色，正向和反向逐色扫掠。每次线性求解重新分解当前对角线块，开销计入迭代。
- JACOBI 在前代从零开始计算 `y ← D⁻¹(r−Ly)`，在回代从最终的 y 开始计算 `z ← y−D⁻¹Uz`。每次更新只读取上一轮结果。基准脚本以 `tri` 表示该方法，以 `jacobi` 表示原生块 Jacobi。
- RAS 按本地连续编号分核心区，只向本 GPU 持有的邻点扩一层。子域数最多等于本地自有点数。重复点只在局部求解时使用，回写时每个节点只写一次。日志打印子域数、重叠层数和重复点总数。未实现跨 MPI 进程重叠。单域或无重叠的结果不能用来验证 RAS，基准脚本会拒绝这种结果。

从仓库根目录运行下列检查。将 GPU 编号、CPU 亲和性及可执行文件路径换成实际环境值。

- 已有 `CUDA_VISIBLE_DEVICES` 时，`--ids` 用从零开始的逻辑位置。比如可见列表为 `5,4` 时，`--ids 0 --counts 1` 选择列表中的第一张卡。空列表、重复编号和越界请求会在启动前报错。未设置可见列表时可指定设备编号或 UUID。
- 默认每进程一卡。使用 `--local` 时，一个进程驱动多卡，只需要一个 CPU 编号。默认跳过不支持的单进程多卡 AmgX 组合，手动要求该组合会报错。`command.json` 分别记录进程数和卡数。
- `--amgx-profile`、`--amgx-selector`、`--amgx-comm` 优先于对应的 `SU2_CUDA_AMGX_*` 环境变量。`--amgx-compact` 等价于 `--amgx-profile COMPACT`。脚本核对实际模型、求解后端、聚合设置及多卡通信方式。SA、SST 历史必须含有湍流线性迭代数和残差。线性残差的对数为负无穷时按零处理。
- 默认比较八种方法。可加 `--methods line tri ras --tri-sweeps 3 --ras-domains 4` 单独比较三种扩展。单独运行 `python3 TestCases/test_cuda_preconditioners.py` 可在不使用 GPU 的情况下检查脚本。CUDA 测试同时覆盖链式依赖、跨线程块宽层以及真残差复算对自适应 CFL 的影响。

MPI_DIRECT 需要 CUDA-aware MPI，脚本将配置、命令、日志、逐步历史与统计保存在新目录。

```bash
nvcc -std=c++17 -O1 -arch=native TestCases/cuda_lusgs_test.cu -o /tmp/check_lusgs
/tmp/check_lusgs
for method in line jacobi ras; do
  nvcc -std=c++17 -O1 -arch=native "TestCases/cuda_${method}_check.cu" -o "/tmp/check_${method}" || exit 1
  "/tmp/check_${method}" || exit 1
done
python3 TestCases/cuda_preconditioners.py ./build/SU2_CFD/src/SU2_CFD ./prec-results \
  --ids 0 1 2 3 --cpus 0 1 2 3 --counts 1 2 4 --grids 1M 10M \
  --families euler sst --steps 40 --target 0.4 --budget 8 --window 4 --cfl 2 --tol 1e-3
```

`--target` 表示相对首步密度 RMS 下降的十进制数量级，脚本继续完成全部固定步数。`hit_step` 记录首次达标。`--hold` 指定连续达标步数，默认为 20。`sustained_step` 和 `sustained_seconds` 记录首个完整窗口结束的步号及从首步开始的累计迭代时间，缺少完整窗口时均为 `null`。`ending_streak` 记录末段连续达标步数，便于识别反弹。短程测试用于比较预条件器及强扩展性能，不能替代气动力稳态收敛验证。脚本仅累加 `FlowIterTime(s)`，保留首步、求解期间的矩阵更新、预条件构建、通信和真残差重算。

### 自适应隐式迭代计时

2026-12-15，在共享主机上对 1,000,000 和 10,000,000 个节点的三维 Euler 箱体各跑 20 步，网格分别为 125 × 100 × 80、250 × 200 × 200。采用一阶 Roe、重启窗口 4 和自适应 CFL。CPU 基准为 Xeon Gold 6530 的 8 个物理核，GPU 为 RTX 6000D。每组运行一次，仅累加 `FlowIterTime(s)`，含首步、预条件数值分解和跨卡同步，排除初始化、网格分区、符号着色和文件输出。图分区策略在双卡保留线性划分，四卡选用图划分。

| 预条件 | 节点 | CPU 8 核 / s | 1 卡 / s | 2 卡 / s | 4 卡 / s | 相对 CPU 加速比，1 / 2 / 4 卡 | 并行效率，2 / 4 卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jacobi | 100 万 | 9.1037 | 0.6172 | 0.3279 | 0.1929 | 14.75× / 27.77× / 47.20× | 94.13% / 79.99% |
| Jacobi | 1000 万 | 92.2056 | 6.2223 | 3.3705 | 1.6949 | 14.82× / 27.36× / 54.40× | 92.31% / 91.78% |
| ILU(0) | 100 万 | 16.8370 | 1.1008 | 0.7202 | 0.5475 | 15.30× / 23.38× / 30.75× | 76.43% / 50.26% |
| ILU(0) | 1000 万 | 162.0701 | 11.3336 | 7.1018 | 3.5185 | 14.30× / 22.82× / 46.06× | 79.79% / 80.53% |

加速比为同一行的 CPU 耗时除以 GPU 耗时。并行效率为单卡耗时除以卡数与多卡耗时的乘积。Jacobi 使用初始 CFL 0.8、线性上限 8、目标 `1e-8`，部分步达到上限时尚未满足该目标。ILU(0) 使用初始 CFL 0.4、上限 16、目标 `1e-11`，各步均满足目标。两组参数不同，表格用于比较同配置的硬件扩展性。两组 Jacobi 和百万点 ILU 采用合并周期边界及 Sutherland 前的隐式实现，千万点 ILU 使用 `970b2bcd51` 合并版。上述箱体均未使用周期面及黏性项。

**同一残差降幅**　下表累计至 `log10(rms[Rho])` 比首行下降至少 0.3 的第一步，约为密度 RMS 减半。每行各设备的达标步数相同。这项短程测试不能说明最终稳态收敛耗时。

| 预条件 | 节点 | 达标步 | CPU 8 核 / s | 1 卡 / s | 2 卡 / s | 4 卡 / s | 四卡相对 CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jacobi | 100 万 | 9 | 4.1699 | 0.2787 | 0.1490 | 0.0845 | 49.37× |
| Jacobi | 1000 万 | 8 | 37.7409 | 2.4919 | 1.2848 | 0.6776 | 55.69× |
| ILU(0) | 100 万 | 14 | 11.8879 | 0.7609 | 0.4975 | 0.3907 | 30.42× |
| ILU(0) | 1000 万 | 13 | 104.3131 | 7.1818 | 4.6050 | 2.2080 | 47.24× |

**CFL 诊断**　千万点 ILU 的前 20 步采用相同的 CFL，逐步线性尺度 RMS、气动力及时间步通过对照。第 20 步结束时，CPU 为下一步将 CFL 重置为 0.2，三组 GPU 保持 0.8。横向动量残差约为 `1e-19`，取对数后影响全方程平均变化量。按各自残差历史独立复算，CPU 为 2.047，单、双、四卡为 1.927、1.995、1.931。SU2 的重置阈值为 2。若按这个决定继续计算，收敛轨迹可能分开。脚本对末行未使用的 CFL 分歧发出警告，并要求两端各自符合控制规则，其他步仍逐行比较。

复现时为每次测试指定新目录。输出 `scaling.csv` 和 `time_to_drop.csv`，未达标的步数和耗时留空。改用 `--adaptive JACOBI` 可运行另一组参数。

```bash
python3 TestCases/cuda_scaling.py build-gpu/SU2_CFD/src/SU2_CFD "$out/ilu-10m" \
  --adaptive ILU --rho-drop 0.3 --mesh 250 200 200 --steps 20 --repeat 1 --threads 8 --gpus 1 2 4
```

### 纯求解迭代计时

在单区算例的 `HISTORY_OUTPUT` 中选用 `FLOW_ITER_TIME`，读取 CSV 的 `FlowIterTime(s)`。每一步从进入 CPU 的 `Iterate` 或 GPU 的 `Step` 前开始，到该调用返回为止。包含残差、载荷和 GPU 统计回传及同步，排除初始化、顶点牵引后处理、历史监控、全场下载与输出。原有 `ITER_TIME` 为相邻监控点之差，会包含上一步的写盘时间。

#### 百万与千万节点的强扩展测试

三维箱体使用 125×100×80 和 250×200×200 个节点，分别有 969,804 和 9,860,649 个六面体。Euler 用一阶 Roe，SST 对流动与湍流均用二阶 MUSCL。两者均为定常隐式 FGMRES/Jacobi，每次线性求解最多 8 步。箱体使用原有壁面、远场及适用的对称边界，周期边界通过独立回归验证。

CPU 用 Xeon Gold 6530 的 8 个物理核（0–7）。RTX 6000D 按 5、4、3、2 的顺序取前 1、2、4 张，均支持 P2P，第四张跨 NUMA。每项取一次完整 20 步，含首步，仅累加 `FlowIterTime(s)`。单位为秒。相对 CPU 的加速比按单、双、四卡排列。强扩展加速比为 T₁/Tₙ，效率为 T₁/(nTₙ)，单卡为 1× 和 100%。

| 模型 | 节点 | CPU 8 核 | 单卡 | 双卡 | 四卡 | 相对 CPU 倍数 | 双卡加速 / 效率 | 四卡加速 / 效率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Euler | 1,000,000 | 8.4341 | 0.6218 | 0.3163 | 0.1705 | 13.56 / 26.66 / 49.48 | 1.966× / 98.3% | 3.648× / 91.2% |
| Euler | 10,000,000 | 89.5735 | 6.4316 | 3.4849 | 1.6618 | 13.93 / 25.70 / 53.90 | 1.846× / 92.3% | 3.870× / 96.8% |
| MUSCL SST | 1,000,000 | 11.4688 | 0.8035 | 0.4326 | 0.2489 | 14.27 / 26.51 / 46.09 | 1.857× / 92.9% | 3.229× / 80.7% |
| MUSCL SST | 10,000,000 | 142.8494 | 7.8411 | 4.0246 | 2.0954 | 18.22 / 35.49 / 68.17 | 1.948× / 97.4% | 3.742× / 93.6% |

四卡下，百万节点的切边数由 57,006 降至 18,392，首层交换节点由 38,468 降至 36,002。千万节点的切边数由 272,660 降至 90,000，首层交换节点由 182,670 降至 180,000。双卡下原编号首层交换量更低，两种尺寸都保留了原划分。百万节点旧版四卡 Euler 和 SST 分别用 0.1688、0.2469 秒。通信量虽降低，本轮未观察到四卡迭代时间改善。上表衡量增加设备的收益。

测试主机共享，未锁频。两次 GPU 计算重叠的试跑已整组剔除并复测。千万节点 SST 的 CPU 数据采用独立复测。多卡计时使用图分区及紧凑交换版本 `43457f3a57`，CPU 和单卡沿用相同求解路径。后续周期边界版本 `190e8d7088` 单独通过 1、2、4 卡回归。脚本同时校验逐步历史和实际设备数，并生成 `scaling.csv`。

```bash
export CUDA_VISIBLE_DEVICES=5,4,3,2
out=$(mktemp -d)
for model in euler rans_sst
do
  for mesh in "125 100 80" "250 200 200"
  do
    taskset -c 0-7 python3 TestCases/cuda_scaling.py build-gpu/SU2_CFD/src/SU2_CFD \
      "$out/$model-${mesh%% *}" --model "$model" --mesh $mesh --steps 20 --repeat 1 \
      --threads 8 --gpus 1 2 4 --partition GRAPH
  done
done
```

#### 分布式 FGMRES 与双卡实测

在同一台机器上用 8 个物理核（32–39，每核一个 OpenMP 线程）和 NVIDIA RTX 6000D 实测。单卡使用 GPU 5，双卡使用 GPU 5 和 4，位于同一 NUMA 节点，支持对等访问。测试期间 GPU 4 有其他作业，结果反映共享负载。三轮交替执行顺序，每轮累加全部 `FlowIterTime(s)`，以三次累计时间的中位数相除。CPU 与 GPU 使用同一可执行文件、相同网格和离散参数。Euler 为一阶隐式 Roe，SST 为流动与湍流均启用 MUSCL 的二阶隐式计算。每个线性系统最多迭代 8 次。

| 算例 | 点数 | 步数 | CPU 8 核 | 单卡 | 双卡 | CPU / 单卡 | CPU / 双卡 | 单卡 / 双卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 隐式 Euler | 105,105 | 40 | 1.67003 s | 0.13714 s | 0.09649 s | 12.18× | 17.31× | 1.42× |
| 二阶隐式 SST | 105,105 | 40 | 2.29869 s | 0.18711 s | 0.15714 s | 12.29× | 14.63× | 1.19× |
| 隐式 Euler | 813,345 | 20 | 7.41644 s | 0.50531 s | 0.29197 s | 14.68× | 25.40× | 1.73× |
| 二阶隐式 SST | 813,345 | 20 | 9.24604 s | 0.66258 s | 0.40714 s | 13.95× | 22.71× | 1.63× |

105,105 点网格还在同轮比较了优化前的双卡版本（`505e19be36`）。Euler 从 0.21415 秒降至 0.09649 秒，改进 2.22 倍。SST 从 0.32825 秒降至 0.15714 秒，改进 2.09 倍。新版双卡的单轮累计时间范围分别为 0.08685–0.10685 秒和 0.14002–0.17429 秒。结果只衡量指定步数的迭代耗时。

[计时脚本](../TestCases/cuda_scaling.py)同时检查 CPU 与 GPU 的逐步残差、线性迭代和载荷。可用 `--baseline` 指定旧版双卡可执行文件。运行目录中每轮单独保留配置、日志和历史 CSV。请按机器的实际拓扑调整核号和卡号。

```bash
export CUDA_VISIBLE_DEVICES=5,4
out=$(mktemp -d)
for model in euler rans_sst
do
  taskset -c 32-39 python3 TestCases/cuda_scaling.py build-gpu/SU2_CFD/src/SU2_CFD \
    "$out/$model" --threads 8 --repeat 3 --model "$model" --mesh 65 49 33 --steps 40
  taskset -c 32-39 python3 TestCases/cuda_scaling.py build-gpu/SU2_CFD/src/SU2_CFD \
    "$out/large-$model" --threads 8 --repeat 3 --model "$model" --mesh 129 97 65 --steps 20
done
```


#### MUSCL 二阶隐式 SST

将 [SST 示例](../QuickStart/rans_sst_box_cuda.cfg) 的 `MESH_BOX_SIZE` 改为 `(65,49,33)`，`ITER= 40`，`LINEAR_SOLVER_ITER= 8`。105,105 点，308,368 条边，流动和湍流均使用 Venkatakrishnan 限制器。两端使用同一可执行文件，仅切换两个 CUDA 开关。使用 `OMP_PLACES=cores OMP_PROC_BIND=true taskset -c 0-7 SU2_CFD -t 8 run.cfg`，GPU 使用一张 RTX 6000D。每轮累加 `FlowIterTime(s)`，取三轮累计时间的中位数相除。

| 计入步数 | CPU 8 物理核 | 单卡 GPU | CPU 每步 | GPU 每步 | 纯迭代加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 40 步 | 2.31290 s | 0.18926 s | 57.822 ms | 4.732 ms | **12.22×** |
| 去掉前 5 步 | 1.96308 s | 0.16491 s | 56.088 ms | 4.712 ms | 11.90× |

三轮 CPU 分别为 2.31452、2.31290、2.27567 秒，GPU 为 0.18929、0.18926、0.18923 秒。逐步核对残差、气动力和两个线性系统的迭代数与相对残差。末轮最终重启场中 k 和 ω 的最大绝对差分别为 6.08×10⁻¹⁸ 以内和 1.57×10⁻¹³ 以内。此测量只反映该网格和固定步数的迭代耗时，未衡量达到指定收敛阈值的总耗时。

#### 历史隐式 Euler 基准

三维箱体 105,105 点，8 个 OpenMP 线程分别绑定物理核 0 至 7，GPU 为一张 RTX 6000D。CPU 和 GPU 各执行三轮，每轮 40 步，每步 8 次线性迭代。相同可执行文件，两个开关同时切换，保留中间写盘。各取三轮累计求解时间的中位数相除。

| 版本与计入步数 | CPU 累计 | GPU 累计 | CPU 每步 | GPU 每步 | 纯迭代加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 显式输运版，40 步 | 3.02699 s | 0.14496 s | 75.675 ms | 3.624 ms | **20.88×** |
| 显式输运版，去掉前 5 步 | 2.58812 s | 0.12669 s | 73.946 ms | 3.620 ms | 20.43× |
| 计时初版，40 步 | 1.82536 s | 0.14305 s | 45.634 ms | 3.576 ms | 12.76× |
| 计时初版，去掉前 5 步 | 1.57830 s | 0.12497 s | 45.094 ms | 3.571 ms | 12.63× |

显式输运版（`3a67c1e86a`）的三轮累计时间为 CPU 2.99668、3.03593、3.02699 秒，GPU 0.14505、0.14488、0.14496 秒。计时初版（`ae00a485c7`）三轮 40 步累计耗时依次为 CPU 3.03161、1.67657、1.82536 秒，GPU 0.14432、0.14282、0.14305 秒。共享主机的 CPU 计时波动较大。两批次均核对残差、载荷和线性步数。两次 GPU 耗时接近，加速比的变化主要来自 CPU 耗时波动。上述比值只适用于该隐式 Euler 算例。

### 对照测试

二阶与隐式扩展后的回归脚本共 24 项检查，覆盖二维 NACA0012 和三维箱体，包括无黏二阶、隐式层流、隐式 SA、显式 V1994m、双二阶隐式 V2003m、线性提前收敛和 Wang 限制器。20 步隐式 SST 的二维和三维重启场中，ω 的最大绝对差分别为 1.89×10⁻¹⁰ 和 2.13×10⁻¹⁴。二阶隐式 SA 和 SST 三维算例的 Compute Sanitizer memcheck 均为 0 错误。

另对二维 SST 翼型和三维 SA 箱体各做 200 步隐式对照。翼型的流动与湍流重构均用 Venkatakrishnan 限制器，两个 κ 均取 0.25。最终 k、ω 的最大绝对差约为 1.08×10⁻¹⁷ 和 1.31×10⁻¹⁰。箱体仅对 SA 开启二阶重构，最终工作变量最大绝对差约为 7.45×10⁻²⁰。这些测试检查离散实现的一致性，未验证网格收敛阶或工程预测精度。

#### 早期显式输运版

在两个维度中分别测试 INC_EULER、NAVIER_STOKES、RANS-SA 和 NAVIER_STOKES 加两条质量分数输运方程。每组检查 20 步历史数据及每个网格点，二维 5,233 点，三维 819 点。回归脚本中，八组的重启物理量最大绝对差均低于 2×10⁻¹⁵。比较包括压力、速度或守恒变量，SA 还检查工作变量，组分还检查每条输运方程的结果。另对四种三维路径运行 Compute Sanitizer memcheck，均报告零错误。该对照验证离散实现的一致性，尚未做湍流工程算例的网格无关性研究或多组分物性耦合验证。

### 端到端验证

测试环境为 Xeon Gold 6530、单张 NVIDIA RTX 6000D、CUDA 13.4 和 Release 双精度构建。计时比较使用同一可执行文件、同一网格、同一离散和相同线程数。用 `OMP_PROC_BIND=close`、`OMP_PLACES=cores` 固定线程位置，以 `/usr/bin/time -f '%e'` 测量进程总耗时，含初始化与文件输出。

| 算例 | CPU | 单卡 GPU | 核对结果 |
| --- | ---: | ---: | --- |
| NACA0012，5,233 点，4 线程，三轮总耗时中位数 | 3.19 s | 0.83 s | 两端均用 643 步达到 log₁₀(RMS 密度残差) < −8，约 3.84 倍加速 |
| 三维箱体，105,105 点，8 线程，单轮总耗时 | 7.24 s | 4.02 s | 40 步含中途输出，逐点守恒量最大绝对差 2.22×10⁻¹⁵，未测收敛时间 |

- 翼型三轮进程耗时依次为 CPU 3.19、3.21、3.19 秒，GPU 0.83、0.85、0.80 秒。末步 CL 为 0.253512858，CD 为 0.03888252867。最后一轮无量纲重启场最大绝对差约 4×10⁻¹⁵。以上为该机及这些配置的结果，不能外推到其他离散、模型或硬件。
- [回归脚本](../TestCases/cuda_flow_regression.py) 对二维翼型和 819 点三维斜入流箱体各运行 20 步显式和隐式推进，比较每步残差、气动力和最终所有点的守恒量。RMS 从对数恢复后比较，相对容差 1e−8，绝对容差 1e−14，其他字段绝对容差 1e−9。另检查再正交、线性迭代提前停止和 Wang 限制器的全域极差计算。
- 翼型示例只将 `ITER` 改为 30，使用单线程。Nsight Systems 记录 2,431 次内核执行。首次内核前上传 7 个数组，迭代中主机向设备传输为零。该无黏 Euler 算例仅有一个监控面，每步回传 136 字节状态和 256 字节载荷，共 392 字节。最后一次输出另回传两份 167,456 字节的场和 41,864 字节步长。Compute Sanitizer 的 memcheck 报告 0 错误。

在上述翼型运行目录中可复查。先将迭代上限改为 30，并保持输出频率大于 30。

```bash
nsys profile --sample=none --cpuctxsw=none --cuda-graph-trace=node -t cuda \
  -o flowtrace SU2_CFD -t 1 inv_NACA0012_cuda.cfg
nsys export --type sqlite -o flowtrace.sqlite flowtrace.nsys-rep
compute-sanitizer --tool memcheck --error-exitcode=1 SU2_CFD -t 1 inv_NACA0012_cuda.cfg
```

用以下查询检查第一至最后一个内核之间的拷贝。最后一步的统计量在最后一个内核之后返回，因此这个区间只记录前 29 步的报告。去掉时间条件可看到初始化、全部 30 步报告及输出。

```sql
SELECT copyKind, bytes, COUNT(*)
FROM CUPTI_ACTIVITY_KIND_MEMCPY
WHERE start >= (SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL)
  AND end <= (SELECT MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL)
GROUP BY copyKind, bytes
```

## 下一阶段开发与验收

每个阶段保留 CPU 基准和独立开关。先做单算子对照，再对照单步场、整段收敛历史、最终物理量和端到端耗时。每次扩展都要复查数据传输，避免在迭代中引入整场主机副本。

| 顺序 | 实施内容 | 主要验收条件 |
| --- | --- | --- |
| 1 | 加入入口剖面文件和二阶稳定性保护 | 二维光滑解网格加密阶次、跨声速翼型激波位置、非物理点数、CL 和 CD 与同配置 CPU 一致 |
| 2 | 扩展导热模型、共轭传热边界、SST 修正项、不可压缩黏性流和多组分物性反馈，逐项核对隐式耦合 | 平板摩阻、热流、壁面距离、湍流变量及翼型压力分布。每个子方程独立检查残差和耦合顺序 |
| 3 | 设备端多重网格限制、延拓和平滑，扩展预条件器。扩展非定常重启与变步长，动网格在设备上更新体积和法向 | 层间守恒、非定常时间精度、网格运动下均匀来流保持、同收敛阈值下的总耗时和显存峰值 |
| 4 | 多区与重叠网格分离供体搜索、插值权重更新、设备插值和守恒校核。扩展到跨进程多卡，按进程绑定设备，通信和内部行计算重叠 | 单区与分区界面守恒，单卡与多卡解及载荷对照，1、2、4 卡端到端扩展效率。验证前保留多进程保护 |

## 兼容路径，仅加速线性求解

下文各项均使用 `CUDA_FLOW= NO`。可用于当前完整 GPU 迭代尚未覆盖的配置，实际支持范围取决于线性求解器。

运行已有可压缩流算例时，在配置文件中设置以下选项。已有同名键应直接修改。进入算例目录后运行 `SU2_CFD -t 4 case.cfg`，保留网格和重启文件的相对路径。

```ini
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= JACOBI
ENABLE_CUDA= YES
```

首次成功执行 GPU 稀疏矩阵向量乘法（SpMV）后，日志出现 `CUDA linear solver on device ...`，其中编号是进程可见的逻辑设备号。用 `CUDA_VISIBLE_DEVICES` 选择物理卡。如果开启 CUDA 后没有可见设备，程序会在配置阶段报错。切回 CPU 只需设 `ENABLE_CUDA= NO`，默认关闭。纯 CPU 构建可省略两个 CUDA 构建选项。

### 计算分工与代码位置

基线已具备 CUDA 内核。本分支保留已有的数值离散和 CPU 路径。以隐式 Euler 为例，执行过程如下。

| 阶段 | 计算与数据位置 | 代码入口 |
| --- | --- | --- |
| 网格、梯度、通量、边界条件和隐式组装 | CPU 和 OpenMP 形成残差与分块 Jacobian | `SU2_CFD/include/solvers/CFVMFlowSolverBase.inl` 的 `ImplicitEuler_Iteration` |
| 进入求解 | 网格拓扑不变时复用设备稀疏索引。每次求解传入矩阵数值、右端项、解的初值 | `Common/include/linear_algebra/CSysSolve.hpp` 和 `CMatrixVectorProduct.hpp` |
| Krylov 迭代 | GPU 处理分块 LDU 矩阵乘法、Jacobi 或 ILU、向量表达式和归约。基向量保留在显存，CPU 处理小型稠密问题和停止判据 | `Common/src/linear_algebra/CSysMatrixGPU.cu`、`CSysVectorGPU.cu`、`CSysSolve.cpp` |
| 返回求解器 | 拷回解增量，在 CPU 上更新流场、通信和输出 | `DownloadSolution` 和 `CompleteImplicitIteration` |

#### 本分支的改动

- Meson 从 CUDA Toolkit 同时获取头文件和运行库。修正不启用 MPI 时暴露的接口与测试头文件路径。
- `CSysVector` 在首次上传或作为内核输出时分配显存。同尺寸复用，尺寸改变或析构时释放。只有发起设备操作的主线程能分配，其他线程构造只读表达式时不触发分配。
- 将 `multiDot` 的输出矩阵分块，单次最多处理 64 个点积，直接写入完整矩阵，再一次性拷回。移除原先 256/64 个输入向量及 1024 个输出的单次求解限制。保留上层求解器的子空间限制。按现有 256 线程块计算，双精度动态共享内存最多为 4 KiB。
- 新增设备可用性检查、首次成功执行 SpMV 的日志、[单元测试](../UnitTests/Common/linear_algebra/cuda_vector_tests.cpp) 和 [CPU/GPU 对照脚本](../TestCases/cuda_regression.py)。

#### 使用边界

- CPU 组装、GPU 求解线性系统的混合路径仍限单进程。可压缩常驻求解支持 MPI 一进程一卡。
- GPU 矩阵乘法要求方形块，设备预条件要求 `nVar² ≤ 1024`。不求解隐式线性系统的显式流动算例不会从这条路径获益。
- 基线还实现了 LU-SGS 和部分量化路径。此次验收范围是双精度 FGMRES、Jacobi 和 ILU。前向自动微分不支持，反向自动微分、混合精度、直接解法、其他物理模型和多区耦合未验收。
- GPU ILU 使用多色迭代分解和分层三角求解，`LINEAR_SOLVER_ILU_GPU_SWEEPS` 默认 2。CPU 与 GPU 的 ILU 中间残差可不同，应按相同收敛阈值判断最终物理量与总耗时。

### 验证和性能

本次使用 Linux、Xeon Gold 6530、单张 RTX 6000D、CUDA 13.4、GCC 11.4、Meson 1.8.2。使用 Release 构建和双精度。两个后端使用同一个 CUDA 版 `SU2_CFD`，只切换 `ENABLE_CUDA`。本次构建复用了本地的 Eigen 3.4 和 MEL。另编译了关闭 CUDA 的版本，核对了短算例的 CPU 结果和误开 CUDA 的报错。

#### 正确性

1. `[CUDA]` 的 3 项测试共 1710 个断言通过。覆盖无卡 CPU、显存复用、变长重新分配、带偏移及 ghost 点的点积，矩阵大小为 1×257、257×1、35×33 和 5×7。
2. 回归脚本基于 [NACA0012](../QuickStart/inv_NACA0012.cfg)，设 `MGLEVEL=0`、`CFL_NUMBER=1`，执行 8 步。1 和 4 个 OpenMP 线程均通过。Jacobi 逐步比较残差、升阻系数和线性迭代，容差为相对 1e−8 或绝对 1e−9。ILU 检查结果有限且线性迭代数为正。单线程 Jacobi 的 Nsight Systems 记录中，SpMV、Jacobi 应用和批量点积内核各执行了 32 次。
3. 保留 QuickStart 的 `MGLEVEL=3`、W 循环、`CFL_NUMBER=1000` 和 ILU，关闭体网格输出，使用 4 个线程。两端均达到 `rms[Rho] < -8`。下表为各一次运行，单步均值取自求解迭代日志。

| NACA0012，5233 点 | 收敛步数 | 最终 CL | 最终 CD | 平均每步 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 175 | 0.3284862139 | 0.02148054582 | 9.30 ms |
| CPU + GPU | 171 | 0.3284862156 | 0.02148054597 | 38.11 ms |

4. CUDA 构建在隐藏 GPU 时通过 48 个常规测试和 NEMO 收敛字段迁移检查。未启用可选 MLPCpp，默认测试中的 `Test case for data-driven fluid model` 因此不能运行，已在这 48 项中排除。

#### 三维平板的计时方法

基于 [lam_flatplate.cfg](../TestCases/user_defined_functions/lam_flatplate.cfg)，使用内置 BOX 网格。将以下设置替换或加到原文件，关闭结果文件输出，保留 CSV。设置 `OMP_PROC_BIND=close`、`OMP_PLACES=cores`，以 `-t 8` 运行。切换 CUDA 时保持线程数不变。

```ini
MESH_BOX_SIZE= (17, 65, 257)
CFL_NUMBER= 1
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= JACOBI
LINEAR_SOLVER_ERROR= 1e-5
LINEAR_SOLVER_ITER= 10
INNER_ITER= 100
HISTORY_OUTPUT= (ITER, ITER_TIME, RMS_RES, LINSOL, AERO_COEFF)
OUTPUT_FILES= NONE
```

| 三维平板，283,985 点 | CPU | CPU + GPU |
| --- | ---: | ---: |
| 12 步，单步中位数 | 133.09 ms | 108.57 ms |
| 12 步，进程总耗时中位数 | 8.91 s | 9.14 s |
| 100 步，迭代耗时之和 | 12.75 s | 10.73 s |
| 100 步，进程总耗时 | 19.85 s | 18.24 s |

12 步测试将 `INNER_ITER` 改为 12，做三轮配对。单步数据先丢弃每轮前两步，取余下十步的中位数，再对三轮取中位数。进程总耗时用 `/usr/bin/time -f '%e'` 测量，包含网格生成、预处理、初始化和退出。100 步只做了一轮配对，两个后端均执行 710 次线性迭代，所有非计时列在 CSV 精度下逐步一致。该固定步数测试不代表收敛。

**性能判断**　短算例的初始化成本会抵消单步收益。三维平板跑到 100 步时总耗时缩短约 8.1%，小网格多重网格算例仍建议优先使用 CPU。数据反映这台共享主机的具体工况，其他网格、线程数和预条件组合要重新测量。
