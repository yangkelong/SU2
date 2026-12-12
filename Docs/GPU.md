# SU2 单卡 GPU 技术方案

本分支基于 SU2 8.6.0（`6c0e5c5c72`），目标是用一张 NVIDIA GPU 加速隐式有限体积求解中的稀疏线性系统。优先使用双精度、单进程和 OpenMP。建议先用 `FGMRES + JACOBI` 做 CPU/GPU 数值对照，再根据实际网格比较 ILU 的收敛时间。

## 使用方法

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

运行已有可压缩流算例时，在配置文件中设置以下选项。已有同名键应直接修改。进入算例目录后运行 `SU2_CFD -t 4 case.cfg`，保留网格和重启文件的相对路径。

```ini
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= JACOBI
ENABLE_CUDA= YES
```

首次成功执行 GPU 稀疏矩阵向量乘法（SpMV）后，日志出现 `CUDA linear solver on device ...`，其中编号是进程可见的逻辑设备号。用 `CUDA_VISIBLE_DEVICES` 选择物理卡。如果开启 CUDA 后没有可见设备，程序会在配置阶段报错。切回 CPU 只需设 `ENABLE_CUDA= NO`，默认关闭。纯 CPU 构建可省略两个 CUDA 构建选项。

## 计算分工与代码位置

基线已具备 CUDA 内核。本分支保留已有的数值离散和 CPU 路径。以隐式 Euler 为例，执行过程如下。

| 阶段 | 计算与数据位置 | 代码入口 |
| --- | --- | --- |
| 网格、梯度、通量、边界条件和隐式组装 | CPU 和 OpenMP 形成残差与分块 Jacobian | `SU2_CFD/include/solvers/CFVMFlowSolverBase.inl` 的 `ImplicitEuler_Iteration` |
| 进入求解 | 网格拓扑不变时复用设备稀疏索引。每次求解传入矩阵数值、右端项、解的初值 | `Common/include/linear_algebra/CSysSolve.hpp` 和 `CMatrixVectorProduct.hpp` |
| Krylov 迭代 | GPU 处理分块 LDU 矩阵乘法、Jacobi 或 ILU、向量表达式和归约。基向量保留在显存，CPU 处理小型稠密问题和停止判据 | `Common/src/linear_algebra/CSysMatrixGPU.cu`、`CSysVectorGPU.cu`、`CSysSolve.cpp` |
| 返回求解器 | 拷回解增量，在 CPU 上更新流场、通信和输出 | `DownloadSolution` 和 `CompleteImplicitIteration` |

### 本分支的改动

- Meson 从 CUDA Toolkit 同时获取头文件和运行库。修正不启用 MPI 时暴露的接口与测试头文件路径。
- `CSysVector` 在首次上传或作为内核输出时分配显存。同尺寸复用，尺寸改变或析构时释放。只有发起设备操作的主线程能分配，其他线程构造只读表达式时不触发分配。
- 将 `multiDot` 的输出矩阵分块，单次最多处理 64 个点积，直接写入完整矩阵，再一次性拷回。移除原先 256/64 个输入向量及 1024 个输出的单次求解限制。保留上层求解器的子空间限制。按现有 256 线程块计算，双精度动态共享内存最多为 4 KiB。
- 新增设备可用性检查、首次成功执行 SpMV 的日志、[单元测试](../UnitTests/Common/linear_algebra/cuda_vector_tests.cpp) 和 [CPU/GPU 对照脚本](../TestCases/cuda_regression.py)。

### 使用边界

- 当前只支持单个 MPI 进程使用 GPU。多进程的 halo 交换仍操作主机副本，已有保护会拒绝多进程 CUDA 运行。多卡不能通过增加 `mpirun -np` 直接启用。
- GPU 矩阵乘法要求方形块，设备预条件要求 `nVar² ≤ 1024`。不求解隐式线性系统的显式流动算例不会从这条路径获益。
- 基线还实现了 LU-SGS 和部分量化路径。此次验收范围是双精度 FGMRES、Jacobi 和 ILU。前向自动微分不支持，反向自动微分、混合精度、直接解法、其他物理模型和多区耦合未验收。
- GPU ILU 使用多色迭代分解和分层三角求解，`LINEAR_SOLVER_ILU_GPU_SWEEPS` 默认 2。CPU 与 GPU 的 ILU 中间残差可不同，应按相同收敛阈值判断最终物理量与总耗时。

## 验证和性能

本次使用 Linux、Xeon Gold 6530、单张 RTX 6000D、CUDA 13.4、GCC 11.4、Meson 1.8.2。使用 Release 构建和双精度。两个后端使用同一个 CUDA 版 `SU2_CFD`，只切换 `ENABLE_CUDA`。本次构建复用了本地的 Eigen 3.4 和 MEL。另编译了关闭 CUDA 的版本，核对了短算例的 CPU 结果和误开 CUDA 的报错。

### 正确性

1. `[CUDA]` 的 3 项测试共 1710 个断言通过。覆盖无卡 CPU、显存复用、变长重新分配、带偏移及 ghost 点的点积，矩阵大小为 1×257、257×1、35×33 和 5×7。
2. 回归脚本基于 [NACA0012](../QuickStart/inv_NACA0012.cfg)，设 `MGLEVEL=0`、`CFL_NUMBER=1`，执行 8 步。1 和 4 个 OpenMP 线程均通过。Jacobi 逐步比较残差、升阻系数和线性迭代，容差为相对 1e−8 或绝对 1e−9。ILU 检查结果有限且线性迭代数为正。单线程 Jacobi 的 Nsight Systems 记录中，SpMV、Jacobi 应用和批量点积内核各执行了 32 次。
3. 保留 QuickStart 的 `MGLEVEL=3`、W 循环、`CFL_NUMBER=1000` 和 ILU，关闭体网格输出，使用 4 个线程。两端均达到 `rms[Rho] < -8`。下表为各一次运行，单步均值取自求解迭代日志。

| NACA0012，5233 点 | 收敛步数 | 最终 CL | 最终 CD | 平均每步 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 175 | 0.3284862139 | 0.02148054582 | 9.30 ms |
| CPU + GPU | 171 | 0.3284862156 | 0.02148054597 | 38.11 ms |

4. CUDA 构建在隐藏 GPU 时通过 48 个常规测试和 NEMO 收敛字段迁移检查。未启用可选 MLPCpp，默认测试中的 `Test case for data-driven fluid model` 因此不能运行，已在这 48 项中排除。

### 三维平板的计时方法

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

## 后续开发顺序

| 优先级 | 工程任务 | 验收方法 |
| --- | --- | --- |
| 1 | 在目标生产网格上分开记录 Jacobian 组装、传输、预条件构建、SpMV、点积同步和场更新。用 Nsight Systems 检查时间线，优先消除重复传输和仅为计时设置的同步。 | 固定线程、精度、收敛阈值和输出频率。至少三轮配对，报告总耗时中位数、达到阈值的步数、显存峰值及 CL、CD 偏差。 |
| 2 | 若 CPU 组装或矩阵上传占主导，先做静态网格的一阶 Euler。将边端点、法向量、控制体积和流场常驻设备，按边计算通量及 Jacobian，按节点归并残差。随后加入重构、黏性项及 SA/SST。 | 按单边通量、整场残差、Jacobian 乘向量、单步更新和收敛解逐层对照。先通过二维翼型和三维平板，再验收生产网格。 |
| 3 | 单卡显存或吞吐成为瓶颈后，按每个本地 MPI 进程绑定一张卡。设备上打包和解包 halo，优先使用 CUDA-aware MPI，同时保留锁页主机中转。内部行与通信重叠，边界行等待接收完成。 | 先完成双卡分区与单卡的残差、守恒量和最终载荷对照，再解除当前多进程保护。对 1、2、4 卡分别报告端到端强扩展效率。 |

保留 `ENABLE_CUDA= NO` 作为回退和数值基准。新的 GPU 路径在通过精度与端到端计时验收前保持可选。
