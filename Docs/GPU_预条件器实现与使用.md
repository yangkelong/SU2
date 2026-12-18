# SU2 全流程 GPU 隐式求解的预条件器实现与使用

核对日期为 2026-12-18。源码基线为 `feature/gpu` 的 `383967649d`。第 4.3 节记录工作树中三维流动 SpMV 与分层 LU-SGS 的两轮优化。第 8 节的 CRM 计时取自 12 月 17 日，两轮优化均未启用。

**选型速览**　需要低成本基准时用 Block Jacobi。对现有 CRM 粗网格优先比较多色和分层 LU-SGS，中、大网格先看分层。近壁强各向异性网格可再评估 Line。最终看达到相同外残差和气动力稳定条件的累计迭代时间。线性迭代次数少、单个外步快、全程先收敛是三个不同指标。

配置与功能范围见 [GPU 使用说明](GPU.md) 和 [功能覆盖表第 8 节](GPU_Coverage.md)。本地实测资料以 `SU2-gpu/` 为根目录，早期对照见 `LU-SGS_五种预条件器实测.md`，CRM 八组配置见第 8 节。

## 1. 支持范围与选择入口

本文讨论 `ENABLE_CUDA=YES`、`CUDA_FLOW=YES` 的双精度、单区、固定网格、直接问题，要求 `MGLEVEL=0`。隐式流动支持二维和三维可压缩 Euler、Navier–Stokes、RANS-SA、RANS-SST。当前不可压 Euler 和被动组分的显式路径不使用下表预条件器。`CUDA_FLOW=NO` 的 CPU 组装兼容路径另见 [GPU 使用说明](GPU.md)，其 ILU 参数和实现不能套用到本文。

实际有 **7 种原生组合和 2 种 AmgX 组合**。其中五种 LU-SGS 共用一个配置入口。AmgX 接管线性求解器及其预条件器。下面的“已验”表示有相应路径的既有验证记录，不能外推到所有网格、边界和通信组合。

| 方法 | cfg 中的 `LINEAR_SOLVER_PREC` | 环境变量 | 单卡 | 单进程多卡 | MPI 一进程一卡 |
|---|---|---|:---:|:---:|:---:|
| 原生 Block Jacobi | `JACOBI` | 不设后端变量 | ✅ | ✅ | ✅ |
| 原生 Block ILU(0) | `ILU` | cfg 另设 `LINEAR_SOLVER_ILU_FILL_IN=0` | ✅ | ✅ | ✅ |
| 多色 Block LU-SGS | `LU_SGS` | `SU2_CUDA_LU_SGS=MULTICOLOR`，默认 | ✅ | ✅ | ✅ |
| 分层 Block LU-SGS | `LU_SGS` | `SU2_CUDA_LU_SGS=LEVEL` | ✅ | ✅ | ✅ |
| Line LU-SGS | `LU_SGS` | `SU2_CUDA_LU_SGS=LINE` | ✅ | ⚠️ | ⚠️ |
| 三角 Jacobi | `LU_SGS` | `SU2_CUDA_LU_SGS=JACOBI` | ✅ | ⚠️ | ⚠️ |
| RAS + 多色 LU-SGS | `LU_SGS` | `SU2_CUDA_LU_SGS=RAS` | ✅ | ⚠️ | ⚠️ |
| AmgX Block Jacobi | `JACOBI` | `SU2_CUDA_AMGX=JACOBI` | ✅ | ❌ | ✅ |
| AmgX AMG | `JACOBI` | `SU2_CUDA_AMGX=AMG` | ✅ | ❌ | ✅ |

✅ 已有验证记录。⚠️ 已有分区内执行路径，现有文档将多卡实机验证列为待办。❌ 当前接口不支持。AmgX 单卡也需要编入 AmgX 的 MPI CUDA 版本。多卡上的原生方案均为局部预条件。

容易混淆的三个 Jacobi 入口分别作用于节点对角块、LU-SGS 的两个三角系统和 AmgX 库内的块对角预条件。另一个常见名字 `LOW_MACH_PREC` 属于低马赫数处理，与本表作用在线性系统上的预条件器可分开理解。

## 2. 一次隐式迭代中预条件器在哪里工作

### 2.1 方程、块大小和存储

把当前隐式离散写成 $A\Delta q=b$。右端 $b$ 已包含组装时采用的残差符号。$A$ 包括局部时间项、线性化通量、源项和边界行处理。对某个节点 $i$，矩阵向量积为

$$
(Ax)_i = D_i x_i + \sum_{j\in\mathcal{N}(i)} A_{ij}x_j .
$$

| 线性系统 | 每节点未知量 | 对角块 | 处理次序 |
|---|---|---|---|
| 二维流动 | 密度、两个动量、总能量 | 4×4 | 先解流动 |
| 三维流动 | 密度、三个动量、总能量 | 5×5 | 先解流动 |
| SA 输运 | 一个工作变量 | 1×1 | 再解输运 |
| SST 输运 | k、ω | 2×2 | 再解输运 |

三维 SST 在一个外迭代内分别求解 5×5 和 2×2 的块系统。两者共用网格拓扑、调度和可复用的线性工作区，各自组装数值系数、计算内迭代数和残差。不能按整体 7×7 分解估计显存或解释迭代数。

流动部分沿网格边保留左右 Jacobian，按节点保存对角块和逆块。行指针与带方向的邻边索引确定邻点、系数来源和符号。输运部分使用对应行的输运系数。原生方法通过 [`iluBlock`](../SU2_CFD/src/solvers/su2_ilu.cuh) 等函数获取约束后的非对角块。例如无滑移壁约束动量行，对称面或滑移壁去掉法向动量贡献，非活动行跳过相应耦合。做 CPU 参考时必须复现相同的行约束。

### 2.2 哪些工作做一次，哪些工作每步做

| 时机 | 主要工作 | 是否计入历史 `FlowIterTime(s)` |
|---|---|---|
| 求解器初始化 | 主机建立分区、邻接、着色、依赖层、线或子域，将固定索引传到 GPU，分配工作区 | 否 |
| 每个外迭代 | 更新流场、梯度、通量、残差、隐式 Jacobian 及对角块 | 是 |
| 每个新线性系统 | 更新 ILU 数值因子、Line 的沿线消元结果，或更新 AmgX 矩阵并执行 setup | 是 |
| 每个有效 Krylov 方向 | 应用预条件、矩阵向量乘、正交化、归约和收敛判断 | 是 |
| 重启或求解结束 | 组合解增量，按需重算残差、同步和传回步内统计 | 是 |
| 步外处理 | 外层监控、整场下载与写文件 | 否 |

原生路径在 [CEulerGPU.cu](../SU2_CFD/src/solvers/CEulerGPU.cu) 中由 `setupLUSGS` 建立调度，`prepareLinear<K>` 做数值准备，`direction<K>` 选择预条件器，`solveLocal<K>` 连接到 FGMRES。单卡的 CUDA Graph 可预先记录执行序列，达到容差后设备标志让后续节点跳过有效计算。不能用图中节点总数反推实际内迭代数。

### 2.3 原生 FGMRES 如何调用预条件器

采用右预条件。第 $j$ 个 Arnoldi 基向量为 $v_j$，预条件器返回 $z_j=M_j^{-1}v_j$，随后计算 $w=Az_j$。正交化、Givens 旋转和小型上三角求解得到系数 $c_j$，增量用保存的 $z_j$ 组合。故需要同时保留基向量 $V$ 和预条件方向 $Z$。

```text
每个新线性系统
    准备数值因子，初始增量置零
    每个重启窗口
        从当前残差生成第一个基向量
        对每个有效内迭代 j
            z[j] = apply_preconditioner(v[j])
            w    = A * z[j]                   含跨区耦合
            正交化，更新 Hessenberg 矩阵和残差估算
            达到线性容差或耗尽预算时退出本窗口
        用 Z 和小系统解更新增量
        如需重启，以 b − A * 增量重新生成残差
    如开启真残差检查，使用原矩阵复算并记录
```

每个周期从第 6 列起追加一次再正交化。普通 `FGMRES` 的窗口等于 `LINEAR_SOLVER_ITER`，单独修改重启频率无效。`RESTARTED_FGMRES` 的窗口是总上限和 `LINEAR_SOLVER_RESTART_FREQUENCY` 中较小者。有效窗口范围 1–1000，总预算最多 65535 次。实现见 [su2_krylov.cuh](../SU2_CFD/src/solvers/su2_krylov.cuh)。

## 3. 两种原生基准方法

### 3.1 Block Jacobi

按点计算 $z_i=D_i^{-1}r_i$。三维流动中每个点保留密度、动量与能量之间的块内耦合。不同点可同时计算，原生 `precondition<K>` 直接读取对角逆。点与点之间的影响由外层 $Az$ 传递。

优点是无行依赖、无单独的非对角因子副本、额外存储少。代价是强邻接耦合可能需要较多 Krylov 方向。碰到线性上限时要查真残差，尤其不能把每次都运行满 8 次解释为每次都达到容差。

### 3.2 多色 Block ILU(0)

[su2_ilu.cuh](../SU2_CFD/src/solvers/su2_ilu.cuh) 用 `IluPattern` 对分区自有行贪心着色，按邻点颜色和列号排列条目。每行记录上下三角分界，条目保存列号和原邻边位置。

1. 用当前矩阵的受约束块初始化局部系数，按颜色顺序消元，同色独立行并行。
2. 对较早的行 $j$，计算 $L_{ij}=\widetilde A_{ij}U_{jj}^{-1}$。对已有非零位置更新 $\widetilde A_{ik}\leftarrow\widetilde A_{ik}-L_{ij}U_{jk}$，包括对角块。图中不存在的位置直接舍弃，因此填充级别为 0。
3. 保存非对角因子与更新后的对角逆。每次应用时按颜色做单位下三角前代，再逆序解上三角。

ILU(0) 的因子随矩阵变化，固定图只能复用符号结构。其分解工作和非对角因子副本是相对 LU-SGS 的主要额外成本。当前常驻路径不支持正填充级别。

## 4. 五种 LU-SGS 的实施方法

### 4.1 共同的块三角求解

对给定局部顺序，拆分 $A=D+L+U$，其中 $L$、$U$ 为严格下、上三角块。基本 LU-SGS 取

$$
M=(D+L)D^{-1}(D+U)=A+LD^{-1}U .
$$

一次应用先解 $(D+L)y=r$，再解 $(D+U)z=Dy$。逐行公式为

$$
y_i=D_i^{-1}\left(r_i-\sum_{j<i}A_{ij}y_j\right),\qquad
z_i=y_i-D_i^{-1}\sum_{j>i}A_{ij}z_j .
$$

第二式直接使用前代结果，省去显式生成 $Dy$。基本方法复用原矩阵和对角逆，无需形成乘积 $LD^{-1}U$。下标的先后取决于排序。多色改变顺序，分层保留局部编号，Line 改变块的定义，三角 Jacobi 近似求两个三角解，RAS 把局部解限制到多个核心区。

### 4.2 多色 Block LU-SGS · `MULTICOLOR`

**构建**　复用 ILU 的局部图着色和邻接表。任意两个直接相连的自有点不能同色。将各行按颜色归组，并记录每行较早颜色与较晚颜色邻点的分界。

**应用**　按颜色递增前代，递减回代。每种颜色在同一 CUDA 流上启动一个内核，同色行可并行。若有 $C$ 种颜色，一次调用包括 $2C$ 批三角计算。无需保存 ILU 数值因子。

**影响**　例如链状网格 `1—2—3—4`，着色后可先算 `{1,3}`、再算 `{2,4}`。点 3 对点 2 的依赖移至另一方向，预条件矩阵随之变化。验证应使用相同颜色顺序。实现见 [su2_lusgs.cuh](../SU2_CFD/src/solvers/su2_lusgs.cuh)。

### 4.3 依赖分层 Block LU-SGS · `LEVEL`

**构建**　保留分区内行号。对前代，从小到大遍历，取所有较小编号邻点中最大的层号加一，无依赖时置零。回代从大到小独立构建，仅看较大编号邻点。按层保存两个行号数组与各层偏移。

**应用**　同一层中的行互不依赖，可并行。不同层依次执行。前后层数为 $F_l$、$B_l$ 时，每次应用调度 $F_l+B_l$ 批。上例按自然编号前代需要 4 层。算法保持给定局部编号的三角关系，换分区或重编号仍会改变该关系。

**第一轮，块行协作。** 三维流动的稀疏矩阵向量乘法（SpMV）和分层 LU-SGS 前后代从每线程处理一整行改为每行 5 个线程，各算一个守恒量。一个 warp 并行处理 6 个块行，组内用 shuffle 交换分量。沿用边 Jacobian，保留邻边遍历和点积累加顺序。二维和 SA、SST 输运仍使用原内核。

**第二轮，共享预构建索引。** 三维原生 `LEVEL` 在首次迭代前由 GPU 一次性构建[邻点编号和每行分界](../SU2_CFD/src/solvers/su2_flow_rows.cuh)，复用已有行偏移和有符号边号。SpMV 按原序读整行，含跨区邻点。LU-SGS 只读本地依赖，前后代按分界缩短扫描范围。上下三角项交错时逐项筛选，避免重排。默认开启，设置 `SU2_CUDA_FLOW_INDEX=0` 可单独关闭第二轮优化。

**CRM-HL3 粗网格实测。** 物理 GPU 5（RTX 6000D），7,795,323 个节点，RANS-SST、Roe、MUSCL、固定 CFL 10，FGMRES + `LEVEL`，线性上限 10。每轮仅在相同 CPU 线程数下比较前后版本，第二轮以第一轮优化版为基线。两轮降幅不可直接相加。

| 优化轮次 | CPU 线程 | SpMV（ms/次） | LU-SGS 前后代（ms/次） | 696 步累计（s） | 整步耗时降幅 |
|---|---:|---:|---:|---:|---:|
| 块行协作 | 1 | 17.82 → 10.40 | 23.22 → 18.28 | 304.33 → 263.46 | **13.43%** |
| 共享索引 | 32 | 10.23 → 9.69 | 18.36 → 16.56 | 261.86 → 252.53 | **3.56%** |

算子列为真实网格邻接表上的独立测试。整步只累计 `FlowIterTime(s)`，排除初始化、索引构建和输出。第二轮进程显存采样峰值从 24,844 增至 25,052 MiB（+208 MiB），每步从 376.23 降至 362.83 ms。

**一致性。** 两轮各自的 696 步对照中，流动和 SST 线性迭代次数逐步一致。另用相同输入逐位核对两个算子，第一轮各检查 3,477 次（696 步），第二轮各 247 次（50 步），均无差异。第二轮独立求解的 CL、CD 全程最大绝对差分别为 1.95×10⁻⁷、3.00×10⁻⁷。未验证全流场逐位一致或多卡性能。两轮报告分别见 `runs/hl3-linear-opt/README.md` 和 `runs/hl3-linear-opt/shared/README.md`。

**层数与 CFL**　这里的层数是图依赖深度，与几何多重网格 `MGLEVEL`、AMG 的粗化层数、CPU OpenMP 线程数都独立。层数少可减少调度批次，但不能据此设定 CFL。`-t 8` 控制主机线程数，GPU 上每层可并行的行数取决于网格图。主机调度、通信或初始化仍可能随线程数改变。

### 4.4 线隐式 Line LU-SGS · `LINE`

[su2_lusgs_line.cuh](../SU2_CFD/src/solvers/su2_lusgs_line.cuh) 把强耦合点组成线，将一条线视为一个较大的块。构线使用固定几何，避免每个外步重新搜索。

1. 对分区内边计算 $s_{ij}=\lVert n_{ij}\rVert^2 / \max(\lVert x_i-x_j\rVert^2,10^{-30})$。$n_{ij}$ 为带面积的对偶面法向量。
2. 记各端点的最大强度为 $s_i^{\max}$ 和 $s_j^{\max}$。只接受 $4s_{ij}\ge\max(s_i^{\max},s_j^{\max})$ 的候选边。按强度降序选择，同强度按边号排序。
3. 用并查集防止闭环，每点度数不超过 2，每条线最多 32 点。未连接的点独立成线。在线间邻接图上着色。
4. 线内只取沿线相邻的块及对角块，组成块三对角矩阵 $B$。对于线内下块 $C_i$、上块 $E_i$，依次更新 $\widehat D_i=D_i-C_i\widehat D_{i-1}^{-1}E_{i-1}$。每次新线性系统重新计算并复用逆块空间。
5. 前后扫掠分别求解 $(B+L_{\rm line})y=r$ 和 $(B+U_{\rm line})z=By$。同色线并行，单个线程沿一条线执行块三对角消元与回代。没有收入三对角结构的同线边仍保留在外层 $A$ 中。

强法向拉伸的边界层可能从线内耦合获益。评估时查看线数、单点线占比、平均长度和颜色数。线内串行工作以及线间负载差异可能抵消内迭代次数下降的收益。

### 4.5 三角 Jacobi · `JACOBI`

[su2_lusgs_jacobi.cuh](../SU2_CFD/src/solvers/su2_lusgs_jacobi.cuh) 保留本地编号定义的 $L,U$，用固定次数的全行并行更新近似三角求解。设每个方向扫 $s$ 次。

$$
y^{(0)}=0,\quad y^{(k+1)}=D^{-1}(r-Ly^{(k)}),\quad y=y^{(s)} .
$$
$$
z^{(0)}=y,\quad z^{(k+1)}=y-D^{-1}Uz^{(k)},\quad z=z^{(s)} .
$$

每轮只读取上一轮结果，双缓冲交换指针，内核边界保证同步。首轮前代直接计算 $D^{-1}r$。`SU2_CUDA_LU_SGS_SWEEPS` 默认 3，可取 1–64。×3 表示每次预条件调用做 3 次前向和 3 次后向更新，共 6 次全行内核。FGMRES 的内迭代预算依然独立。一轮传播的邻接信息有限，增加次数会提高内存访问量，宜同时观察真残差和时间。

### 4.6 限制型加性 Schwarz · `RAS`

[su2_lusgs_ras.cuh](../SU2_CFD/src/solvers/su2_lusgs_ras.cuh) 在一张卡的自有行内进一步分域。`SU2_CUDA_RAS_DOMAINS` 默认 4，可取 2–64，实际子域数不超过自有点数。

1. 按连续局部编号近似等分核心区，每个自有点属于唯一核心区。
2. 向外扩展一环本卡自有邻点。核心点在前，重叠点在后。为每个诱导子图重新着色。
3. 在扩展域内用多色 LU-SGS 前后扫掠，重叠点参与计算。只将该域核心区结果写回全局方向，避免重复累加或平均。
4. 各逻辑子域在同一流内依次处理，复用按最大扩展域分配的临时向量。通过日志的 `repeated points` 判断重叠代价。

该实现的重叠止于本 GPU 分区边界。增加逻辑子域数不会增加 GPU 数量，也不会引入跨 GPU 的 Schwarz 重叠。

## 5. AmgX 的两种后端

[su2_amgx.cuh](../SU2_CFD/src/solvers/su2_amgx.cuh) 使用 AmgX 的 FGMRES。构建时在 MPI CUDA 选项上增加 `-Dcuda-amgx-root=/opt/amgx`，按实际安装路径替换。SU2 与 AmgX 应使用相同 MPI 实现，并能加载 `libamgxsh.so`。完整构建参数见 [GPU.md](GPU.md)。

**矩阵转换**　将本地自有行的对角与邻接块打包为块 CSR。分布式列号包含远端点的全局编号。采用双精度矩阵及向量和 32 位局部索引。流动与输运复用稀疏拓扑、分区信息和资源，各用独立尺寸的矩阵、向量和求解器。初次上传结构及数值，后续替换系数，并对更新后的矩阵调用 `AMGX_solver_setup`。

| 选项 | 实际作用 |
|---|---|
| `SU2_CUDA_AMGX=JACOBI` | 库内 FGMRES 加一次块 Jacobi，松弛因子 1 |
| `SU2_CUDA_AMGX=AMG` | 库内 FGMRES 加聚合式 AMG，每次预条件应用执行一次 V 循环，前后各一次块 Jacobi 平滑 |
| AMG 层次参数 | `max_levels=10`、`min_coarse_rows=32`、`coarse_solver=NOSOLVER`，未配置独立的粗层直接解算器 |
| `SU2_CUDA_AMGX_PROFILE=DEFAULT` | 默认分配策略，聚合默认 `SIZE_2` |
| `SU2_CUDA_AMGX_PROFILE=COMPACT` | `device_alloc_scaling_factor=0`，聚合默认 `SIZE_8` |
| `SU2_CUDA_AMGX_SELECTOR` | 可显式指定 `SIZE_2`、`SIZE_4`、`SIZE_8` 覆盖聚合选择，仅限 AMG |
| `SU2_CUDA_AMGX_TURB=NATIVE` | 流动仍用 AmgX，输运改用原生 FGMRES + Block Jacobi。省略时 SA、SST 默认也交给 AmgX |

AMG 内部粗化与 SU2 的 `MGLEVEL=0` 可以共存。更改聚合会同时改变算子层次、迭代数和内存需求。`COMPACT` 不能保证消除显存不足，也不会自动切换 AmgX 的编译分配器。

**停止与复核**　AmgX 使用相对初始残差的二范数判据。耗尽预算且状态为 `AMGX_SOLVE_NOT_CONVERGED` 时保留近似解，仍须查看真残差。库错误或发散会中止。SU2 对 AmgX 求解结果复算真残差。当容差小于 $10^{-12}$ 且上限至少为 2 时，适配层对右端做二次幂缩放并分两轮求解，每轮最多取总预算一半向下取整，记录两轮总次数和最终真残差。

## 6. 多卡如何分工

原生多卡采用分区块 Jacobi 组合。对分区 $p$，只在本地自有行子矩阵 $A_{pp}$ 上构造 $M_p$。全局预条件近似为 $\operatorname{diag}(M_1,\ldots,M_g)$。外层矩阵向量乘仍计算

$$
w_p=A_{pp}z_p+\sum_{q\ne p}A_{pq}z_q .
$$

[su2_partition.cuh](../SU2_CFD/src/solvers/su2_partition.cuh) 交换预条件方向的 halo，在通信期间处理可独立的内部行，收到邻区数据后完成边界行。点积、范数和停止判定采用全局归约。即使启用 `LEVEL`，多分区前后代也只保留各分区自己的顺序。跨区全局自然序三角求解、全局 ILU 分解和跨 GPU RAS 重叠尚未实现。

| 模式 | 设置 | 说明 |
|---|---|---|
| 单卡 | 一个进程，`SU2_CUDA_GPUS=1` | 适合作为算法对照基线 |
| 单进程多卡 | 一个进程，`SU2_CUDA_GPUS=2` 等 | 进程内分区与设备间传输，可用 P2P。仅原生路径 |
| MPI 多卡 | 每进程 `SU2_CUDA_GPUS=1` | 检查每个本地 rank 映射到不同设备。原生及 AmgX 均可采用 |
| SU2 通信 | `SU2_CUDA_COMM=HOST`、`NCCL` 或 `MPI_DIRECT` | 分别对应主机中转、编入 NCCL、CUDA-aware MPI |
| AmgX 库内通信 | `SU2_CUDA_AMGX_COMM=MPI` 或 `MPI_DIRECT` | 与 SU2 通信独立配置。库内分布式 AMG 自行处理跨区层次 |

各 rank 的后端、算法、参数和检查开关应一致。MPI 启动日志中的层数可能只来自 rank 0。现有文档记录异步分配版 AmgX 配合库内 `MPI_DIRECT` 在双卡小网格发生过段错误，该组合宜先采用库内 `MPI`。通信方式改变后需重新核对结果。

## 7. 配置与运行核对

### 7.1 从已有算例切换

以完整的 [SST 箱体 cfg](../QuickStart/rans_sst_box_cuda.cfg) 或已有隐式 RANS 算例为起点，在独立目录的 `run.cfg` 中替换同名键，缺少的键再补入。下面是原生 LU-SGS 的**配置片段**，网格、物理、边界和输出文件等设置仍沿用算例。示例的 8 次和 $10^{-3}$ 来自 CRM 短程对照，实际精度要求需单独验证。

```ini
ENABLE_CUDA= YES
CUDA_FLOW= YES
MGLEVEL= 0
TIME_DISCRE_FLOW= EULER_IMPLICIT
TIME_DISCRE_TURB= EULER_IMPLICIT
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
CFL_ADAPT= NO
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_INNER= NONE
LINEAR_SOLVER_PREC= LU_SGS
LINEAR_SOLVER_ITER= 8
LINEAR_SOLVER_ERROR= 1E-3
HISTORY_OUTPUT= (ITER, FLOW_ITER_TIME, RMS_RES, LINSOL, AERO_COEFF)
```

Euler 或层流去掉两项湍流专用设置。需允许更多内迭代且限制基向量显存时，可将求解器改成 `RESTARTED_FGMRES`，同时指定总预算如 32、`LINEAR_SOLVER_RESTART_FREQUENCY=8`。重启会丢弃上一窗口的子空间，需重新评估收敛。

以下为命令模板，假定已选择目标设备、正确构建的 `SU2_CFD` 在 PATH 中。每次仅选一种方法并使用独立输出目录。本文未执行这些命令。

```bash
# 先清除其他算例残留的后端和专用参数
unset SU2_CUDA_AMGX SU2_CUDA_AMGX_PROFILE SU2_CUDA_AMGX_SELECTOR
unset SU2_CUDA_AMGX_TURB SU2_CUDA_AMGX_COMM
unset SU2_CUDA_LU_SGS SU2_CUDA_LU_SGS_SWEEPS SU2_CUDA_RAS_DOMAINS SU2_CUDA_FLOW_INDEX
export SU2_CUDA_GPUS=1 SU2_CUDA_TRUE_RESIDUAL=1

# run.cfg 中 LINEAR_SOLVER_PREC=LU_SGS，单卡分层示例
SU2_CUDA_LU_SGS=LEVEL SU2_CFD -t 1 run.cfg
```

| 要切换到 | 替换上面最后一行，先按第 1 节改 cfg |
|---|---|
| 原生 Jacobi 或 ILU(0) | `SU2_CFD -t 1 run.cfg` |
| 多色 | `SU2_CUDA_LU_SGS=MULTICOLOR SU2_CFD -t 1 run.cfg` |
| Line | `SU2_CUDA_LU_SGS=LINE SU2_CFD -t 1 run.cfg` |
| 三角 Jacobi ×3 | `SU2_CUDA_LU_SGS=JACOBI SU2_CUDA_LU_SGS_SWEEPS=3 SU2_CFD -t 1 run.cfg` |
| RAS 四个子域 | `SU2_CUDA_LU_SGS=RAS SU2_CUDA_RAS_DOMAINS=4 SU2_CFD -t 1 run.cfg` |
| AmgX Block Jacobi | `SU2_CUDA_AMGX=JACOBI SU2_CFD -t 1 run.cfg` |
| AmgX AMG | `SU2_CUDA_AMGX=AMG SU2_CFD -t 1 run.cfg` |
| MPI 双卡分层 | `SU2_CUDA_COMM=HOST SU2_CUDA_LU_SGS=LEVEL mpiexec -n 2 SU2_CFD -t 1 run.cfg` |

`SU2_CUDA_LU_SGS` 只在选择 `LU_SGS` 后生效。`SWEEPS` 和 `RAS_DOMAINS` 的完整变量名见表，只能用于对应的模式。AmgX 需要 cfg 选择 `JACOBI`。具体限制见 [CEulerGPU.cpp](../SU2_CFD/src/solvers/CEulerGPU.cpp)。

### 7.2 识别实际后端

查启动日志中 `CUDA resident`、`CUDA LU-SGS`、`CUDA AmgX` 和真残差开关。例如 WBT 分层日志 `runs/review-fix-cjBXWU83/crm/main/wbt/level/log` 记录了

```text
CUDA LU-SGS LEVEL scheduling, device 0, 622 forward levels, 622 backward levels
CUDA resident RANS-SST (3D, 10951602 points, 32696300 edges, ROE, implicit FGMRES/LU-SGS(LEVEL), window 8, max 8, MUSCL, MUSCL_TURB)
```

启用第 4.3 节的共享索引时，另查 `CUDA shared flow index for SpMV and LEVEL LU-SGS`，该行给出条目数和分配字节数。

622 是每方向的依赖层数，8 是线性迭代上限。`device 0` 是进程内可见编号，物理卡由设备映射确定。AmgX 应另查流动和输运各自的库后端日志，单看 cfg 的 `JACOBI` 容易误判。

### 7.3 读历史记录

| 字段 | 含义 |
|---|---|
| `Inner_Iter` | 本文定常存档的外迭代编号，从 0 开始 |
| `Linear_Solver_Iterations` / `LinSolIterTurb` | 此外步实际使用的流动 / 输运 Krylov 内迭代次数 |
| `LinSolRes` / `LinSolResTurb` | 两个线性系统各自残差的 $\log_{10}$，比较前确认是否复算真残差 |
| `rms[Rho]`、`rms[k]`、`rms[w]` | 外层密度、湍动能和比耗散率方程的对数 RMS 残差 |
| `CL`、`CD` | 当前步升阻系数，用于判断气动力是否稳定 |
| `FlowIterTime(s)` | 本次外迭代的经过时间，包含当步流动及输运求解。累计值采用逐行求和 |

原生 `SU2_CUDA_TRUE_RESIDUAL=1` 在求出增量后以原矩阵复算 $\rho_{\rm lin}=\lVert b-A\Delta q\rVert_2/\lVert b\rVert_2$，右端为零时用绝对二范数。复算用于历史输出，原生停止判断和自适应 CFL 仍使用迭代估算值。以 $10^{-3}$ 为目标时，复算后的对数列大于 $-3$ 表示该次超限。打开检查会增加一次矩阵乘及相应归约、通信，计时对照必须使用同一开关。

例如平均内迭代 `2.000 / 1.125` 表示 40 个外步合计 80 次流动和 45 次 SST 内迭代。每次内部又可包含多次预条件扫掠。外层密度降幅用首行 `rms[Rho]` 减去当前行，差值 1 表示下降一个数量级，无需再取对数。

## 8. 已有 CRM 单卡记录怎样解读

12 月 17 日的本地存档位于 `runs/review-fix-cjBXWU83/`，含运行脚本 `crm.py`、报告 `crm/README.md`、汇总 `crm/summary.csv`、逐步历史 `crm/history_all.csv` 和 WBT 配置 `crm/main/wbt/level/run.cfg`。版本 `383967649d`，RTX 6000D 物理 GPU 5，单进程 24 个主机线程，每组一次。

各网格内统一初场。M=0.85，Re=5×10⁶，WB 攻角 2.25°，WBT 攻角 2.35°。SST V2003m、Sutherland、Green–Gauss、Roe、湍流标量迎风，流动与输运均用 MUSCL 和 Venkatakrishnan。固定 CFL 2，湍流系数 0.8。FGMRES 窗口及上限 8，容差 $10^{-3}$，开启真残差检查。

| 网格 | 单元数 | 节点数 P | 边数 E |
|---|---:|---:|---:|
| CRM-WB 粗 | 2,156,544 | 2,204,089 | 6,564,408 |
| CRM-WB 中 | 5,111,808 | 5,196,193 | 15,503,776 |
| CRM-WBT 中 | 10,793,559 | 10,951,602 | 32,696,300 |

**表内秒数为 40 个外步的累计迭代时间**，含首步。最后一列是 WBT 每个外步的平均内迭代次数，按流动 / SST 排列。

| 方法 | WB 粗 / s | WB 中 / s | WBT 中 / s | WBT 平均内迭代 |
|---|---:|---:|---:|---:|
| 原生 Block Jacobi | 4.670 | 10.817 | 22.673 | 7.625 / 2.900 |
| 原生 Block ILU(0) | 5.476 | 12.593 | 26.582 | 4.250 / 1.750 |
| 多色 LU-SGS | **4.156** | 9.612 | 20.263 | 4.225 / 1.850 |
| 分层 LU-SGS | 4.625 | **8.952** | **17.139** | 2.000 / 1.125 |
| Line LU-SGS | 7.377 | 14.712 | 25.693 | 1.800 / 1.325 |
| 三角 Jacobi ×3 | 4.587 | 10.623 | 22.198 | 3.100 / 1.250 |
| RAS 四域 + LU-SGS | 4.241 | 9.768 | 20.292 | 4.275 / 1.850 |
| AmgX AMG 标准 | 12.323 | 27.827 | 显存不足 | — |
| AmgX AMG 补测，异步分配库 + COMPACT + SIZE_8 | — | — | 49.766 | 4.400 / 2.000 |

AmgX Block Jacobi 未纳入这轮对照。标准配置完成 23 组，补测 1 组。补测变更了库的分配方式和聚合参数，不参与标准配置排名。

- **内迭代少仍可能更慢。** WBT 中 Line 平均流动内迭代比 LEVEL 少 0.2 次，但 SST 次数略多，40 步总用时多 8.554 s。沿线消元、回代等会影响单次成本，已有记录未将各内核用时单独拆开。
- **线性容差要核对。** 原生 Jacobi 在三套网格分别有 7、7、8 个外步的流动真残差超限。其他六种原生方法的流动和 SST 超限数均为 0。
- **短程不能证明最终收敛。** WBT 分层在第 27 步首次完成连续 20 步密度降幅至少 0.4 阶的窗口，累计 11.593 s。本轮没有任何一组在 40 步内连续 20 步保持至少 1 阶降幅。不能用这张表判断最终 CL、CD 精度或达到稳态的总时间。

## 9. 显存预算

以下为**静态容量估算**，单位 GiB（$2^{30}$ 字节）。包含主要常驻数据，未采集峰值。假定单卡三维双精度、32 位索引、上述定常 SST 配置，流动块宽 $K=5$，窗口 $m=8$。多卡须按每个分区的自有点、halo、通信缓冲和实际边数重新估计。

相对显式路径，原生隐式主要增加 $16K^2(E+P)+16K(m+1)P$ 字节，包括边导数、对角与逆块、基向量、方向和增量。每增加一个窗口列，约增加 $16KP$ 字节。WBT 中每列约 0.82 GiB。把窗口从 8 增到 16，仅这部分约增加 6.53 GiB。

为复核下表，按 [CEulerGPU.cu 的分配项](../SU2_CFD/src/solvers/CEulerGPU.cu) 对此配置合并网格、状态、梯度、通量、线性系统和工作区，取共同基数 $B\approx1608P+497E+440F+120\lceil P/128\rceil$ 字节。$F$ 是边界记录数，以边界面数量 94,464、167,936、315,162 近似。$B$ 已含上段隐式开销，不能重复相加。该近似不适用于其他离散和窗口的直接套算。

| 方法 | 在 B 上增加的主要字节数 | WB 粗 / GiB | WB 中 / GiB | WBT 中 / GiB |
|---|---|---:|---:|---:|
| Block Jacobi | 已计入 B | 6.38 | 15.03 | 31.67 |
| Block ILU(0) | $12P+16E+16K^2E$ | 8.95 | 21.10 | 44.46 |
| 多色 LU-SGS | $12P+16E$ | 6.50 | 15.32 | 32.28 |
| 分层 LU-SGS，关闭共享索引 | $8P$ | 6.40 | 15.07 | 31.76 |
| 分层 LU-SGS，开启共享索引（默认） | $8P+4(2E+P)$ | 6.45 | 15.20 | 32.04 |
| Line LU-SGS | $48P+12L$ | 6.48 | 15.27 | 32.17 |
| 三角 Jacobi | $80P$ | 6.54 | 15.42 | 32.49 |
| RAS 四域 | $16(P+R)+8H+40S$ | 6.54 | 15.40 | 32.44 |

- 多色保存行顺序、行指针、分界和双向邻接。分层的两个行号数组占 $8P$ 字节。单卡共享索引为每个有向邻接项和每个节点各增加 4 字节，由 SpMV 和前后代共用，仅计一次。三角 Jacobi 额外保存两个 5 分量向量，扫掠次数变化不成倍增加工作区。
- Line 的 $L$ 为线数，三套网格分别为 81,243、189,704、430,881。RAS 的 $R$ 为重复点数，分别为 84,590、149,861、203,456。$H$ 是各扩展域有向邻接条目总数，$S$ 为最大扩展域点数。表中粗取 $H\approx2E(P+R)/P$、$S\approx P/4+R/3$，实际值随分区而变。
- 上述估算未完整计入 CUDA 上下文、图、对齐、临时缓冲、寄存器溢出和分配器保留空间。两位小数便于复算，不代表实测精度。原生五种 LU-SGS 在 WBT 的估算差距不到 1 GiB。
- AmgX 额外创建块 CSR、库内求解工作区、粗层矩阵与分配池，同时部分原生空间不再需要。无法用上表直接推断库内峰值。WBT 的标准 AMG 失败与补测成功应分开记录。

## 10. 如何复核或扩展实现

1. **固定线性系统。** 保存同一个 $A,b$ 和任意输入向量 $r$，固定分区、局部编号、颜色、边顺序与边界约束。先对照 $Ar$，再对照 $M^{-1}r$，最后比较 FGMRES 增量和真残差。不要用预条件输出是否满足 $Az=r$ 判断一次近似应用的正确性。
2. **对应算法建立 CPU 参考。** 多色按相同颜色、LEVEL 按相同局部编号串行前后代。Line 使用相同线集合和块三对角。三角 Jacobi 固定初值及每方向次数。RAS 固定子域、重叠与核心回写。分别覆盖 1、2、4、5 分量及边界行。跨设备比较记录最大绝对误差和相对二范数误差，单独检查多次运行是否可重复。
3. **核对多卡。** 在相同分区上对照每区的局部预条件结果及含 halo 的全局矩阵乘，再看归约范数。改变分区后比较真残差和最终物理量，不能直接要求每个方向与单卡逐位相同。
4. **复核完整算例。** 固定网格、初场、CFL、离散、容差、窗口和检查开关。报告等步时间、相同外残差目标下的累计时间、流动及输运超限次数、CL/CD 稳定程度。未达标时保留为未达标。计时入口见 [CFluidIteration.cpp](../SU2_CFD/src/iteration/CFluidIteration.cpp)。
5. **新增实现时保持入口一致。** 在 [配置检查](../SU2_CFD/src/solvers/CEulerGPU.cpp) 中处理选项与跨 rank 一致性，在 [GPU 调度](../SU2_CFD/src/solvers/CEulerGPU.cu) 中分开符号构建、数值准备和逐方向应用。核对 [分区求解](../SU2_CFD/src/solvers/su2_partition.cuh) 与 [输运组装](../SU2_CFD/src/solvers/su2_turbulence.cuh)，保留原矩阵供 SpMV 和真残差复核。补充日志与对应的串行参考测试。

已有入口包括 [基本 LU-SGS 和协作内核](../TestCases/cuda_lusgs_test.cu)、[Line](../TestCases/cuda_line_check.cu)、[三角 Jacobi](../TestCases/cuda_jacobi_check.cu)、[RAS](../TestCases/cuda_ras_check.cu)、[批量对照脚本](../TestCases/cuda_preconditioners.py) 和 [脚本测试](../TestCases/test_cuda_preconditioners.py)。这些链接指向现有实现与验证工具，本次仅做文档整理和静态核查。
