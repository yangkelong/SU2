# GPU 网格、壁面距离与求解器初始化修改说明

**分支** `feature/gpu`　**比较基线** `55f6c8cd5b`　**首次整理** 2026-12-19　**更新** 2026-12-22

本文分轮记录网格和求解器初始化的修改。首次整理覆盖 43 个已跟踪文件和 27 个新增文件。后续补充了 DeviceMesh 与 SU2B 读取优化。基线已包含三维 SpMV 与分层 LU-SGS 共享索引。使用方法见 [GPU 使用说明](GPU.md) 和 [功能覆盖表](GPU_Coverage.md)。

**本次更新**　[第 2.5 节](#25-su2b-读取与对象载入)介绍 CPU 如何读取 SU2B 并建立单元对象，[第 6.5 节](#65-su2b-读取性能与一致性)给出 CRM-HL3 的对照结果。这里的 P0、P1 指网格读取优化。第 4 节和第 6.2 节的 P0、P1 指此前的 SST 求解器初始化优化。

## 1. 修改概览

| 环节 | 原有流程 | 本轮改动 | 仍由 CPU 完成 |
|---|---|---|---|
| SU2B 读取 P0 | 每读一个点都定位到下一条记录，MPI 单进程也执行单元分发 | 连续分块读取，OpenMP 并行解包，单进程跳过分发 | 全部文件读取、解包与点对象载入 |
| 单元载入 P1 | 逐单元分配对象、节点数组和邻居数组，逐项插入编号映射 | 有序纯六面体按块分配，编号等于行号时省去哈希表 | 检查编号和类型、构造对象、管理内存 |
| 几何重建 | 单进程仍准备分区邻接、重建几何和通信边界 | 对满足编号和归属条件的网格直接复用读入对象 | 读文件、校验映射、设置物理边界 |
| 点连接和重编号 | RCM 前后各搜索一次点邻接 | CPU 或 GPU 直接构建两张 CSR 表，重编号后置换复用 | RCM 遍历、编号置换、逆映射 |
| 单元面匹配 | 主机建立单元邻接 | GPU 以完整顶点集合配对三角面与四边形面 | 边界面归属、方向检查、建边 |
| 对偶控制体 | 构建几何量后再次遍历计算质量 | 在 GPU 上共享单元中心、边法向及点邻接，联合计算 | 边界修正、质量归一化、全局统计 |
| 壁面距离 | CPU ADT 搜索后上传距离 | 增加 FP64 cuBQL 查询，直接写入求解器显存，编入 cuBQL 的适用 CUDA_FLOW 默认启用 | 提取壁面、MPI 汇总，显式 `ADT` 保留 CPU |
| SST 初场 | 在 CPU 构造完整迭代对象并预处理流场 | 满足条件时跳过两次主机流动预处理，精简数组，在 GPU 计算梯度和近壁量 | 初值、旧解、输出和必要的状态检查 |
| 输出 | 主机后处理依赖第一层高度 | 常驻壁距模式用设备上的高度生成 Y+ | 计算摩擦速度与运动黏度之比、监控、写文件 |

**CRM-HL3 粗网格本轮实测**　两版读取同一份 SU2B 文件。文件页缓存预热后，读取与载入从 **6.359 s 降至 1.130 s（5.63×）**，进程启动至 GPU 求解器就绪从 **18.483 s 降至 11.951 s（1.55×）**。两项计时都排除了外迭代。P0 和 P1 联合测试，未分别测定加速比。

**此前的 SST 初始化实测**　单独启用求解器初始化 P0、P1 后，求解器预处理从 7.568 s 降至 1.315 s，启动到 GPU 就绪从 36.325 s 降至 30.184 s。两侧都已包含前面的几何优化和常驻壁距。CPU 峰值减少 2.77 GiB，显存峰值相同。第 20 步全场接近，但未逐位一致。完整 CRM-HL3 的 CPU ADT 与 GPU 壁距严格核验仍存在差异，详见第 6 节。

## 2. 网格初始化

[驱动入口](../SU2_CFD/src/drivers/CDriver.cpp)按阶段选择实现。[UseCudaMeshStage](../Common/src/geometry/CPhysicalGeometry.cpp)要求 SU2_CFD、CUDA_FLOW、单 MPI 进程、三维单区、静态有限体积网格、无网格变形、无结构问题且 `MGLEVEL=0`。各阶段独立判断，某一阶段使用原算法时，其余适用的优化仍可启用。单进程多卡求解时，这部分网格准备使用当前设备。多进程保留分区和单元分发流程，仍可使用第 2.5 节的批量坐标读取和并行解包。

### 2.1 单进程几何与物理边界复用

单进程无跨进程单元分发需求。读取器在适用时省去分区邻接准备，随后检查能否省去重新分发和复制。

1. 要求纯六面体、点及单元全部在本进程，点号连续、单元的全局与局部编号一致，点归属正确。检查体单元和边界引用的点号以及未使用的输入点。
2. 排除周期、作动盘及通信边界。要求物理边界由四边形组成。条件满足时接管读入的点、单元和边界对象，建立连续编号逆映射，避免复制后再释放同一批几何数据。
3. 跳过收发列表扫描和物理边界面的重复构造。继续维护边界配置、标记及壁面节点属性，RCM 后刷新全局到局部点号映射。

不符合复用条件时，保留通用几何构造。越界点号等输入错误仍按 SU2 规则报告。

### 2.2 点到单元、点到点的 CSR 表

CSR 用行偏移和连续索引表示每个点的邻接关系。旧流程在 RCM 改变点号后，重新遍历网格生成两张表。新流程只建一次表。

- **点到单元**。统计各点关联的单元数，做前缀和后填入单元角点。GPU 原子写入的先后次序不固定，因此按原单元角点索引排回输入顺序。
- **点到点**。每个六面体角点只取沿三条棱连接的邻点，排除面对角和体对角，去重后按点号升序排列。
- **RCM 后的复用**。CPU 保留原种子选择、稳定排序和反序规则。按新旧编号关系搬移两张表的行，将邻点号换成新编号并重排，点到单元的单元顺序保留。CSR 容器移动接收已有数组，避免右值构造时再复制一份。

当前要求所有点属本进程、纯六面体、点数小于 `INT_MAX`、单元数不超过 `INT_MAX / 24`，每点关联 1–128 个单元。超出范围或建表失败时沿用两次建表。此处的 RCM 与求解器 LU-SGS 依赖分层各自独立。

### 2.3 GPU 单元面匹配

主机展开单元局部面，保留所属单元和面位置。设备端规范化每个面的顶点编号，按键的各列用 CUB 稳定基数排序。具有相同完整顶点集合的面相邻后，两条记录互填邻居，单条保留为未匹配面，供边界关联使用。顶点顺序不同不影响配对。

支持三角面、四边形面，面记录总数不超过 `INT_MAX`。重复顶点、非流形配对、索引超限或提交前临时设备缓冲区分配失败时，交给原有单元邻接实现。匹配结果确认后才写回主机网格。

### 2.4 GPU 对偶控制体和网格质量

该路径适用于点全部本地所有的纯六面体网格。展开索引使用 32 位无符号数。主机准备坐标、单元、边和邻接，设备依次执行三个核函数。

| 核函数 | 计算内容 | 结果的后续用途 |
|---|---|---|
| `computeElements` | 单元中心 | 边法向、子控制体体积，回写已有单元对象 |
| `computeEdges` | 按边汇总对偶面法向 | 点体积和质量指标、求解器通量 |
| `computePoints` | 汇总节点体积、正交性、面积和子体积极值 | 质量指标及控制体字段 |

CPU 补充边界法向与边界面积，完成归一化、极值输出，并以长双精度累加节点体积。GPU 路径成功时，驱动跳过原先独立的质量统计遍历。输入整行覆盖时免去预清零，下载缓冲区由多个 CPU 线程分段首次写入，面积及子体积最大值复用最终比值数组。保留原主机累加器的初始化规则，避免在写回后重复累加。

上述分工对应早期分阶段实现。后续 [DeviceMesh](../SU2_CFD/src/drivers/device_mesh.cu) 在适用网格上还将方向检查、建边、边界法向和质量归一化等工作移至 GPU。设备常驻条件见 [GPU 常驻网格与二进制输入](GPU.md#gpu-常驻网格与二进制输入)。

### 2.5 SU2B 读取与对象载入

配置沿用 `MESH_FORMAT= SU2B` 和 `MESH_FILENAME= hl3_mesh.su2b`。本轮只修改 CPU 工作。每次启动仍读取网格并执行几何预处理，未增加预处理缓存文件，也未改动磁盘格式、RCM 排序规则或 CUDA 求解内核。

#### P0 批量读取与并行解包

[二进制读取器](../Common/src/geometry/meshreader/CSU2BinaryMeshReaderBase.cpp)按下列方式处理有限体积网格。

1. **点坐标**　原流程逐点读坐标，再用文件定位跳过点编号。新流程每块连续读入最多 262,144 条完整记录，解包时略过编号。32 位编号会使部分 FP64 坐标不对齐，因此先用 `memcpy` 复制到局部数组，再按文件端序转换。只读入当前进程负责的点。
2. **体单元**　单进程先按单元数分配最终连接表，再按偏移量每块读取最多 131,072 个单元，保留文件中的 32 位或 64 位整数宽度。解包直接将“类型、节点、全局编号”写成“全局编号、类型、节点”的定长行，省去整网格的临时连接数组和逐项追加。
3. **并行方式**　主线程负责文件 I/O。每批至少 8,192 条记录时，OpenMP 线程分段写入不同的行。点对象载入也按点号并行，使用本进程的起始编号加局部行号。未编入 OpenMP 时串行执行。
4. **MPI 分发**　单进程直接使用文件内的单元，跳过向自身发送和接收。多进程仍按各点归属分发相邻单元，保留跨分区的单元副本，接收后使用同一套行解包逻辑。非 MPI 基准原本就没有 MPI 自发自收开销。

#### P1 六面体内存池与连续编号

[几何载入代码](../Common/src/geometry/CPhysicalGeometry.cpp)只在适用的单进程 SU2B 快速路径上尝试内存池。除第 2 节的静态三维单区条件外，还要求无周期和作动盘、本进程持有全部体单元，且每行均为六面体、全局单元编号恰好等于从零开始的行号。编号连续但文件行顺序打乱时，仍使用普通对象和映射。

- **内存分配**　每块最多 16,384 个 [CPooledHexahedron](../Common/include/geometry/primal_grid/CHexahedron.hpp)，每个对象内嵌 8 个节点编号与 6 个邻居编号。各线程按块构造单元，保留原有的 `elem[i]` 访问方式。CRM-HL3 的 7,715,119 个单元共使用 471 块。
- **编号和所有权**　编号检查通过后直接以行号定位单元，跳过逐项构建 `Global_to_Local_Elem`。几何复用成功时，索引和内存块一起移交给最终几何对象，析构时按块释放。普通单元仍独立拥有数组，基类增加了两个指针，其他网格的内存变化需要单独评估。
- **兼容路径**　混合单元、乱序编号、多进程或关闭快速路径时沿用普通对象和映射。若建池后点归属或边界检查未通过，先补建恒等映射，再走原分发流程。输入点号越界仍按原规则报错。

下面两行分别确认使用了内存池和几何复用。只看到第一行时，不能推断已跳过后续几何分发。

```text
SU2B: pooled 7715119 hexahedra in 471 blocks (identity IDs).
CUDA mesh: reusing single-rank geometry.
```

## 3. 三角形投影与 cuBQL 壁面距离

### 3.1 CPU 与 GPU 共享三角形算法

旧 Gram 解法的分母含两个相近大数之差，细长三角形上容易丢失有效数字。现在 [ProjectTriangle](../Common/include/adt/triangle_distance.hpp) 同时提供默认叉积投影和可选原 Gram 投影，CPU ADT 与 CUDA 使用相同的编译选择。

令三角形为 A、B、C，查询点为 P。取 `u=B−A`、`v=C−A`、`w=P−A`、`n=u×v`。投影参数和面内距离平方为

```text
r  = 2 ((w × v) · n) / (n · n) − 1
s  = 2 ((u × w) · n) / (n · n) − 1
d² = (w · n)² / (n · n)
```

保留 SU2 的面内参数容差。当法向平方与两边长度平方乘积之比不超过 1e−12 时，直接从端点构造 BC，以 AB×BC 重算法向。重算后该比值仍不超过 1e−30 时按退化面处理。投影在面外或面退化时比较三条有限线段距离。另处理共享顶点、零长度边和极端尺度。CPU ADT 记录产生最小上界的候选，避免退化输入下距离与最近面标识脱节。

四边形仍按双线性曲面处理，保留 Newton 迭代、细分及边界线段距离。原始四边形不会被拆成两个平面三角形。

### 3.2 从主机提取到设备查询

1. 主机按源区提取三角形、四边形和来源信息。MPI 进程先统一模式，收集各分区壁面。连接表使用各自的坐标偏移修正局部点号。无本地壁面的进程也参与集体操作。
2. 常驻模式把壁面计划保存在 `CGeometry::deviceWall`。求解器完成分区后，各设备用最终局部编号的坐标查询自有点和各层 halo。每张卡需要完整源壁面与树，显存开销随全局壁面规模增长。
3. GPU 为每个原始面建立 FP64 轴对齐包围盒 AABB，各轴扩展 `max(1e−25, 1e−6 × 轴跨度)`。每个源区的混合面共享一棵双精度二叉 BVH。用保守剪枝缩小搜索范围，叶节点调用 SU2 面距离函数。
4. 常驻路径对每个源区、每个设备的全部本地点一次查询，取消每批 2²⁰ 点的限制。首个源区直接写入 `v.distance`，后续源区逐点取最小值。无壁面时置零。查询结果直接供求解器使用，每点一个 8 字节距离。
5. 最近面索引用于查询内的等距选择。常规路径不分配全场 `Hit`，不下载距离或最近面编号，也无需再次上传距离。依赖主机壁距字段的分析应使用 ADT 或 VERIFY。

**依赖与失败处理**。当前使用 cuBQL `97a3918` 的内部 FP64 单循环遍历 `points::detail::traverseDouble`。升级库时应复核接口、剪枝及等距处理。保留指针、数量和大小溢出、面类型、64 层遍历栈限制及 CUDA 执行错误检查。显式 GPU 查询失败时报错，避免悄悄重建 CPU ADT。移除了逐批主机同步和逐点结果扫描，建树内部的节点计数回读、必要完成点及输出传输仍存在。

### 3.3 后端与核验语义

| 环境变量 `SU2_CUDA_WALL_DISTANCE` | 查询地点 | 主机可用的结果 |
|---|---|---|
| 未设置 | 编入 cuBQL 的适用 CUDA_FLOW 使用分区后的 GPU；其他情况使用 CPU ADT | 设备模式不回传全场距离、最近面编号及 SST 高度；ADT 保留主机字段 |
| `ADT` | CPU ADT | CPU 距离及最近面信息，求解时上传需要的字段 |
| `CUBQL` | 分区后的 GPU | 不回传全场距离、最近面编号及 SST 高度 |
| `VERIFY` | GPU 查询和 CPU ADT 参考 | 回传完整命中结果，核对后回写主机节点字段 |

VERIFY 使用已汇总的壁面构造参考 ADT，避免再次全局收集。要求距离差不大于 `32 ε max(1, d_cpu, d_gpu)`，来源区、rank、marker 和元素编号也要相同。即使距离接近，共享边、顶点处选择不同面也会导致严格核验失败。壁距路径独立于单进程网格加速开关，仅适用于需要壁距的三维 CUDA_FLOW 有限体积问题。设备分区代码包含单进程多卡与 MPI 路径，本轮仅做单卡 GPU 实测。

## 4. 求解器和初始条件

### 4.1 哪些配置可以省去 CPU 初始化工作

[ResidentSSTStartup](../SU2_CFD/include/solvers/resident_init.hpp)集中判断是否精简主机对象。以下条件需同时满足。

- 已有常驻设备壁面计划，启用了 CUDA_FLOW，求解可压缩 RANS-SST，流体为标准空气或理想气体。
- 定常、单区、单层、自由来流冷启动，流动使用普通迎风 Roe，无单独的重构梯度，无低耗散 Roe。
- 无重启、伴随、固定升力模式、发动机、作动盘、文件入口剖面、周期边界、转捩、组分或混合 RANS/LES。

满足条件时日志显示 `CUDA resident SST startup: device gradients, no host flow sweeps.`。重启、ADT、VERIFY 和其余未满足条件的配置继续使用原主机构造流程。**常驻壁距与精简主机构造是两个不同的选择**。例如重启可以用 CUBQL 计算壁距，但仍需读取并建立完整的重启状态。

### 4.2 P0 减少重复计算并保留 SST 离散选择

原求解器工厂为 SST 初始化调用两次主机流场预处理。现在由设备根据上传的初场计算所需梯度，配合常驻壁距初始化 SST 混合函数及涡黏度。符合条件时跳过两次主机扫描，同时免去流动和标量求解器为 CPU 通量装配构造完整边着色表。

**为什么还要保留一部分着色计算？** 原求解器用着色效率决定归约策略，选择会影响 SST 扩散项的隐式对角块。直接删除判断可能改变线性系统。新版保留线程数、边分组、末组填充和效率阈值的原有语义。

- 单线程直接计算末组不足造成的空余工作量。
- 多线程按原顺序分组，以每点 64 位冲突掩码统计各颜色的边数，无需存放完整的边排列。超出容量或点数限制时复用原着色判定。
- MPI 沿用求解器依据全局边数的判定。该逻辑不改变 GPU LU-SGS 的前代和回代顺序。

### 4.3 P1 精简主机变量和线性工作区

沿求解器和变量构造函数传递 `residentOutput`。普通主机和其他求解路径仍使用原分配逻辑。精简路径区分初场、输出用数据和仅供迭代的工作区。

| 数据 | 精简路径的处理 | 原因 |
|---|---|---|
| 守恒量、k、ω、旧解 | 保留初始值和必要副本 | 上传初场及恢复非物理状态 |
| 残差、局部 CFL、时间步、输出用限制器 | 保留必要空间，输出前更新 | 监控和文件写出仍访问主机对象 |
| 原始变量、原始变量梯度、必要的最小二乘矩阵 | 保留 | 输出时重构物理量和计算力 |
| 涡量、应变率、壁面剪应力、涡黏度等 | 保留后处理使用的数组 | 支持场输出及壁面量 |
| CPU 线性解向量、截断误差、重构极值 | 省去未使用的工作区 | 线性迭代与重构在 GPU 完成 |
| SST 梯度、混合函数等工作数组 | 设备端生成和使用 | 避免填充 CPU 副本后再复制 |

大数组的部分初始化改用 OpenMP 静态划分，并行完成首次写入。GPU 迭代矩阵、Krylov 工作区、共享 SpMV 索引和 LU-SGS 分层保持原配置，因此本轮收益主要体现在 CPU 内存和启动时间。

### 4.4 SST 第一层高度、Y+ 与其他壁距使用方

**壁距**是节点到最近壁面的距离，壁面节点自身距离通常为零。**SST 第一层高度**供近壁边界条件使用，需要从流体侧邻点计算。两者不可互换。

1. 对自有无滑移壁面节点，GPU 在相邻点中排除无滑移壁面点，取大于 EPS 的最小壁距。没有可用邻点时，按 `2 × 完整体积 / 黏性边界面积法向量之和的模` 计算，完整体积含周期体积。结果写入 `face.spacing`。
2. 常驻模式下主机缺少高度，原输出路径可能把 Y+ 写成零。现在输出时用壁面剪应力、密度和分子黏度得到 `uτ/ν`，将该系数送至 GPU，乘以常驻高度得到 `Y+ = uτ y / ν`。按壁面索引回传 Y+，分区只更新自有点，避免 halo 重复写入。这里仍有输出传输与同步。
3. 常驻路径的 Roe 耗散传感器使用设备距离。SA 在主机后处理里仅在粗糙度修正实际需要时读取壁距。此改动没有扩展 CUDA_FLOW 的粗糙壁面或壁函数支持。

## 5. 构建、启用与排查

### 5.1 编译选项

在现有 CUDA 正向全双精度 Meson 构建上，可以按下例增加 cuBQL。将 `build-gpu` 换成实际构建目录，`CUBQL_ROOT` 指向包含 `cuBQL/bvh.h` 的库根目录。未指定依赖时仍可构建 CPU ADT 和其他 CUDA 功能。单精度、混合精度或未启用常规 CUDA 的构建不接受该依赖。

```bash
CUBQL_ROOT=/path/to/cuBQL
meson configure build-gpu -Dcuda-cubql-root="$CUBQL_ROOT" -DSU2_ADT_LEGACY_TRIANGLE=false
ninja -C build-gpu SU2_CFD/src/SU2_CFD
```

`-DSU2_ADT_LEGACY_TRIANGLE=true` 选择 Gram 投影，默认值为 `false`。切换后重新编译。Meson 会同步 C++ 与 CUDA 的宏。若曾在 `cpp_args` 或 `cuda_args` 手动定义同名宏，恢复叉积时也要移除手动定义。该开关影响 CPU ADT，包括未启用 cuBQL 的构建。原 Gram 模式仍共享本轮的退化边及元数据保护。

### 5.2 运行开关与日志

下表均为进程环境变量。SU2 配置文件仍需按 [GPU 使用说明](GPU.md) 启用 `ENABLE_CUDA= YES` 和 `CUDA_FLOW= YES`。

| 环境变量 | 默认行为及备选值 | 如何辨认 |
|---|---|---|
| `SU2_CUDA_FAST_MESH` | 默认尝试几何复用和适用的 SU2B 内存池。`0` 同时关闭这两项，仍保留 P0 批量读取 | `SU2B: pooled`、 `reusing single-rank geometry`、`reusing physical boundaries without MPI exchange` |
| `SU2_CUDA_MESH_POINTS` | 默认 GPU，`CPU` 指主机直接建 CSR，`0` 使用原有两次建表 | `GPU point CSR` 或 `CPU point CSR` |
| `SU2_CUDA_MESH_FACES` | 默认尝试 GPU 面匹配，`0` 关闭 | `matched element faces` |
| `SU2_CUDA_MESH_VOLUME` | 默认尝试 GPU 体积及质量统计，`0` 关闭 | `computed dual volumes and quality` |
| `SU2_CUDA_WALL_DISTANCE` | 编入 cuBQL 的适用 CUDA_FLOW 默认 `CUBQL`，可选 `ADT`、`VERIFY`；未编入时默认 `ADT` | 查看壁距后端及 `cuBQL FP64 verified against CPU ADT` 等日志 |
| `SU2_CUDA_WALL_TIMING` | 默认关闭，`1` 启用分项计时 | `faces_h2d`、`aabb`、`bvh_build_refit`、`resident_query`、`sst_spacing`、`sst_blend_eddy` |

示例沿用本次测试主机的物理 GPU 5 UUID。请在网格和配置文件已就绪的独立运行目录使用。其他机器需要核对其物理设备 UUID。

```bash
export CUDA_VISIBLE_DEVICES=GPU-cd0a8150-1b6c-e37b-69c2-030d77503f88
export SU2_CUDA_GPUS=1 OMP_NUM_THREADS=32
export SU2_CUDA_MESH_POINTS=GPU SU2_CUDA_LU_SGS=LEVEL
export SU2_CUDA_WALL_DISTANCE=CUBQL SU2_CUDA_WALL_TIMING=1
taskset -c 32-63 /path/to/SU2_CFD -t 32 hl3.cfg
```

四个网格开关全部置为 `0` 仅关闭对应网格优化。改用 `ADT` 也会改变壁距和 SST 初始化路径。要单独测量求解器 P0、P1 的收益，应使用本轮前后的两个可执行文件，并让两者都使用相同的 CUBQL 常驻壁距。

## 6. 实测结果和验证边界

### 6.1 分轮性能记录

各轮均使用物理 GPU 5 上的 CRM-HL3 粗网格。每一行都以该轮修改前的版本为基线。不同轮次的计时边界、重复次数、壁距后端和几何输出选项有差别，不能将各行节省的秒数相加，也不能用首尾两轮直接计算一个总加速比。

| 轮次与项目 | 修改前 | 修改后 | 统计说明 |
|---|---:|---:|---|
| 首轮几何重建与边界处理 | 35.642 s | 3.984 s | 对照基线提交，单次 |
| 首轮体单元面邻接 | 16.321 s | 0.670 s | 含主机打包、传输、匹配和回写 |
| 首轮对偶控制体与网格质量 | 14.807 s | 1.542 s | 合并原先两个阶段 |
| 后续几何复用与边界处理 | 3.938 s | 1.388 s | 两轮均值，固定 CPU ADT |
| 后续对偶控制体与质量统计 | 1.528 s | 0.749 s | 两轮均值，减少主机内存操作 |
| 节点连接与 RCM | 8.199 s | 2.212 s | 两轮均值，CPU 直接建 CSR 为 2.296 s |
| 常驻壁距查询 | 14.879 s | 2.701 s | 通用遍历与 FP64 单循环遍历，后者三轮中位数 |
| SST 求解器及初始条件 | 7.568 s | 1.315 s | 均为常驻单循环，三轮中位数 |

**历史启动记录**　以下各轮均为 CRM-HL3 粗网格、32 个 OpenMP 线程。早期插桩从 `main` 计至首次调用 GPU Step 前，后续使用进程启动和求解器就绪日志。输入格式、计算路径及统计口径随轮次变化，表中首尾数据只用于追溯耗时变化。本轮加速比使用第 6.5 节同条件复测的基线。

| 版本或阶段 | 网格读取与载入 | 启动至求解前 | 统计方式 |
|---|---:|---:|---|
| 早期 ASCII 读取和主机几何处理 | 15.340 s | 113.92 s | 读取 12.940 s，载入 2.400 s，程序内插桩 |
| SST 初始化优化后 | 16.171 s | 30.184 s | 3 次中位数，见第 6.2 节 |
| DeviceMesh 修复后，使用 SU2B | 6.648 s | 19.033 s | 3 次中位数 |
| 本轮 SU2B 修改前复测 | 6.359 s | 18.483 s | 文件页缓存预热后 2 次均值 |
| 本轮 SU2B 修改后复测 | 1.130 s | 11.951 s | 同上 |

### 6.2 SST 求解器初始化 P0、P1 同条件测试

CRM-HL3 有 7,715,119 个六面体、7,795,323 个节点、23,305,879 条边，原始壁面含 132,858 个四边形。物理 GPU 5 为 RTX 6000D，PCI D4:00.0。单进程，32 个 OpenMP 线程绑定逻辑核 32–63。每版串行运行三次，两次关闭流场输出，一次输出二进制重启文件。以下取各项中位数，总计独立统计。

使用自由来流，M=0.2，攻角 8°，Re=3,260,000，RANS-SST V2003m，Green–Gauss，Roe，流动和湍流均用 MUSCL，隐式 Euler，固定 CFL 10，湍流 CFL 系数 0.8，FGMRES 加 Level LU-SGS，线性上限及重启窗口各 10，线性容差 0.001，20 个外迭代步。各次均有原网格的单个畸变四边形警告。

| 阶段 | 优化前 | 优化后 |
|---|---:|---:|
| 启动、配置和 MPI | 0.406 s | 0.389 s |
| 网格读取与载入 | 16.130 s | 16.171 s |
| 几何重建与边界 | 0.822 s | 0.789 s |
| 点连接 | 0.700 s | 0.693 s |
| RCM 重编号 | 1.524 s | 1.551 s |
| 单元连接、面匹配与方向 | 0.799 s | 0.810 s |
| 边与顶点 | 0.936 s | 0.928 s |
| 控制体与质量统计 | 0.803 s | 0.820 s |
| 其余几何处理 | 1.506 s | 1.572 s |
| 主机壁面准备 | 0.091 s | 0.089 s |
| **求解器预处理与初始条件** | **7.568 s** | **1.315 s** |
| 数值方法与迭代器 | 0.396 s | 0.370 s |
| GPU 求解器构造 | 4.683 s | 4.665 s |
| **启动至求解器就绪** | **36.325 s** | **30.184 s** |
| 20 步纯迭代 | 7.456 s | 7.438 s |
| 平均每步 | 372.80 ms | 371.89 ms |

求解器预处理按 `Solver Preprocessing` 到 `Numerics Preprocessing` 计时，缩短 82.6%，该阶段加速 5.75 倍。启动至就绪缩短 16.9%。该轮优化后的 GPU 构造中主机打包约 1.220 s，设备创建约 3.450 s，后者已经包含 2.711 s 的壁距查询。CUDA 事件间隔可能包含首次模块加载和主机提交空隙。纯迭代只累加含首步的 `FlowIterTime(s)`，排除初始化、监控和输出。每步相差约 0.91 ms，尚不足以证明迭代提速。

| 资源指标 | 优化前 | 优化后 |
|---|---:|---:|
| 求解器预处理结束 RSS | 12.454 GiB | 9.642 GiB |
| GPU 求解器就绪 RSS | 14.146 GiB | 11.370 GiB |
| CPU 进程峰值 | 18.216 GiB | 15.445 GiB |
| GPU 进程显存峰值 | 24.467 GiB | 24.467 GiB |

主机峰值取 Linux `ru_maxrss`，端点 RSS 与同一 PID 的 NVML 显存每约 25 ms 采样，可能遗漏极短的显存分配。另用插桩程序定位节省时间的来源，旧版取两次均值，新版为单次，故与上表中位数略有差别。

| 函数分项 | 优化前 | 优化后 |
|---|---:|---:|
| 物性与来流 | 0.022 s | 0.021 s |
| 流动线性向量和辅助数组 | 0.401 s | 0.203 s |
| CPU 边着色及 SST 归约选择 | 1.178 s | 0.098 s |
| 边界及参考量 | 0.052 s | 0.061 s |
| 流动节点变量 | 2.179 s | 0.499 s |
| 物理状态检查、边计数和通信 | 0.280 s | 0.281 s |
| SST 变量与求解器 | 0.940 s | 0.159 s |
| SST 初始化相关 CPU 流动预处理 | 2.292 s | 0.000013 s |

### 6.3 正确性检查

| 对照 | 结果及限制 |
|---|---|
| ✅ 几何拓扑与 RCM | 首轮 46,290,714 条单元面记录、46,611,758 个边端点索引与原版相同。CSR 轮的全部 7,795,323 个节点 RCM 编号相同 |
| ✅ 控制体和质量 | 首轮节点体积均为正，最大相对差 1.284×10⁻¹³。正交角最大绝对差 1.882×10⁻¹¹ 度 |
| ✅ CPU 极扁三角形 | 100 个 AC 边上点对高精度参考的最大距离误差从 1.818×10⁻² 降至 3.174×10⁻²⁴。该构造样本不能代表真实网格误差率 |
| ✅ 小网格 | 混合面、稀疏壁面严格 VERIFY 通过。819 节点箱体用 ADT 与 CUBQL 冷启动、重启各 20 步，历史和全场输出含 Y+ 在容差内 |
| ⚠️ CRM-HL3 四边形壁距 | 早期独立接口对照中最大距离差 1.82×10⁻¹²，940,169 点超过严格距离容差，80,962 点的面编号不同。此为常驻改造前的独立测试，最新版尚未取得全网格严格核验通过的结果 |
| ✅ 求解器初始化前后 | 20 步三组配对的 log RMS 密度、k、ω 最大绝对差分别为 9.992×10⁻¹⁵、9.77×10⁻¹⁵、0。CL、CD 分别为 7.994×10⁻¹⁴、5.995×10⁻¹⁴。流动和湍流线性步数完全相同，前代与回代均为 254 层 |
| ⚠️ 全场逐位一致性 | 第 20 步重启文件坐标逐位一致，七个求解变量存在末位差异。最大字段相对 L₂ 差异 2.233×10⁻¹¹，优化前独立重复一次的参照值为 2.588×10⁻¹¹，均来自 k |
| ⏳ 未验证 | 本轮未做多张物理 GPU 的联机验证，也未验证长期收敛和其他工况的性能 |

第 20 步的场比较覆盖所有节点，按原编号直接比较。相对 L₂ 定义为字段差向量二范数除以优化前字段二范数。以下两版均使用 GPU 常驻壁距，该对照不能替代 CPU ADT 与 cuBQL 的独立核验。

| 字段 | 最大绝对差 | 相对 L₂ |
|---|---:|---:|
| 密度 | 4.899e−12 | 5.027e−15 |
| x 动量 | 3.989e−11 | 1.173e−13 |
| y 动量 | 1.558e−11 | 4.926e−13 |
| z 动量 | 5.975e−12 | 1.842e−13 |
| 能量 | 1.392e−11 | 7.059e−15 |
| k | 2.105e−15 | 2.233e−11 |
| ω | 1.304e−7 | 9.153e−14 |

### 6.4 复核入口

仓库根目录下，使用已有 CPU 双精度 MPI 构建执行离线检查。两个 GPU 回归脚本需事先限定可见设备并构建启用 cuBQL 的求解器。独立 CUDA 测试的编译命令见 [GPU 使用说明](GPU.md)。

```bash
python3 TestCases/cubql_wall_offline.py build-cpu /path/to/cuBQL
python3 TestCases/cuda_mesh_regression.py build-gpu/SU2_CFD/src/SU2_CFD
python3 TestCases/cuda_sst_startup.py build-gpu/SU2_CFD/src/SU2_CFD
```

本机历史数据位于 `SU2-gpu/runs/`，与源码仓库分开存放。以下目录名用于定位实验记录，不是构建依赖。

| 记录 | 子目录及文件 |
|---|---|
| 首轮几何、后续几何复用、CSR | `geometry-XGJc08/README.md`、`p01-AgMqbA67/README.md`、`point-csr-K4hq90sV/README.md` |
| 三角形与壁距独立对照 | `triangle-cpu-pyo7QrOF/report.md`、`cubql-gpu5-4LPxjPCK/README.md`、`cubql-compare-6V4mEatg/README.md` |
| 常驻壁距 | `wall-resident-RoimlHxe/README.md` |
| 求解器 P0、P1 | `hl3-init-yWp8sU0G/` 下的 `README.md`、`hl3.cfg`、`stages.csv`、`detail.csv`、`history-diff.csv`、`tuned-fields.csv`、`before-repeat-fields.csv` |
| 早期启动分解、DeviceMesh 修复 | `hl3-linear-opt/startup/README.md`、`mesh-fix-sp4SOw95/bench/README.md` |
| SU2B 读取 P0、P1 | `read-cpu-clo5YPPN/` 下的 `README.md`、`hl3.cfg`、`metrics.csv`、`history_delta.csv`、`tuned-fields.csv`、`repeat-fields.csv` 和 `read.patch` |

### 6.5 SU2B 读取性能与一致性

**对照条件**　两版均使用同一份 893 MiB 的 CRM-HL3 粗网格 SU2B 文件，已包含 DeviceMesh、cuBQL 常驻壁距和 SST 精简初始化。物理 GPU 5（RTX 6000D，PCI D4:00.0），非 MPI 单进程，32 个 OpenMP 线程绑定逻辑核 32–63。自由来流、M=0.2、攻角 8°、Re=3,260,000，RANS-SST V2003m、Roe、MUSCL、固定 CFL 10、FGMRES 加 Level LU-SGS，线性迭代上限和重启窗口均为 10。两版均运行 3 个外迭代步用于核验。

**样本选择**　先运行新版再运行旧版，各写一次重启文件。这两次读取与载入分别为 4.958 s 和 6.525 s。未主动清空系统页缓存，两次首次运行的文件驻留条件不同，因此无法推断冷盘加速比。随后关闭流场输出，按旧、新、新、旧顺序串行复测。旧版两次耗时为 6.381 s、6.338 s，新版为 1.135 s、1.124 s。下表按各版两次均值计算，差值与比值使用未舍入数据。

| 阶段 | 优化前 | 优化后 | 节省 | 加速比 | 耗时降低 |
|---|---:|---:|---:|---:|---:|
| 读取和解包 | 3.420 s | 0.585 s | 2.835 s | 5.85× | 82.9% |
| 建立点和体单元对象 | 2.285 s | 0.232 s | 2.053 s | 9.86× | 89.9% |
| 载入边界、释放读取器及检查几何复用条件 | 0.654 s | 0.313 s | 0.341 s | 2.09× | 52.2% |
| **网格读取与载入合计** | 6.359 s | 1.130 s | 5.229 s | 5.63× | 82.2% |
| **进程启动至 GPU 求解器就绪** | 18.483 s | 11.951 s | 6.532 s | 1.55× | 35.3% |

**计时边界**　用主机单调时钟记录日志。读取阶段从 `Geometry Preprocessing` 开始，在 `grid points` 和 `surface markers` 处分段，至 `reusing single-rank geometry` 结束。总启动时间从启动进程计至 `CUDA resident RANS-SST`，包含前三项以及后续几何、壁距和求解器准备，排除外迭代和输出。总启动节省 6.532 s，其中读取与载入节省 5.229 s。其余 1.303 s 来自后续阶段的计时差异，无法由这组实验单独归因于 P0 或 P1。

**文件访问**　同网格主线程 `strace` 历史记录与新版记录中，`lseek` 由 7,795,350 次降至 25 次，`read` 由 61,143 次降至 378 次。统计包含进程访问的其他文件，跟踪运行的耗时未纳入上表。

| 资源 | 优化前 | 优化后 | 减少 |
|---|---:|---:|---:|
| 读取阶段 CPU 峰值 | 3.319 GiB | 2.761 GiB | 572 MiB |
| 全进程 CPU 峰值 | 16.058 GiB | 15.611 GiB | 458 MiB |
| 进程显存峰值 | 24.467 GiB | 24.467 GiB | 0 MiB |

读取峰值取几何复用检查前的 `VmHWM` 采样最大值，全程 CPU 峰值取 `ru_maxrss`。主机状态和 NVML 进程显存约每 25 ms 采样一次。

#### 第 3 步全场与逐步历史

| 核验项 | 新旧版对照 | 旧版重复运行参考 |
|---|---|---|
| 全部 7,795,323 个节点的坐标 | 逐位一致 | 逐位一致 |
| 7 个解变量中最大的字段相对 L₂ 差异 | 1.76×10⁻¹⁴ | 1.63×10⁻¹⁴ |
| ω 的最大绝对差 | 9.68×10⁻⁹ | 9.90×10⁻⁹ |
| 密度、k、ω 的 RMS 残差及两组线性迭代数 | 3 步输出均相同 | 3 步输出均相同 |
| CL 最大绝对差 | 9.06×10⁻¹⁴ | 5.06×10⁻¹⁴ |
| CD 最大绝对差 | 6.04×10⁻¹⁴ | 4.00×10⁻¹⁴ |

全场按原编号比较重启文件。历史量按相同输出设置配对，取各步的最大绝对差，旧版参考列取旧版各次运行同一步的最大跨度。解变量有末位差异，与旧版自身重复运行的差异同量级。两版均保留原网格的一个畸变四边形警告。此处只验证短程一致性，未评估长期收敛、迭代加速或多 GPU 扩展性。

#### 回归测试与复现

[SU2B 回归脚本](../TestCases/su2b_mesh_regression.py)生成二维三角形与四边形混合网格、三维六面体网格，覆盖 32 位和 64 位编号、大小端及逆序单元。非 MPI CPU、GPU 5、CPU MPI 单进程和双进程各 10 组，共 40 组重启文件与对应 ASCII 参考逐字节相同。MPI 首次运行在退出时发生通信错误，使用本机 MPICH 和 `FI_PROVIDER=tcp` 复测通过。另有 51 项单元测试通过，共 75,524 项断言。两版均未启用 MLPCpp，依赖它的 1 项测试未能运行。

以下命令从仓库根目录运行。将构建目录换成本机路径。最后一行的设备 UUID 只对应本次测试主机的物理 GPU 5。

```bash
python3 TestCases/su2b_mesh_regression.py build-cpu/SU2_CFD/src/SU2_CFD
FI_PROVIDER=tcp python3 TestCases/su2b_mesh_regression.py build-mpi/SU2_CFD/src/SU2_CFD --ranks 1
FI_PROVIDER=tcp python3 TestCases/su2b_mesh_regression.py build-mpi/SU2_CFD/src/SU2_CFD --mpiexec mpiexec.mpich --ranks 2
CUDA_VISIBLE_DEVICES=GPU-cd0a8150-1b6c-e37b-69c2-030d77503f88 python3 TestCases/su2b_mesh_regression.py build-gpu/SU2_CFD/src/SU2_CFD --cuda
```

复测性能需分别编译网格读取修改前后的版本，使用第 6.4 节所列运行目录的 `bench.sh`、`run.sh` 和 `metrics.py` 核对配置、运行顺序及统计方法。只设置 `SU2_CUDA_FAST_MESH=0` 仍会执行批量读取，还会关闭几何复用，无法复现本轮旧版基线。

## 7. 修改文件索引

按功能列出初版修改和本次 SU2B 补充涉及的文件。表内文件名链接到仓库中的相应源码。同一行的文件共享一项职责，状态按相对基线的变化标注。本说明文件本身不计入下表。

### 7.1 构建和使用文档

| 状态 | 文件 | 修改职责 |
|---|---|---|
| 修改 | [meson_options.txt](../meson_options.txt)、[meson.build](../meson.build) | 声明 cuBQL 根目录和 Gram 对照选项，统一 CPU 与 CUDA 宏 |
| 修改 | [Common/src/meson.build](../Common/src/meson.build) | 检查 cuBQL 头文件及精度限制，按需编入壁距模块 |
| 修改 | [SU2_CFD/src/meson.build](../SU2_CFD/src/meson.build) | 将点、面、控制体三组主机代码和设备代码加入 CUDA_FLOW 目标 |
| 修改 | [UnitTests/meson.build](../UnitTests/meson.build) | 注册 CPU ADT 三角形测试 |
| 修改 | [GPU.md](GPU.md) | 补充构建、环境变量、启用条件、回归命令及计时口径 |
| 修改 | [GPU_Coverage.md](GPU_Coverage.md) | 更新 CPU/GPU 分工、常驻范围和严格核验限制 |

### 7.2 几何与网格

| 状态 | 文件 | 修改职责 |
|---|---|---|
| 修改 | [CSU2BinaryMeshReaderBase.cpp](../Common/src/geometry/meshreader/CSU2BinaryMeshReaderBase.cpp) | P0 坐标分块读取、连接表预分配、并行解包及单进程跳过分发 |
| 修改 | [CGeometry.hpp](../Common/include/geometry/CGeometry.hpp)、[CGeometry.cpp](../Common/src/geometry/CGeometry.cpp) | P1 持有六面体对象块，区分按块释放和逐对象释放 |
| 修改 | [CHexahedron.hpp](../Common/include/geometry/primal_grid/CHexahedron.hpp) | P1 内嵌节点与邻居编号，构造固定地址的六面体数组 |
| 修改 | [CPhysicalGeometry.hpp](../Common/include/geometry/CPhysicalGeometry.hpp)、[CPhysicalGeometry.cpp](../Common/src/geometry/CPhysicalGeometry.cpp) | 点对象并行载入、顺序编号检查、分块构造和所有权移交，保留几何接管、边界处理、RCM 表复用与质量统计收尾 |
| 修改 | [CPoint.hpp](../Common/include/geometry/dual_grid/CPoint.hpp)、[CPoint.cpp](../Common/src/geometry/dual_grid/CPoint.cpp) | 安装 CSR 并按 RCM 排列重映射邻点 |
| 修改 | [CPrimalGrid.hpp](../Common/include/geometry/primal_grid/CPrimalGrid.hpp)、[CPrimalGrid.cpp](../Common/src/geometry/primal_grid/CPrimalGrid.cpp) | 统一访问普通对象和内存池中的节点与邻居数组，接收预计算单元中心 |
| 修改 | [graph_toolbox.hpp](../Common/include/toolboxes/graph_toolbox.hpp) | 用移动构造接收行偏移和内部索引 |
| 修改 | [CDriver.cpp](../SU2_CFD/src/drivers/CDriver.cpp) | 按阶段调用网格优化，保留原流程入口，避免重复统计质量 |
| 新增 | [mesh_points.hpp](../SU2_CFD/src/drivers/mesh_points.hpp)、[mesh_points.cpp](../SU2_CFD/src/drivers/mesh_points.cpp)、[mesh_points.cu](../SU2_CFD/src/drivers/mesh_points.cu) | 点表接口与规模限制、CPU 直接建表、GPU 计数与填表 |
| 新增 | [mesh_faces.hpp](../SU2_CFD/src/drivers/mesh_faces.hpp)、[mesh_faces.cpp](../SU2_CFD/src/drivers/mesh_faces.cpp)、[mesh_faces.cu](../SU2_CFD/src/drivers/mesh_faces.cu) | 面记录定义、主机打包与回写、GPU 键排序与配对 |
| 新增 | [mesh_volume.hpp](../SU2_CFD/src/drivers/mesh_volume.hpp)、[mesh_volume.cpp](../SU2_CFD/src/drivers/mesh_volume.cpp)、[mesh_volume.cu](../SU2_CFD/src/drivers/mesh_volume.cu) | 控制体视图、主机缓冲及边界处理、设备中心和边点计算 |

### 7.3 ADT 和 cuBQL

| 状态 | 文件 | 修改职责 |
|---|---|---|
| 新增 | [triangle_distance.hpp](../Common/include/adt/triangle_distance.hpp) | 共享叉积和 Gram 投影实现 |
| 修改 | [CADTElemClass.cpp](../Common/src/adt/CADTElemClass.cpp) | 接入共享三角形投影，处理零长边和最近面来源 |
| 修改 | [CGeometry.hpp](../Common/include/geometry/CGeometry.hpp)、[CGeometry.cpp](../Common/src/geometry/CGeometry.cpp) | 持有设备壁面计划，协调 MPI 模式并选择 ADT、CUBQL 或 VERIFY |
| 新增 | [wall_types.hpp](../Common/src/geometry/wall_types.hpp) | 面片、命中结果、设备壁面计划和回调接口 |
| 新增 | [wall_host.cpp](../Common/src/geometry/wall_host.cpp) | 提取壁面、汇总坐标与连接、修正跨进程点号、生成计划或严格核验 |
| 新增 | [wall_distance.hpp](../Common/src/geometry/wall_distance.hpp) | 面包围盒、线段、三角形与双线性四边形精确距离计算 |
| 新增 | [wall_search.hpp](../Common/src/geometry/wall_search.hpp) | 保守 BVH 遍历、候选距离和等距选择 |
| 新增 | [wall_query.cu](../Common/src/geometry/wall_query.cu) | 设备 AABB、建树与深度检查、常驻和验证两种查询路径 |
| 新增 | [wall_timing.cuh](../Common/src/geometry/wall_timing.cuh) | 用同一 CUDA 流的事件记录设备各阶段耗时 |

### 7.4 设备求解器和主机初始化

| 状态 | 文件 | 修改职责 |
|---|---|---|
| 修改 | [CEulerGPU.hpp](../SU2_CFD/include/solvers/CEulerGPU.hpp) | 传递壁面计划、壁面输出槽位及 Y+ 设备处理接口 |
| 修改 | [CEulerGPU.cpp](../SU2_CFD/src/solvers/CEulerGPU.cpp) | 主机打包时跳过不存在的壁距和 SST 字段，组织壁面输出与计时 |
| 修改 | [CEulerGPU.cu](../SU2_CFD/src/solvers/CEulerGPU.cu) | 按最终点序申请和填充距离，计算第一层高度、混合函数及 Y+ |
| 修改 | [su2_partition.cuh](../SU2_CFD/src/solvers/su2_partition.cuh) | 向分区传递计划与坐标，允许主机数组为空，按所有权更新 Y+ |
| 新增 | [resident_init.hpp](../SU2_CFD/include/solvers/resident_init.hpp) | 集中判断 SST 精简初始化的适用条件 |
| 修改 | [CSolverFactory.cpp](../SU2_CFD/src/solvers/CSolverFactory.cpp) | 在允许的配置中跳过重复主机流场预处理 |
| 修改 | [CFVMFlowSolverBase.hpp](../SU2_CFD/include/solvers/CFVMFlowSolverBase.hpp)、[CFVMFlowSolverBase.inl](../SU2_CFD/include/solvers/CFVMFlowSolverBase.inl) | 给流动分配接口加入精简选项，减少线性工作区和着色开销 |
| 修改 | [CScalarSolver.inl](../SU2_CFD/include/solvers/CScalarSolver.inl) | 按启动条件控制标量求解器的边着色 |
| 修改 | [CEulerSolver.cpp](../SU2_CFD/src/solvers/CEulerSolver.cpp) | 向流动基础分配和 NS 节点变量传递精简状态 |
| 修改 | [CNSSolver.cpp](../SU2_CFD/src/solvers/CNSSolver.cpp) | 常驻壁距时由设备计算 Roe 耗散传感器 |
| 修改 | [CTurbSASolver.cpp](../SU2_CFD/src/solvers/CTurbSASolver.cpp) | 将壁距访问限定在需要粗糙度修正的分支 |
| 修改 | [CTurbSSTSolver.cpp](../SU2_CFD/src/solvers/CTurbSSTSolver.cpp) | 保留原归约选择，精简 SST 线性及节点工作区，协调主机后处理 |

### 7.5 节点变量

| 状态 | 文件 | 修改职责 |
|---|---|---|
| 修改 | [CVariable.hpp](../SU2_CFD/include/variables/CVariable.hpp)、[CVariable.cpp](../SU2_CFD/src/variables/CVariable.cpp) | 当后续构造会写满解和旧解时，避免预先整块清零 |
| 修改 | [CFlowVariable.hpp](../SU2_CFD/include/variables/CFlowVariable.hpp)、[CFlowVariable.cpp](../SU2_CFD/src/variables/CFlowVariable.cpp) | 保留原始变量、输出梯度与必要限制器，精简流动重构工作区 |
| 修改 | [CEulerVariable.hpp](../SU2_CFD/include/variables/CEulerVariable.hpp)、[CEulerVariable.cpp](../SU2_CFD/src/variables/CEulerVariable.cpp) | 传递精简选项，初始化守恒变量及旧解 |
| 修改 | [CNSVariable.hpp](../SU2_CFD/include/variables/CNSVariable.hpp)、[CNSVariable.cpp](../SU2_CFD/src/variables/CNSVariable.cpp) | 按后处理需求保留涡量、应变率、壁面剪应力和耗散字段 |
| 修改 | [CScalarVariable.hpp](../SU2_CFD/include/variables/CScalarVariable.hpp)、[CScalarVariable.cpp](../SU2_CFD/src/variables/CScalarVariable.cpp) | 保留输出限制器、局部 CFL 和时间步，省去设备已有的重构数组 |
| 修改 | [CTurbVariable.hpp](../SU2_CFD/include/variables/CTurbVariable.hpp)、[CTurbVariable.cpp](../SU2_CFD/src/variables/CTurbVariable.cpp) | 传递精简状态，跳过无关的湍流辅助存储 |
| 修改 | [CTurbSSTVariable.hpp](../SU2_CFD/include/variables/CTurbSSTVariable.hpp)、[CTurbSSTVariable.cpp](../SU2_CFD/src/variables/CTurbSSTVariable.cpp) | 初始化 k、ω 和涡黏度，省去主机端 SST 工作数组 |

### 7.6 测试与回归

| 状态 | 文件 | 修改职责 |
|---|---|---|
| 新增 | [su2b_mesh_regression.py](../TestCases/su2b_mesh_regression.py) | SU2B 与 ASCII 的 CPU、MPI 和单卡重启文件对照，检查内存池是否按条件启用 |
| 新增 | [CADT_triangle_test.cpp](../UnitTests/Common/geometry/CADT_triangle_test.cpp) | CPU ADT 投影、极扁面和退化输入测试 |
| 新增 | [cuda_mesh_faces_test.cu](../TestCases/cuda_mesh_faces_test.cu) | 独立验证面匹配及异常面处理 |
| 新增 | [cuda_mesh_points_test.cu](../TestCases/cuda_mesh_points_test.cu) | 独立验证设备点 CSR |
| 新增 | [cuda_mesh_regression.py](../TestCases/cuda_mesh_regression.py) | 验证网格开关组合及 CPU、GPU 两种 CSR 路径 |
| 新增 | [cubql_wall_cpu_query.cpp](../TestCases/cubql_wall_cpu_query.cpp) | 提供离线测试的 CPU 建树及查询后端，不编入生产求解器 |
| 新增 | [cubql_wall_cpu_test.cpp](../TestCases/cubql_wall_cpu_test.cpp) | 验证面距离和 CPU 遍历回调 |
| 新增 | [cubql_wall_gpu_test.cu](../TestCases/cubql_wall_gpu_test.cu) | 使用生产设备查询实现检查 AABB、面投影与混合查询 |
| 新增 | [cubql_wall_mpi_test.cpp](../TestCases/cubql_wall_mpi_test.cpp) | 检查跨进程复制、来源标识、空分区与一致失败处理 |
| 新增 | [cubql_wall_offline.py](../TestCases/cubql_wall_offline.py) | 复用 CPU MPI 构建参数，编译并运行离线回归 |
| 新增 | [cuda_sst_startup.py](../TestCases/cuda_sst_startup.py) | 对比 ADT 和常驻 SST 的冷启动、重启历史及场输出 |
