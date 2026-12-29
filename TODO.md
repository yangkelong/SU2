# SU2 GPU 开发与 CPU 初始化优化待办

分支 `feature/gpu` · 更新于 2026-12-23

第 1、2 节记录 GPU 功能计划，第 3 节记录可供 CPU 主线复用的初始化优化。壁距新方案已在隔离原型中测试，正式分支仍使用现有后端。下文新增的配置名为提案，当前可用选项见 [GPU 使用说明](Docs/GPU.md)。

## 1. GPU 壁面距离

### P0 · 全四边形黏性壁面

- [ ] 为 `SU2_CUDA_WALL_DISTANCE` 增加 `AFTER`、`FUSE` 和 `DotVec` 三种可选方案，保留原有 `CUBQL`、`ADT` 和 `VERIFY` 路径供对照。
- [ ] 只检查参与壁距计算的黏性壁面。所有这类面均为四边形时可启用新方案，不限制体单元类型。显式选择新方案遇到不支持的壁面时，报告原因，避免静默回退或重新构建 CPU ADT。
- [ ] 通过 [DeviceWall](Common/src/geometry/wall_types.hpp) 接入常驻求解器。临时 Morton 排序后按原 RCM 点号回写距离，正常模式不全量回传距离或最近面编号。

| 方案 | 遍历及筛选方式 |
|---|---|
| `DotVec` | 向量化加载四边形顶点，采用保守 FP32 粗筛及 FP64 复核 |
| `FUSE` | 沿用 DotVec 筛选，将树遍历和候选面处理合并到同一循环，对应实验版 Fused |
| `AFTER` | 沿用 FUSE，将当前节点与跳过其子树的后继节点配对加载 |

三种方案共用 BVH2 面心预查询、WBVH8 壁面树、任务压紧、Chen 判定和 FP64 双线性曲面求距。保留四边形几何，不拆成三角形。

#### AFTER 线程块参数

- [ ] 提供运行时参数 `SU2_CUDA_WALL_BLOCK_THREADS`，控制 AFTER 遍历内核每个线程块的线程数。**默认 256，允许自定义为 32 的正整数倍**，且不得超过当前设备和内核允许的上限。
- [ ] 将实验版 After192、After256 统一为 `AFTER` 的参数组合。用户无需重新编译，也可选择 128、160、224 等其他合法值。该参数不修改其他求解内核的线程块大小。
- [ ] 启动时记录实际方案与线程数。未设置时使用 256，显式传入非整数、非正数、非 32 倍数或超限值时，报错并指出合法范围。
- [ ] 回归覆盖默认值、192、256、其他合法值、非法值及节点数不能整除线程块大小的情况。比较各线程数和三种方案的全场距离及耗时。

拟议用法（尚未实现）

```bash
export SU2_CUDA_WALL_DISTANCE=AFTER
export SU2_CUDA_WALL_BLOCK_THREADS=192  # 省略此项时使用 256
```

### P0 · 数值一致性与显存

- [ ] CPU ADT 增加与 GPU 一致的 FP64 双线性四边形求距，比较面内驻点与四条边的最近距离，保留 [原 CPU 算法](Common/src/adt/CADTElemClass.cpp) 供对照。
- [ ] 统一 CPU 和 GPU 的 VERIFY 距离容差与等距面选择规则。保留重排前的面编号，核对 Rank、Zone、Marker 和 Element，分别统计距离超差和面归属差异。
- [ ] 根据网格规模及可用显存动态分配候选队列。优先一次性查询全部节点，必要时分批并复用已建好的树。队列溢出时扩容或重新处理受影响节点，禁止截断候选。
- [ ] 用 CRM-HL3 粗网格复测。分别记录纯查询、含建树与回写的完整调用、求解器启动耗时、峰值显存及相对两种 CPU 算法的误差。复核原型发现的 1,687 个超差节点。

### P1 · 并行与多区域

- [ ] 支持 MPI 一进程一卡、单进程多卡和多区域距离合并。覆盖空分区、跨区等距面及各 Rank 的后端选择一致性。
- [ ] 完成更多全四边形壁面的算例回归，验证队列容量、跨分区一致性及长期收敛。

### 后续 · 其他壁面类型

- [ ] 支持纯三角形壁面。
- [ ] 支持三角形与四边形混合壁面。

## 2. GPU DDES 支持

- [ ] **P2 · 延迟分离涡模拟（DDES）**。以现有 [CPU SA_DDES 实现](SU2_CFD/src/solvers/CTurbSASolver.cpp) 为首个对照，在 `CUDA_FLOW` 中支持 `HYBRID_RANSLES= SA_DDES`。
- [ ] 在 GPU 上计算网格滤波宽度、边界层屏蔽函数、DDES 长度尺度和 LES 传感器，接入 SA 输运方程。复用已有壁距数组，保持与壁距后端选择相互独立。
- [ ] 对照 CPU 核验附着边界层和分离区的屏蔽函数、长度尺度及 SA 源项。用同初场、相同物理时间步和内迭代设置比较非定常载荷与统计量，并验证单卡和多卡一致性。
- [ ] 验证通过后更新 [GPU 功能覆盖表](Docs/GPU_Coverage.md) 和使用说明。DES、IDDES 等其他模型分别跟踪。

## 3. CPU 主线 · 初始化阶段的数组分配与写入

本地 CPU 主线为 `master`（核对基线 `6c0e5c5c72`）。以下复选框跟踪 **CPU 主线** 的移植与验证进度。`feature/gpu` 工作树已有的实现见 [初始化修改说明](Docs/GPU_网格与求解器初始化修改说明.md) 第 2、4、6 节。

### P0 · 减少大数组重复写入

- [ ] **初场与旧解一次写入**。参考 [CVariable](SU2_CFD/src/variables/CVariable.cpp)、[CEulerVariable](SU2_CFD/src/variables/CEulerVariable.cpp) 和 [CTurbSSTVariable](SU2_CFD/src/variables/CTurbSSTVariable.cpp) 的常驻路径。仅当派生类构造时完整写入所有点及分量，才省去基类对 `Solution`、`Solution_Old` 的预清零。核对分区幽灵点、旧解恢复和重启读取。
- [ ] **按点并行初始化**。沿用已有 OpenMP 静态分段方式，合并原始变量、限制器、局部 CFL、时间步、涡量及 SST 初值的首次写入。保留各字段的指定初值，例如 `Tau_Wall = -1`。小网格保留串行路径。
- [ ] **梯度与最小二乘矩阵**。检查 [CFlowVariable](SU2_CFD/src/variables/CFlowVariable.cpp) 的 `Gradient_Primitive`、`Gradient_Aux`、`Rmatrix`。[三维容器](Common/include/containers/container_decorators.hpp) 按节点分行，将变量和方向合并为列索引，底层使用一块连续内存。优先并行填充，只有首次读取前必然写满的数组才可免清零。累加型梯度仍需在累加前置零。

CRM-HL3 粗网格的 `Gradient_Primitive` 含 7,795,323 × 5 × 3 个 FP64 值，约 **892 MiB**。此前常驻 SST 路径单次插桩中，申请及初始化耗时 **0.422 s**，已包含在流动节点变量的 **0.499 s** 内。此项仍待优化，两项时间不能相加。

### P1 · 减少网格分配、整表复制和闲置工作区

- [ ] **六面体分块分配**。参考 [CPooledHexahedron](Common/include/geometry/primal_grid/CHexahedron.hpp) 与 [几何载入](Common/src/geometry/CPhysicalGeometry.cpp)。将单元对象、8 个节点号和 6 个邻居号放在一起。已有单进程有序纯六面体 SU2B 快速路径每块最多 16,384 个单元，CRM-HL3 的 7,715,119 个六面体共用 471 块。移植时核对所有权、析构、编号映射和混合网格的普通路径。
- [ ] **网格读入与邻接表复用**。核对 [SU2B 读取器](Common/src/geometry/meshreader/CSU2BinaryMeshReaderBase.cpp) 预分配最终连接表、分块直接写入的改动。评估单进程直接接管读入对象，RCM 后按新旧点号映射复用 [点到单元和点到点 CSR 表](Common/src/geometry/dual_grid/CPoint.cpp)，保持点号、邻接顺序和边编号一致。
- [ ] **按需分配求解器工作区**。逐项核对 [流动线性向量](SU2_CFD/include/solvers/CFVMFlowSolverBase.inl)、截断误差、重构极值、SST 梯度和混合函数的读写位置。仅在当前 CPU 算法确实不用时省去分配。GPU 常驻路径由设备承担的线性求解、边着色相关装配及 SST 预处理，CPU 仍需完成。

### P2 · 排查嵌套循环内的动态分配

- [ ] [叶轮机械 SetTurboVertex](Common/src/geometry/CPhysicalGeometry.cpp) 在标记、展向截面、顶点循环中逐顶点分配 `unitnormal`。评估用截面偏移和连续的法向量数组替代多层指针。
- [ ] [谐波平衡 StabilizeHarmonicBalance](SU2_CFD/src/drivers/CDriver.cpp) 在网格层、节点、矩阵行循环中分配临时矩阵 `temp`。评估移出节点循环并复用连续缓冲区。这两处循环均不参与定常 CRM-HL3 初始化。

### CPU 验收

- [ ] 用同一网格、编译配置、线程绑定与初场对照原版 CPU，分别记录分配次数、首写及构造用时、启动至首步时间和峰值 RSS。用 1、8、32 线程区分串行与并行收益，另测 MPI 分区。GPU 分支历史数据仅供定位开销。
- [ ] 核对 RCM 编号、邻接表、初场和旧解，比较同一步的残差、CL、CD 及重启文件。覆盖冷启动与重启、Green–Gauss 与最小二乘、定常与非定常。专项循环分别用叶轮机械和谐波平衡算例验证。
