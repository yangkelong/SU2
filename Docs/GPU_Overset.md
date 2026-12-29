# GPU 静态重叠网格与 W2 验证

2026-12-27　`gpu-oset` 以 `feature/gpu` 的 `55f6c8cd5b` 为基线，包含当时 GPU 工作树中的网格、壁距和求解器初始化修改。静态嵌套模块来自 `feature/chimera` 的 `1248427dc7`、`78c1a9206a`。单位体积残差沿用 GPU 分支的实现，改为只统计活动点。CPU 对照使用原生 Chimera 求解器。

## 范围

| 功能 | 状态 | 范围 |
|---|---|---|
| 静态节点型 DCI | ✅ | 单 SU2 区内多个拓扑断开的网格。CPU 读文件或执行已有自动装配，GPU 常驻插值 |
| 物理模型 | ✅ | 二维圆柱已验证可压缩 Euler、Navier–Stokes、SA、SST。三维 W2 已验证 RANS-SA |
| 隐式求解 | ✅ | 圆柱 SST 实测 Jacobi、块 ILU(0)、多色、分层、Line、Jacobi 近似、RAS 五种 LU-SGS 和 AmgX AMG |
| 输出 | ✅ | SOLVE 点 RMS、首步相对单位体积 RMS、MIXSUR 载荷、重启动和可选 Tecplot 双文件 |
| 分区与通信 | ⚠️ | 已实现单进程多卡与 MPI 一进程一卡。已在单卡上验证 MPI 协议，多块物理卡的 P2P、NCCL 和性能待测 |
| 动网格、非定常、多区、周期、多重网格 | ❌ | 当前重叠网格入口限定固定网格、稳态、直接计算、单区、MGLEVEL=0 |
| GPU 自动挖洞和供体搜索、跨网格保守通量修正 | ❌ | 初始化阶段保留 CPU 组装。节点插值不保证全局守恒 |

完整文件语法、标记、供体限制和 SST 壁面处理见 [静态嵌套说明](StaticOverset.md)。采用原始全局节点编号。格心连接文件需要先转换为节点 DCI。

## P0　单卡

1. `CStaticOverset` 校验拓扑、权重和供体资格，使用 SU2 的全局到本地映射。MUSCL 和黏性离散检查洞边两层受体。W2 直接读 `wing.dci`，省去重新挖洞或搜寻供体。
2. `CEulerGPU.cpp` 将点类别、受体行、供体下标及双精度权重一次打包为 CSR。计算点 SOLVE 正常更新，HOLE 冻结，FRINGE 从供体获得值。受约束行不参与残差统计。隐式系统对约束增量使用单位行和零右端，预条件器与 AmgX 使用相同约束。
3. `su2_overset.cuh` 在流动和湍流更新后分别执行读取与提交。读取时 SOLVE 已更新，供体中的受体仍为上一份快照。全部行求和完成才允许回写。这样可保留 `SU2_DCI_LAGGED 1` 的受体链和负权重。SST 壁面受体使用接收网格的近壁条件。普通输出只刷新分区副本，避免把同一快照再次插值。
4. `OVERSET_DCI_VERIFY=YES` 用独立测试场比对主机和设备插值。验算过程不更新物理解。常规迭代无需把全场拷回 CPU 做插值。文件输出、监控和初始化仍有主机参与。
5. `OVERSET_MIXSUR_FILENAME` 提供有效面积及力矩权重。专用 `OVERSET_TECPLOT=YES` 需外部 TecIO，写出 `volume.plt`、`wall.plt`。MIXSUR 载荷与 PLT 输出可独立开启。

## P1　分区

供体交换与物理邻点、Krylov 向量交换分开。按目的分区对供体去重，保留每个受体的原始求和顺序。先打包远程供体，同时计算纯本地受体，再计算远程依赖行，统一提交并刷新物理邻点。跨区流场耦合由外层求解保留，ILU(0) 只分解本分区拥有的块。

| 环境变量 | 作用 |
|---|---|
| `SU2_CUDA_PARTITION=GRAPH` 或 `LINEAR` | 单进程多卡。图分区考虑物理边、去重后的远程供体和 SOLVE 负载 |
| `SU2_OVERSET_PARTITION=MESH` 或 `DCI` | MPI 下默认 MESH。显式 DCI 可选择把双向供受体边、SOLVE 负载约束交给 ParMETIS。自动组装仍使用物理网格图 |
| `SU2_CUDA_COMM=HOST`、`MPI_DIRECT` 或 `NCCL` | 主机中转、CUDA-aware MPI 或 NCCL。各进程使用相同后端，设备绑定要求见 [GPU 构建说明](GPU.md) |

W2 单独用 4 个 CPU MPI 进程各推进一步。MESH 到 DCI 的跨进程插值项从 1,460,681 降至 19,051，减少 98.7%。物理网格的额外副本由 39,738 增至 119,565。两次 DCI 核验最大误差均为 8.88e−16。远程项数未扣除重复供体，不能据此推算通信字节数或多卡加速比。保留 MESH 为默认值。

## W2 复现与计时

将 [w2.cfg](../TestCases/overset/w2/w2.cfg) 复制到独立目录，与 `grid.su2`、`wing.dci`、`wall.mixsur` 放在一起。测试使用 DPW-3 W2 粗网格，1,375,368 个单元、1,440,357 个点，其中 SOLVE 1,125,879、FRINGE 280,456、HOLE 34,022。模板从均匀来流启动。重启组另将同一份 muscl06 存档作为 `input.dat`，设置 `RESTART_SOL=YES`、`SOLUTION_FILENAME=input` 和 `DISCARD_INFILES=YES`。更换预条件器只需设置 `LINEAR_SOLVER_PREC=JACOBI`。

计时组使用同一可执行文件。CPU 设置 `ENABLE_CUDA=NO` 和 `CUDA_FLOW=NO`，每个物理核一个 MPI 进程，共 32 个。单卡运行前以物理 UUID 限定可见设备，再设置 `SU2_CUDA_GPUS=1`，以 `SU2_CFD -t 8 w2.cfg` 运行。原版 Chimera CPU 另作数值基准，其历史中没有 `FLOW_ITER_TIME`。各组独立目录，100 步固定 CFL 1.5，Roe、二阶 MUSCL、WLS、SA 一阶、FGMRES 最多 5 步，线性容差 0.05。只累加 100 行 `FlowIterTime(s)`，含首步，排除初始化、监控、输出。GPU 5 为非独占 RTX 6000D，每组一次。

| 工况 | 32 核 CPU | GPU 5 | 加速比 | 第 100 步壁面 Cp RMS 差 | 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| 来流 ILU(0) | 36.227 s | 5.470 s | 6.62× | 5.456e−3 | 0.1201 |
| 来流 Jacobi | 32.802 s | 4.650 s | 7.05× | 5.438e−14 | 2.222e−12 |
| 重启 ILU(0) | 33.683 s | 5.423 s | 6.21× | 6.236e−7 | 2.263e−5 |

首步重启从快照独立重算全部受体和六个分量，GPU 最大归一误差 4.35e−16，孔点零变化。Jacobi 两端每步线性迭代次数相同，100 步最大升阻力系数差分别为 2.00e−15、9.99e−15。ILU(0) 的分区及排序不同，来流组平均流动内迭代为 CPU 1.63、GPU 2.00。第 100 步的最大 Cp 偏差在前缘附近的 SOLVE 点 3902。来流组远未收敛，不能将这个偏差当作收敛解误差。建议先用 Jacobi 核验离散和插值，再比较各预条件器达到同一残差所需的迭代时间。

## 回归测试

在源代码目录设置 `SOLVER` 为所用可执行文件绝对路径。单卡测试继承调用者限定的 `CUDA_VISIBLE_DEVICES`。未构建 AmgX 时省略 `--amgx`。

```bash
python3 TestCases/cuda_overset_regression.py --solver "$SOLVER" --out /tmp/overset-regression --amgx
python3 TestCases/overset/cylinder/verify_volume_residual.py "$SOLVER" --gpu
g++ -std=c++17 -O2 TestCases/cuda_overset_partition_test.cpp -o /tmp/overset-partition
/tmp/overset-partition
```

- `cuda_overset_rows_test.cu` 检查二维和三维的流动、SA、SST、预条件器及 AmgX 矩阵行。独立使用 nvcc 和对应目标架构编译。
- `cuda_overset_mpi_test.cu` 需链接启用 MPI 的 `CEulerGPU.cu.o` 及同一组依赖。专用测试允许 2 或 3 个进程共享同一物理卡。HOST 和 MPI_DIRECT 分别完成 4 轮 SA、SST 交换，最大误差为零。生产求解器仍按一进程一卡分配。
- `verify_volume_residual.py` 从重启文件重算 SOLVE 点的控制面积、RMS 和首步相对单位体积 RMS。CPU 保留原始逐位检查。GPU 用数值容差并以 0.5° 避开正对网格节点的驻点。零攻角圆柱 SA 复核时，开关该监控量两次运行的归一化解和残差差异小于 7e−14，Buffet 指标差约 0.0123。该指标含剪切方向归一化，驻点附近需单独核验。零攻角 SA 的相对单位体积残差独立回算误差小于 3e−14。
