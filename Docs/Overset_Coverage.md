# SU2 重叠网格功能覆盖与限制

**核对日期** 2026-12-17 · **分支** `feature/chimera` · **基线** `6c0e5c5c72` · **版本** SU2 8.6.0

本文说明当前工作树中 `SU2_CFD` 的静态嵌套网格路径。基线提交本身不包含这些扩展。[使用说明](StaticOverset.md)提供圆柱算例及 DCI 文件示例。启用 `MARKER_OVERSET` 或提供 `OVERSET_DCI_FILENAME` 即进入该路径。

**选型要点**　二维或三维，单 SU2 区、单网格层，固定网格，稳态可压缩有限体积法。复杂翼身构型建议先准备节点 DCI 和有效壁面几何。给定 `OVERSET_MIXSUR_FILENAME` 后，监控升阻力和力矩在求解器内逐步去重。`OVERSET_TECPLOT= YES` 独立控制最后一步的体、面双文件输出。

| 状态 | 含义 |
| --- | --- |
| ✅ 支持 | 已实现并有相应算例或回归记录，仍需满足本节条件 |
| ⚠️ 受限 | 部分组合可用，或仅在小网格短算中检查过 |
| ❌ 未支持 | 当前重叠网格路径不提供该能力 |
| ❓ 未验证 | 尚缺对应数值验证，不能据此推断能否运行 |
| — 不适用 | 该模型无需此项 |

- **物理与离散**　[1. 物理模型](#1-物理模型) · [2. 空间离散](#2-空间离散) · [3. 梯度与限制器](#3-梯度与限制器) · [4. 对流通量](#4-对流通量) · [5. 时间与线性求解](#5-时间与线性求解)
- **边界与装配**　[6. 边界条件](#6-边界条件) · [7. 网格与自动组装](#7-网格与自动组装) · [8. 外部插值算子](#8-外部插值算子) · [9. 并行与重启](#9-并行与重启)
- **求解器内的载荷及输出**　[10. 三个配置项](#10-三个配置项) · [11. 去重积分](#11-去重积分) · [12. 几何文件](#12-几何文件) · [13. Tecplot 双文件](#13-tecplot-双文件)
- **证据与局限**　[14. 数值回归](#14-数值回归) · [15. 复现方法](#15-复现方法) · [16. 使用限制](#16-使用限制)

## 1. 物理模型

| 方程 | 状态 | 已验证范围与约束 |
| --- | :---: | --- |
| Euler | ✅ | 可压缩无黏，二维圆柱、三维嵌套箱 |
| Navier–Stokes 层流 | ✅ | `NAVIER_STOKES`，外部 DCI 和黏性短算 |
| RANS-SA | ✅ | SA-noft2，W1、W2、WB 的主计算路径 |
| SA 变体 | ⚠️ | WITHFT2、NEGATIVE 与 WITHFT2 联用、EDWARDS、QCR2000、ROTATION、COMPRESSIBILITY 分别做过短测 |
| RANS-SST | ⚠️ | [SST 圆柱](../TestCases/overset/cylinder/sst.cfg)，V2003m，光滑解析壁面。禁用壁面函数、粗糙壁面和 DIMENSIONLESS_LIMIT |
| 不可压缩、NEMO、组分、辐射、LM 转捩 | ❌ | 当前入口限定可压缩 Euler、NS、SA 或 SST，无额外输运方程 |
| 离散或连续伴随、多区耦合、动态变形 | ❌ | 仅直接求解、单区、固定网格 |
| 其他物性、其他 SST 修正及混合湍流闭合 | ❓ | 三个 DPW 复核算例均用 STANDARD_AIR 和 Sutherland 黏度 |

SST 的非壁面受体对 k、ω 进行插值并按模型上下限裁剪。滞后模式的绝热壁面受体继续使用本地 SST 壁面条件，流场守恒量按 DCI 更新。详见 [SST 处理](StaticOverset.md#sst-komega) 与 [实现](../SU2_CFD/src/solvers/CStaticOverset.cpp)。本次工程载荷对照使用 SA。

`SU2_DCI_LAGGED` 的 SST 壁面 ω 采用局部最短正离壁边长。初始化时按全局点号同步黏性壁面标志，与绝热壁面供体资格分开记录。每个进程用同步标志排除位于壁面上的邻点，包括本地没有对应壁面的 halo 节点。间距按壁面顶点缓存，没有合适邻边时沿用 SU2 原生间距。体网格壁距、普通网格及严格 DCI 的处理保持不变。

滞后模式下，光滑绝热壁面受体及其 MPI 副本取近壁极限 F1=1，保留本地 k=0 和壁面 ω。重启时先提供壁面标记，在读取快照和更新分区副本期间暂停滞后插值。SA 和 SST 开启 `TURB_FIXED_VALUES` 后，只固定指定区域内的计算点，受体与洞点保持各自的更新规则。

## 2. 空间离散

| 方法 | 流场 | 湍流方程 | 说明 |
| --- | :---: | :---: | --- |
| 节点中心有限体积、迎风一阶 | ✅ | ✅ | 流场交换密度、动量和总能量密度。湍流采用 SCALAR_UPWIND |
| 二阶 MUSCL | ✅ | ❌ | `MUSCL_FLOW= YES`，`MUSCL_TURB= NO`。受体在本网格重构梯度与限制器 |
| JST、LAX 等中心格式 | ❌ | — | [配置检查](../Common/src/CConfig.cpp)要求迎风通量 |
| 高阶 DG、格心 DCI 直接输入 | ❌ | ❌ | 掩码、供体、受体全部按全局节点编号 |

计算点不能与洞点共享边。黏性计算、流场 MUSCL 和一阶 MSW 要求最短边路径至少为 `SOLVE → FRINGE → FRINGE → HOLE`，防止受体的梯度、限制器或压力传感器采到洞值。一阶无黏 Roe 允许一层受体。网格内部的重构阶数与跨网格插值精度需要分别检查。

## 3. 梯度与限制器

| 设置 | 状态 | 条件 |
| --- | :---: | --- |
| GREEN_GAUSS、WEIGHTED_LEAST_SQUARES | ✅ | 可分别给 `NUM_METHOD_GRAD` 和 `NUM_METHOD_GRAD_RECON` 设置 |
| LEAST_SQUARES | ❓ | 暂无独立的嵌套网格回归 |
| VENKATAKRISHNAN | ✅ | DPW 用系数 0.05，MUSCL_KAPPA_FLOW 为 0 |
| BARTH_JESPERSEN、NISHIKAWA_R3/R4/R5、VAN_ALBADA_EDGE | ⚠️ | 两进程外部 DCI 短算通过 |
| NONE | ⚠️ | 小网格短算通过。WB 曾在 CFL 30 下发散 |
| VENKATAKRISHNAN_WANG | ❌ | 全局极值会包含冻结洞点，二阶路径拒绝该组合 |

## 4. 对流通量

| 格式 | 一阶 | 流场 MUSCL | 验证范围 |
| --- | :---: | :---: | --- |
| ROE | ✅ | ✅ | DPW 三个算例使用标准 Roe |
| HLLC、AUSM、AUSMPLUSUP、AUSMPLUSUP2 | ❓ | ⚠️ | 二维 SA 两进程短算 |
| SLAU、SLAU2、L2ROE、LMROE、TURKEL_PREC | ❓ | ⚠️ | 分别短测，未验证不同马赫数范围下的工程精度 |
| MSW | ⚠️ | ❌ | 一阶需两层受体，单层及二阶在启动时拒绝 |
| `ROE_LOW_DISSIPATION` 非 NONE | ❓ | ❌ | 二阶模式禁止低耗散传感器 |

## 5. 时间与线性求解

| 功能 | 状态 | 限制 |
| --- | :---: | --- |
| 稳态显式、隐式 Euler | ✅ | 流场与湍流变量分别更新，随后按同一套连接插值 |
| 显式 RK、Classical RK4 | ⚠️ | 流场小网格短测，`TIME_DISCRE_TURB` 取 EULER_EXPLICIT |
| FGMRES，ILU、LU_SGS、JACOBI | ✅ | 已有算例或回归。跨网格供体不进入隐式 Jacobian |
| 多重网格、Newton–Krylov | ❌ | `MGLEVEL= 0`，`NEWTON_KRYLOV= NO` |
| 物理非定常、双时间步、运动网格 | ❌ | 稳态伪时间推进不包含动态重建连接 |

## 6. 边界条件

| 边界 | 状态 | 说明 |
| --- | :---: | --- |
| `MARKER_OVERSET` | ✅ | 人工边界。所有点必须属于 FRINGE 或 HOLE |
| 远场、对称面、Euler 滑移壁、绝热无滑移壁 | ✅ | 圆柱及 DPW 半模验证 |
| 非零热流、等温、对流换热壁 | ⚠️ | 仅普通物理壁面短测。此类壁面节点不能作为受体 |
| 总温总压入口、静压出口、超声速入口和出口 | ⚠️ | 小网格短测，入口与出口不属于 MIXSUR 物面 |
| 绝热无滑移壁面与人工边界相交 | ⚠️ | 仅黏性 `SU2_DCI_LAGGED`，供体必须为活动零热流壁面节点，权重非负 |
| 固壁洞点、周期边界 | ❌ | 启动时拒绝 |
| 黎曼及专用透平边界 | ❓ | 暂无对应嵌套网格回归 |

## 7. 网格与自动组装

- [内置组装](../SU2_CFD/src/solvers/CStaticOversetAssembly.cpp)支持一个背景组件和多个彼此分离的贴体组件。各组件使用独立全局点号。背景有物理外边界，贴体人工边界标为 `MARKER_OVERSET`。
- ADT 搜索包含受体的供体单元，按单元形函数插值。背景从物理外边界做连通搜索。对称端面不作为搜索起点。覆盖前缘须闭合且有足够的重叠厚度，狭窄区域需要另查掩码。
- 已测三角形、四边形、四面体、棱柱、六面体和部分混合网格。金字塔体数据可按退化砖输出，供体定位精度未单独验证。自动组装缺少相交前景组件间的优先级规则。
- 对接块共用完整面时可归入同一输出区。非共形接口只靠坐标重合或插值关系不能合区。

## 8. 外部插值算子

| 功能 | 状态 | 说明 |
| --- | :---: | --- |
| `SU2_DCI 1` | ✅ | 仅活动节点可供值。非负权重，和为 1 |
| `SU2_DCI_LAGGED 1` | ✅ | 可包含负权和受体供体。每次交换统一读取快照后再写回，环状依赖每次推进一轮 |
| 单供体、四点、八点、九点 | ✅ | 外部行长度可变，27 点尚未单独验证 |
| 原始 PEGASUS XINTOUT | ⚠️ | 转为 SU2 全局点号 DCI 后装入。读取文件时跳过几何搜索 |
| 格心 `chimera.dat`、Fluent 格心连接 | ❌ | 不可直接作为节点算子 |

权重和容差为 10⁻¹²。重复编号、洞供体、非有限权重及空模板会报错。读取器不证明供体几何包含受体，插值也未实施跨网格通量守恒修正。[文件格式及回放方法](StaticOverset.md#export-and-replay)

## 9. 并行与重启

| 功能 | 状态 | 说明 |
| --- | :---: | --- |
| CPU 串行、MPI、换分区重启 | ✅ | 使用全局点号重建归属，远程请求去重。允许改变核数，网格及编号必须保持一致 |
| 非均匀测试场自检 | ✅ | `OVERSET_DCI_VERIFY= YES`，调用实际供体交换例程 |
| 隐式受体行、洞点屏蔽 | ✅ | 约束行增量为零，残差范数仅计计算点。洞点保留在文件拓扑里 |
| [单位体积相对残差](ResidualPerVolume.md) | ✅ | `HISTORY_OUTPUT` 加入 `RMS_RES_PER_VOLUME`。各方程只统计 SOLVE 节点，以本次启动首步为参考。重启后重新取基准 |
| 全分布式网格组装、GPU 驻留嵌套 | ❌ | 初始化复制几何或算子，输出时主进程汇总。大网格先估算内存 |

重启保留滞后模式的受体值。换核数时，隐式迭代的预条件和求解误差可能随分区变化，不能把整个流场的变化直接归因于插值。

## 10. 三个配置项

在已有静态嵌套算例中加入以下选项。普通 SU2 输出仍按 `OUTPUT_FILES` 控制。

```ini
OVERSET_MIXSUR_FILENAME= wall.mixsur
OVERSET_TECPLOT= YES
OVERSET_TECPLOT_DIR= final
```

| 选项 | 默认值 | 行为 |
| --- | --- | --- |
| `OVERSET_MIXSUR_FILENAME` | `NONE` | 选择去重物面几何。给出后即改变该算例壁面力与力矩积分，关闭 PLT 也生效 |
| `OVERSET_TECPLOT` | `NO` | 需要链接官方 TecIO 动态库。达到迭代上限或提前退出稳态循环时，从内存写出双文件。与重启文件写频无关 |
| `OVERSET_TECPLOT_DIR` | `.` | 相对运行目录或绝对路径。自动建目录，同名文件在重新输出时更新，建议每个工况独立目录 |

[配置模板](../config_template.cfg) · [启动与退出](../SU2_CFD/src/drivers/CSinglezoneDriver.cpp) · [求积实现](../SU2_CFD/src/solvers/COversetSurface.cpp) · [输出实现](../SU2_CFD/src/output/filewriter/COversetTecplot.cpp)

- DCI 导出和两个 PLT 文件应分别使用独立路径。打开历史文件前，驱动器核对配置、网格、DCI、MIXSUR、启用的重启输入、历史和常规主输出等路径，处理相对路径、目录软链接与硬链接。专用输出目标本身不能是软链接。
- 无重叠物面的简单圆柱可省略几何文件。输出器按固壁标记导出，SU2 沿用原生载荷。
- 存在重叠物面时应给出几何文件。未设置且有固壁受体时，双文件输出拒绝启动。无固壁受体不能证明表面无覆盖，需由输入网格提供者确认。
- 两项均关闭时保留既有行为。原生监控可能包含重复壁面，不能将其与去重后的历史直接拼接。
- 启动日志 `Overset MIXSUR` 报告有效面、掩蔽面和面积。结束日志 `Overset wall loads` 给出 CL、CD、CMy 和压力、摩擦分量。`Overset Tecplot` 报告两个文件及各自区数。

## 11. 去重积分

[压力及摩擦力计算入口](../SU2_CFD/include/solvers/CFVMFlowSolverBase.inl)在每次求力时使用同一套有效面。原有总力、监控标记、历史文件和屏幕输出共用求积结果。原生场量、几何、体网格 DCI 和求解残差没有因输出而改写。

1. 在初始化阶段按角点 IBI 位掩码选择完整保留的面，加入定向拼接三角形和过渡面。用全局节点编号检查重复、方向、开口和固壁归属。三维内部边必须在两侧反向出现。单边可以是原网格对称边，也可以是两端有共同对称平面且整条边位于该平面的拼接边。同一标记含多个平面时逐面判断。二维检查线段端点。用户需要保证外法向整体方向和几何覆盖正确。
2. 二维线段采用两点高斯求积。三维三角形采用三点 P1，四边形采用 2×2 点 Q1。法向从实体指向流体，压力贡献为 −Cp n，摩擦贡献为切向 Cf。与历史 MIXSUR 脚本保持一致，未加入法向黏性应力。
3. 预计算每个顶点的面积、面积向量及一阶矩。每次求力用该步压力和切向应力相乘，在所属进程内累加，再沿用 SU2 的载荷归约。拼接面可跨分区，迭代时无需收集全部壁面场。
4. 全部固壁标记应加入 `MARKER_MONITORING`。相同全局壁点在多个标记出现时按 SU2 表面场写入顺序取最后一个。拼接面按节点分摊给原生标记，因此分标记力与文件中的分区不一定一一对应。对比总载荷建议统一全部监控标记的参考点。若同时监控非壁面，原有进出口等贡献仍会计入总量。

**适用边界**　目前支持平面二维或三维固定壁面几何、完整 MPI 归约。轴对称去重未实现。使用默认的监控参考面积和长度。几何文件不覆盖它们。压力、黏性力和力矩已核对。独立热流守恒、自动定升力闭环及其他专项积分尚未验证。

## 12. 几何文件

`SU2_MIXSUR 1` 是把原始表面映射到当前 SU2 网格后的静态文本文件。节点编号从 0 开始，按空白分隔。仅需在网格准备阶段转换一次。文件只包含拓扑和掩码，流场、载荷及求积权重全部由求解器生成。

```text
SU2_MIXSUR 1
NP NE NB NR NPATCH
<NB 个不含空白且互不重复的原始块名>
<NR 行，每行 END_EXCLUSIVE BLOCK_ID>
<每个面片组以 PART PATCH CORNERS NROWS 开头>
<接下来 NROWS 行，每行 MASK POINT_0 ... POINT_(CORNERS-1)>
```

| 字段 | 含义 |
| --- | --- |
| NP、NE | 全局物理点数和体单元数，必须匹配网格 |
| NB、NR | 原始块数和连续单元范围数。两者均为 0 时，按体单元共面连通分簇并自动编号 |
| END_EXCLUSIVE、BLOCK_ID | 从上一行终点到本行终点的半开区间。起点从 0 开始，终点严格递增且最后等于 NE。原始块号从 1 开始。同一块可以分段出现。启用 PLT 且提供块表时，每个块必须非空并且仅属于一个面连通区，启动时检查 |
| NPATCH、PART、PATCH | 面片组数、输出部件名和唯一面片组名。相同 PART 合入同一表面区，PatchID 按读取顺序从 1 编号 |
| CORNERS、NROWS | 二维取 2，三维取 3 或 4。NROWS 包含被掩蔽的候选面 |
| MASK | 第 j 位代表第 j 个角点保留。全部位有效才求积和写文件。线段、三角形、四边形的全有效值分别为 3、7、15 |
| POINT | SU2 全局点号，按实体向外法向的右手顺序排列。二维有向线段的法向为 (dy, −dx) |

例如 `15 100 101 201 200` 为有效四边形，`7 100 101 201 200` 在四边形组中缺少一个有效角点，将被跳过。拼接面可用三角形组表示，单独提供已定向的三点及位掩码 7。全部保留的角点必须落在实体壁面。相同全局角点组成的重复有效面会被拒绝。

DPW 的原始 FMP、IBI、PTV 等文件依赖原结构块编号和网格合并映射。算例库的 `tools/prepare_native.py` 将它们转换到全局 SU2 节点号，保留候选四边形的角点掩码。WB 使用已有的几何修复和孔边封口。求解器本身不推断交叠实体之间的几何优先级，也不从体 DCI 反推拼接三角形。原网格坐标或编号变更后应重新生成并核对文件。

## 13. Tecplot 双文件

求解器包含官方 `<TECIO.h>` 并动态链接 `libtecio.so`。主进程汇总分区数据后调用 `TECINI142`、`TECZNE142`、`TECDAT142`、`TECNOD142` 和 `TECEND142`，直接写出双精度、块式二进制 PLT。本机 Tecplot 360 2022 R1 的文件头为 `#!TDV112`。节点连接以区内从 1 开始的编号传给 TecIO，文件中的全局 PointID、CellID 保持原值。写出时无需 Python 或重启文件。

输出需要 SI 单位，且至少有一个实体壁面。写入子目录 `.su2-overset-writing`，两份临时文件均成功后依次更名。若计算在写入过程中异常中止，需要先检查残留的临时目录。

| 项目 | `volume.plt` | `wall.plt` |
| --- | --- | --- |
| 分区 | 每个共面连通的网格簇一个 Zone | 每个有效物面部件一个 Zone，无 MIXSUR 时按固壁标记 |
| 二维拓扑 | FEQuadrilateral，三角形重复最后一点 | FELineSeg |
| 三维拓扑 | FEBrick。四面体、棱柱和金字塔用重复顶点表示 | FEQuadrilateral，三角形重复末点 |
| 单元字段 | BlockID、CellID、SU2Type、HasHole | PatchID、Corners |
| 专属节点字段 | Energy，SA 的 Nu_Tilde 或 SST 的 TKE、Omega，以及湍流涡黏度 | 黏性流输出 Cf_x、Cf_y、Cf_z、Y_Plus、Heat_Flux_Wm2 |

公共节点字段包括 `X_m/Y_m/Z_m`、`PointID`、`OversetStatus`、密度、三分量速度、压力、`Temperature_K`、Mach 和 Cp。求解器无量纲变量加 `_nd` 后缀，`DIMENSIONAL` 时去掉后缀。坐标和静温以 m、K 表示。PointID 和 CellID 从 0 开始。`OversetStatus` 为 1、−1、0，依次表示 SOLVE、FRINGE、HOLE。体文件保留所有单元。用 `HasHole > 0.5` 做值遮蔽可隐藏接触孔点的单元。

体分区使用 SU2 完整体单元公共面邻接关系，并查集合并连通单元。多个原始块通过对接面连接后同区显示，BlockID 仍区分原块。共享边角、空间重合、跨 MPI 通信、DCI 供受体关系都不会把独立组件合区。未提供原始块表时，BlockID 表示重建的组件序号。

## 14. 数值回归

以下为 2026-12-17 在 MPICH 8 进程上，从既有二阶 RANS-SA 工况分别重启两步的结果。WB 使用 0.490°。三例的重启文件、体和面 PLT 文件与 2026-12-16 同工况存档逐字节一致。测试针对写出和求力，未重新判断每个工况的严格收敛性。

| 算例 | 体区 / 面区 | 有效面 / 掩蔽面 | CL | CD | 求解器与独立求积最大差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DPW3 W1 粗网格 | 5 / 4 | 16,040 / 2,992 | 0.464472729 | 0.021161364 | 7.22×10⁻¹⁶ |
| DPW3 W2 粗网格 | 5 / 4 | 16,066 / 2,988 | 0.486621010 | 0.021488073 | 1.33×10⁻¹⁵ |
| DPW2 WB 粗网格 | 12 / 10 | 30,815 / 5,622 | 0.499382044 | 0.030904157 | 8.33×10⁻¹⁶ |

- 独立求积读取同一步重启场，使用原有 Python MIXSUR 面片及求积程序。比较 CL、CD、CMy、CLp、CDp、CLf、CDf 七项。CSV 打印精度下九项载荷最大差低于 4.50×10⁻¹¹。
- 六份文件通过 Tecplot 2022 R1 的 `pltview -locations` 检查。另一个独立读取器核对变量位置、极值、连接、单元身份、掩码和节点场。静态拓扑与既有 TecIO 生成的同网格文件核对，流场与本次重启场核对。回读重积分最大差低于 3.89×10⁻¹⁶。
- [圆柱专项回归](../TestCases/overset/cylinder/verify_output.py)在无 MPI 构建和 MPICH 4 进程分别通过。背景网格拆为两个具有公共面的原始块，环形网格空间重叠，得到 2 个体区、1 个表面区。Euler、SA、SST 各验证一次，并验证仅输出、仅去重、均关闭、有效面重复、开口等组合。固定分区下，输出开关未改变重启文件与相应载荷历史，固定迎角时去重也未改变流场重启文件。
- [SST 壁距回归](../TestCases/overset/cylinder/verify_sst_wall.py)使用两种交替壁面与对称边排列，并增加倾斜首层。MPICH 1、4 进程的 121 个壁点逐点通过 ω 校验。倾斜算例检验局部边长的平方反比关系。
- W1 粗网格四进程 SST 重启一步，277,883 个受体的约束按变量逐项核对。660 个壁面受体的 k 均为 0，ω 与按局部最短离壁边计算的参考值最大相对差为 6.67×10⁻¹⁶。非壁面受体中 36 个 k 触发限幅。
- [SST 圆柱校验](../TestCases/overset/cylinder/verify_sst.py)核对网格、完整受体集合、供体资格、权重、壁面 k、场值范围及 450 行限幅后的插值值。[路径和层数检查](../TestCases/overset/cylinder/verify_guards.py)验证写入冲突时输入内容不变、单层 MSW 被拒绝以及双层 MSW 与单层 Roe 可运行。
- 通量、SA 变体、限制器和热边界的短测为独立的 2 进程、4 步小算例，检查受体、洞点和约束残差。不能据此认定所有交叉组合已验证。

## 15. 复现方法

在 Linux 上使用官方 Tecplot 安装目录。常规 Meson 配置需加 `-Denable-tecio=false -Doverset-tecio-root="$TECIO_ROOT"`。前者关闭 SU2 自带的 TecIO，避免重复链接。后者指定包含 `include/TECIO.h` 和配套头文件的绝对路径，依次从 `bin`、`lib`、`lib64` 查找 `libtecio.so`。这两个选项用于普通版 `SU2_CFD` 的嵌套网格双文件输出。未指定外部 SDK 时，`OVERSET_TECPLOT= YES` 在初始化阶段报错，MIXSUR 去重可单独使用。

从 SU2 仓库根目录运行以下命令。本机的配套脚本在 `native` 和 `native-serial` 模式下传入上述选项。测试在新建的临时子目录中运行，保留日志、检查结果和二进制文件。

```bash
export TECIO_ROOT="$HOME/workspace/tec360/360ex_2022r1"
../SU2-overset/build-scripts/build.sh native
../SU2-overset/build-scripts/build.sh native-serial
ldd ../SU2-overset/build-native/SU2_CFD/src/SU2_CFD | grep libtecio
python3 -B TestCases/overset/cylinder/verify_output.py ../SU2-overset/build-native-serial/SU2_CFD/src/SU2_CFD --out /tmp
python3 -B TestCases/overset/cylinder/verify_output.py ../SU2-overset/build-native/SU2_CFD/src/SU2_CFD --np 4 --mpiexec mpiexec.mpich --out /tmp
python3 -B TestCases/overset/cylinder/verify_sst_wall.py ../SU2-overset/build-native/SU2_CFD/src/SU2_CFD --np 4 --mpiexec mpiexec.mpich --out /tmp
python3 -B TestCases/overset/cylinder/verify_guards.py ../SU2-overset/build-native/SU2_CFD/src/SU2_CFD --np 4 --mpiexec mpiexec.mpich --out /tmp
```

构建时将动态库目录写入运行时搜索路径。部署到其他计算节点时，所有进程启动时都要能找到兼容的 `libtecio.so`，即使当前算例关闭输出。仅主进程调用串行 TecIO 接口。算例库 `SU2-Chimera-cases/tools/NATIVE.md` 记录工程算例准备、8 进程启动和回读步骤。

## 16. 使用限制

| 场景 | 处理建议 |
| --- | --- |
| 有重叠固壁，只有体 DCI | 先生成与网格编号一致的壁面掩码、过渡面和拼接面。查验外法向与闭合情况 |
| 开启定升力或比较新旧结果 | 先看日志中有效面积、压力和摩擦分量。保留未去重的旧解作为历史记录。定升力闭环尚无独立回归 |
| 大规模 MPI 作业 | 每进程初始化复制壁面信息。最后写出时全局场、连接和分区表汇总到主进程。MPI 单次计数、全局点数、单元数及每区连接数组长度均受 32 位有符号整数限制 |
| 按几何位置重叠但全局 ID 不同的重复面 | 依赖输入掩码。拓扑检查不能替代几何相交检测或独立封闭性审计 |
| 同一计算目录多工况 | 使用不同输出目录，避免文件覆盖。不要让普通 SU2 输出与专用双文件重名 |
| 评估全局守恒 | 去重只改变物面求积。体插值的跨网格守恒、负权正性及环依赖收敛需另外验证 |
