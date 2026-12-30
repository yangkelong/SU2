# AIR-5 双温热力学、能量交换和隐式线性化

`gpu-nemo` 的 CPU 与 CUDA 求解器共用一套 FP64 热力学和源项。该路径依据本地 FUN3D 12.7 五组分方程和用户提供的物性数据实现。分段拟合、参考焓和能量交换使用同一张表。SU2 沿用自身的有限体积离散、边界、时间积分和线性求解器。

## 三种配置

| 模式 | `NEMO_KINETICS` | `NEMO_MECHANISM_FILE` | `NEMO_THERMO_FILE` | 热力学和能量交换 |
|---|---|---|---|---|
| SU2 原版，默认 | `NATIVE` | `NONE` | `NONE` | 原生 AIR-5 |
| [P0、P1 五反应动力学](GPU_NEMO_AIR5_Kinetics.md) | `TABLE_2T` | `air5.mech` | `NONE` | 原生 AIR-5，限显式 |
| P2、P3 双温模型 | `TABLE_2T` | `air5.mech` | `air5.thermo` | 分段热力学、混合物弛豫、化振耦合，可显式或隐式 |

三种模型均可用 `FROZEN_MIXTURE=YES` 关闭化学反应。对于分子混合物，振动弛豫仍然起作用。比较不同模型时必须用相同的物理温度、压力、组成和速度分别生成守恒量。能量零点不同，**禁止直接跨模型复用重启文件的能量列**。同表重启文件只存守恒量时，多根区的旧温度分支也无法由这些列唯一确定。

### 准备输入

在仓库顶层运行。物性和反应数据由使用者在有权使用的环境中提供。两个输出文件均不覆盖已有文件。所有进程都需要能读取它们，配置中的相对路径按运行目录解析。

```bash
D=TestCases/nemo_kinetics
python3 "$D/prepare_air5.py" "$PHYSICS_MODULES/kinetic_data" \
  "$PHYSICS_MODULES/species_thermo_data" air5.mech
python3 "$D/prepare_thermo.py" "$PHYSICS_MODULES/species_thermo_data" air5.thermo
```

[转换器](../TestCases/nemo_kinetics/prepare_thermo.py)写出 `SU2_AIR5_THERMO_2T 1` 文本。[读取器](../Common/include/physics/NEMOThermoIO.hpp)检查单位、记录顺序、分子量关系、温区及热容。固定顺序 N₂、O₂、NO、N、O。各物种一个 `SPECIES` 记录，含摩尔质量（kg/kmol）及弛豫系数，随后三个 `RANGE` 记录，含上下界（K）和十列系数。真实输入和转换后的数据均不随代码分发。

### 配置片段

```ini
SOLVER= NEMO_EULER
FLUID_MODEL= SU2_NONEQ
GAS_MODEL= AIR-5
GAS_COMPOSITION= (0.77,0.23,0,0,0)
REF_DIMENSIONALIZATION= DIMENSIONAL
NEMO_KINETICS= TABLE_2T
NEMO_MECHANISM_FILE= air5.mech
NEMO_THERMO_FILE= air5.thermo
FROZEN_MIXTURE= NO
VT_RESIDUAL_LIMITING= NO
CONV_NUM_METHOD_FLOW= AUSM
MUSCL_FLOW= NO
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= LU_SGS
LINEAR_SOLVER_ITER= 25
LINEAR_SOLVER_ERROR= 1E-11
ENABLE_CUDA= YES
CUDA_FLOW= YES
```

CPU 对照删除最后两行。显式对照用 `TIME_DISCRE_FLOW=EULER_EXPLICIT`。日志应有 `kinetics=TABLE_2T thermo=TABLE_2T reactions=5`。GPU 还需核对 `[CUDA_NEMO]` 记录的 PCI 地址、`FP64 AUSM` 及推进模式。GPU 表只在初始化时上传，状态恢复、源项和线性化在设备端执行。

此路径限中性 AIR-5、SI 有量纲、直接求解、无黏 NEMO、AUSM 一阶。当前拒绝 MUSCL、黏性流、离子组分、自动微分、伴随、Newton–Krylov，以及沿用固定物性假定的 `MARKER_INLET`、`MARKER_OUTLET` 和 `MARKER_ANALYZE`。本次验证使用对称面与超声速进出口。显式 RK 和其他边界组合没有逐项验证。

## 方程与实现

### P2 物性与反演

[共享热力学](../Common/include/physics/NEMOThermo2T.hpp)以 298.16 K 为参考温度。对每一组分，`R_s = R_u/M_s`，`R_u = 8314.339009118 J/(kmol K)`。平衡焓 `h⁰_s` 和热容 `cp_s` 在振动温度 Tv 处求值。200、1000、6000、20000 K 为三段拟合边界，内部接点采用原模型的 1% 邻段混合约定，范围外按端点定热容延拓。

- 分子和原子的刚性热容分别为 `3.5 R_s` 和 `2.5 R_s`。`cvve_s = max(cp_s − cp刚性, 10⁻⁴ cp_s)`，`cptr_s = cp_s − cvve_s`，`cvtr_s = cptr_s − R_s`。
- `h_s = h⁰_s(Tv) + cptr_s (T − Tv)`，`eve_s = h⁰_s(Tv) − h⁰_s(298.16) − cptr_s (Tv − 298.16)`。
- `ρE = Σρ_s (h_s − R_s T) + ρ|u|²/2`，`ρEve = Σρ_s eve_s`，`p = T Σρ_s R_s`。声速采用冻结组成和振动温度的导数。
- 先以第二能量求 Tv，再由两能量之差求 T。拟合接点可能有小跳变，近纯原子氮可能有负振动电子能或多根。反演从上一状态的 Tv 出发，初场和入口使用指定 Tv。按区间检查候选根的能量残差，优先选择最接近初猜的有效根。不将温度步长变小单独当作收敛。无解时沿用 SU2 非物理更新的拒绝路径。
- 多根查找按本次 AIR-5 表的中段氮原子曲线设计。其他拟合数据即使满足文件格式，也需要重新验证。

### P3 能量交换与线性化

[能量交换](../Common/include/physics/NEMOTransfer2T.hpp)中，`n_s=ρ_s/M_s`。对每一种分子，以全部五种碰撞伙伴的摩尔分数加权 Millikan–White 频率，叠加 Park 限制时间。碰撞温度下限为 200 K，驱动温差仍取实际温度。

```text
ν     = Σ分子 [n_s / Σ分子 n_j] / (τ_MW,s + τ_Park,s)
Q_VT  = (Σρ_s cvve_s) (T − Tv) ν
Q_CV  = (ρEve / ρ) (ω_N₂ + ω_O₂ + ω_NO)
```

两个体源单位均为 W/m³，只加入振动电子能方程。总能量已含生成能，无额外放热项。纯原子状态的分子弛豫为零，复合生成分子的化学项仍保留。等温时 `Q_VT` 为零，其温度导数仍可能非零。

[状态导数](../Common/include/physics/NEMOThermoJac.hpp)和[源项雅可比](../Common/include/physics/NEMOTransferJac.hpp)对 `U = [ρ_s, ρu, ρE, ρEve]` 求导。二维矩阵 9×9，三维 10×10。包括正逆反应控温、平衡常数、第三体、碰撞频率、混合物比振动能、热容下限与混合系数的导数。浓度积直接求导，允许零组分。CPU 的组分源和振动能源分别写入其对应行。CUDA 一次写入同一个块，体积和残差负号由求解器处理。AUSM 两侧各自使用本地的声速导数，零界面马赫数时平均左右极限。静止滑移壁和对称面只向动量行加入压力导数。跨声速面仍沿用 SU2 的近似 AUSM 分裂雅可比，超声速出口假定法向流出超声速。差分核验针对热力学与体源，未覆盖完整面通量雅可比。

- 在反应温度硬截断点选饱和侧导数。当体积加权的振动能残差超过启用的限幅值时，仅对应行导数置零。
- 当 `|∂(ρEve)/∂Tv| ≤ 10⁻⁸ Σρ_s cvve_s` 时，局部线性化冻结 Tv，正向物性不变。纯原子状态向有分子状态切换时，分子加权平均不连续，取纯原子分支的弛豫导数零。
- [CPU 源项组装](../SU2_CFD/src/numerics/NEMO/NEMO_sources.cpp)、[CUDA 隐式组装](../SU2_CFD/src/solvers/nemo_implicit.cuh)和[设备端热化学](../SU2_CFD/include/fluid/cuda/NEMOThermochemistry.cuh)使用相同变量顺序。

## 回归测试

Python 需 NumPy 和 SciPy。以下命令假定已用 `CUDA_VISIBLE_DEVICES` 暴露一张已授权的完整 GPU UUID，`PCI` 为匹配的地址。省略 `--pci` 可以只跑 CPU。`sm_120` 为本次测试的架构。

```bash
D=TestCases/nemo_kinetics
raw="$PHYSICS_MODULES/species_thermo_data"
python3 "$D/thermal_reference.py" "$raw" air5.mech
nvcc -std=c++17 -O3 -arch=sm_120 "$D/test_thermal_points.cu" -o thermal_points
python3 "$D/check_thermal_points.py" "$raw" air5.mech air5.thermo ./thermal_points points --pci "$PCI"
nvcc -std=c++17 -O3 -arch=sm_120 "$D/test_thermal_jacobian.cu" -o thermal_jac
./thermal_jac air5.mech air5.thermo "$PCI"
python3 "$D/thermal_solver.py" --binary "$SU2_CFD" --raw "$raw" \
  --mechanism air5.mech --thermo air5.thermo --case bath --resolution 800 \
  --implicit --pci "$PCI" --out bath800
```

[求解器回归](../TestCases/nemo_kinetics/thermal_solver.py)支持 `--case bath`、`frozen`、`duct`。热浴的 `--resolution` 为 2 微秒内的步数，流道为 20 mm 内的轴向单元数。省略 `--implicit` 使用显式 Euler。`--mode native` 和 `--mode kinetics` 为两条历史对照路径。多卡传入逗号分隔的 PCI 地址和 `--mpiexec`，使用每进程一卡的 `MPI_DIRECT`。每组使用新的输出目录，检查历史与 FP64 VTU，保存 `profiles.csv` 和 `summary.json`。

[独立参考程序](../TestCases/nemo_kinetics/thermal_reference.py)从原始物性文件和同一五反应机理读取数据，以独立公式、守恒量消元和 Radau 积分求解，用 DOP853 交叉核验。原始来流为 1200 K、2000 Pa、法向马赫数 5，N₂/O₂ 质量分数为 0.77/0.23。冻结激波后 T 为 6960 K，Tv 为 1200 K，压力为 58000 Pa。热浴从该热力学状态静止开始。流道保持斜激波的 4000 m/s 切向速度，轴向取波后速度方向，以超声速入口开始计算。验证范围是波后松弛段，未在网格内捕捉激波。独立 ODE 的反演限于所测分子混合物的物理分支。

本地 `nodet_mpi` 链接 `PHYSICS_DUMMY`。本次只核验物理方程、输入数据、SU2 实现和独立积分，缺少可运行的完整 FUN3D 对照。
