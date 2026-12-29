# NEMO 的 Mutation++ 隐式推进

## 范围

`gpu-nemo` 的 CPU 和 CUDA 路径都支持在 `MUTATIONPP` 双温混合物下选择 `EULER_IMPLICIT`。CPU 用实际 Mutation++ 库计算扰动状态。GPU 使用从同一机理提取的只读 RRHO 和反应表，在设备上计算残差、源项雅可比及线性求解。现有 `SU2_NONEQ`、Mutation++ 显式推进均保留。上游版本缺少此次增加的隐式能力，本文的 CPU 基准指同一修改版的 CPU 求解器。

### 使用

构建需启用 `-Denable-mpp=true` 和对应的 Mutation++ 数据库。GPU 再启用 `-Denable-cuda=true`。以下为与既有网格、边界和输出配置合并的片段。

```ini
SOLVER= NEMO_EULER
FLUID_MODEL= MUTATIONPP
GAS_MODEL= air_5
GAS_COMPOSITION= (0.03,0.02,0.05,0.70,0.20)
FROZEN_MIXTURE= NO
FREESTREAM_TEMPERATURE= 3100
FREESTREAM_TEMPERATURE_VE= 2550
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= LU_SGS
LINEAR_SOLVER_ITER= 12
LINEAR_SOLVER_ERROR= 1E-9
ENABLE_CUDA= YES
CUDA_FLOW= YES
```

CPU 对照移除最后两行，运行 `SU2_CFD -t 1 run.cfg`。`air_5` 的顺序是 N、O、NO、N₂、O₂，原生 `AIR-5` 的顺序为 N₂、O₂、NO、N、O。运行时检查 `[CUDA_NEMO] Mutation++ implicit Jacobian`、`chemistry`、`energy_transfer`、`VT_limit`、设备 PCI 地址和预条件器日志。冻结混合物关闭化学反应，保留振动电子能量交换。

## 实现

1. [CPU 气体库接口](../SU2_CFD/src/fluid/CMutationTCLib.cpp)分别对 `netProductionRates` 和 `energyTransferSource` 做数值微分。两者分别写组分行和振动电子能量行。后者本身包含化学能量耦合，避免重复加入。工作区按气体对象复用，每次求导结束恢复库状态。含电子的能量传递计算在改变电子密度时刷新碰撞积分缓存，避免库把两个相近的 Debye 长度当作相同状态。
2. [设备求导](../SU2_CFD/include/fluid/cuda/NEMOMutation.cuh)直接对残差所用的 `Sources` 做扰动。包含第三体、反向反应、振动弛豫、化学及电子能量交换中当前表支持的项。每个节点通常需要 `2(ns+2)` 次源项求值，单边差分或限幅判断还可能需要一次基准值。未将每步求导转回 CPU。代价随组分数及机理规模增长。
3. [共享差分](../SU2_CFD/include/fluid/cuda/NEMOMutationDerivative.hpp)采用 FP64 二阶中心差分。对 T、Tv 的步长取机器精度立方根乘该温度。各分密度步长取机器精度立方根乘混合物摩尔浓度与该物种摩尔质量的乘积。靠近零分密度或 50 至 80,000 K 表边界时改用二阶单边差分。对温度反演所用的实际插值能量求斜率，避免将独立插值的热容当作该能量曲线的精确导数。
4. 对各源项行 S，先求固定 `(ρs,T,Tv)` 下的偏导，再用双温反演的链式法则转换到守恒变量。记 `a=(∂S/∂T)/(ρcv,tr)`，`b=(∂S/∂Tv)/(∂(ρeve)/∂Tv)`。分密度列在直接偏导上加 `a(|u|²/2−etr,s)−b eve,s`，动量列为 `−a u`，总能量列为 `a`，振动电子能量列为 `b−a`。这里 `etr,s` 是含参考能的总内能减去振动电子能。源本身不增加总能量行或动量行。该实现采用数值偏导与链式法则，尚未逐反应推导全解析雅可比。
5. [CPU 装配](../SU2_CFD/src/numerics/NEMO/NEMO_sources.cpp)和 [CUDA 对角块](../SU2_CFD/src/solvers/nemo_implicit.cuh)对体源只乘一次控制体体积，按残差符号减入。打开 `VT_RESIDUAL_LIMITING` 后，若积分后的能量源超出 ±10⁶，对应源项行导数为零。恰好在阈值上使用未裁切侧的导数。

### 联调中修复的其他问题

- Mutation++ 滑移壁与对称边界只保留压力对动量通量的导数。既有壁面线性化中多出的法向输运会在隐式更新时引入质量和能量漂移。
- 静止初场的 AUSM 界面在 `M_F=0` 处有两侧导数。Mutation++ 路径取 `(a_L Fc_L + a_R Fc_R)/2` 乘界面马赫数导数，避免跨进程同一条边因两侧本地编号相反而取到不同的导数。非零界面马赫数沿用迎风侧。见 [CPU](../SU2_CFD/src/numerics/NEMO/convection/ausm_slau.cpp) 和 [GPU](../SU2_CFD/src/solvers/nemo_jacobian.cuh)。
- [黏性雅可比](../SU2_CFD/include/numerics/NEMO/CNEMONumerics.hpp)动态行向量按组分数分配。[模板分派](../SU2_CFD/src/numerics/NEMO/CNEMONumerics.cpp)同时匹配变量数和组分数，避免二维八组分与三维七组分误用同一静态模板。

## 复现方法

从源码根目录运行。`UNIT` 和 `EXE` 分别指向带测试和 Mutation++ 的测试程序与求解器。设置好 `MPP_DATA_DIRECTORY` 和库搜索路径，分别指定单卡完整 UUID 和 PCI 总线地址。每次测试指定新输出目录。

```bash
"$UNIT" '[.nemo-mutation-implicit-host]'
CUDA_VISIBLE_DEVICES="$UUID" "$UNIT" '[.cuda-nemo-mutation-implicit]'
CUDA_VISIBLE_DEVICES="$UUID" python3 TestCases/cuda_nemo_regression.py --binary "$EXE" \
  --mpp --pci "$PCI" --out short --case mpp_implicit_air5 --case mpp_implicit_air11 \
  --case closed_ns_mpp_2d --case closed_ns_mpp_3d
CUDA_VISIBLE_DEVICES="$UUID" python3 TestCases/cuda_nemo_regression.py --binary "$EXE" \
  --mpp --mpp-convergence --pci "$PCI" --out convergence
```

三卡使用三个不同的 UUID 和 PCI 地址列表，加 `--mpiexec` 及 `--transport MPI_DIRECT`。使用需要序号的 MPICH 时调用 [启动包装器](../TestCases/cuda_nemo_mpich.py)，环境变量 `SU2_MPICH_ORDINALS` 给出按 PCI 顺序核对过的物理编号。各进程使用一个 CPU 线程。

- [独立雅可比检查](../UnitTests/SU2_CFD/fluid/cuda_nemo_points.cpp)直接扰动守恒变量，涵盖 `air_5` 混合及零组分和 `air_11` 电离状态，每种各做冻结与反应。四阶参考差分与生产实现的变量及模板不同。组分和振动电子能量行分别按列归一化比较。另测体积缩放、限幅、质量、元素、电荷及其线性化。
- [场对比](../TestCases/cuda_nemo_regression.py)比较同配置 CPU/GPU 结果。每个场的误差为最大绝对差除以 `max(1,max|CPU|)`，各输出步取最大值。RMS 先还原到线性尺度再比较。闭域以非均匀、静止初值推进 10 个 1 ns 的物理步，对每步的总质量、N、O 和总能量做独立体积积分。
- `--mpp-convergence` 在双温五组分二维和三维压缩楔上固定 CFL 4，AUSM 一阶，FGMRES、LU-SGS，线性上限 12，线性容差 0，外迭代 300 步。容差 0 用来对齐两端工作量。五个组分与两个能量方程相对于各自首步同时下降至少六个数量级，持续至末步并至少保持 20 步才算达标。全程检查非物理点。时间只累加 `FlowIterTime(s)`。

## 限制

仅覆盖 [NEMO 移植说明](GPU_NEMO_Port.md) 中可转换为设备表的双温模型。部分催化壁仍有显式限制，电离等温壁未开放。`CO2_8` 本轮只测冻结，`air_11` 只做逐点和短程场对照，闭域积分及长程收敛使用 `air_5`。电离黏性输运和所有反应机理的精度需另做验证。此次基准采用每进程一个 CPU 线程，未验证外部库多线程安全性。不同模型的物理精度还需独立参考数据。

## 2026-12-29 验证结果

同一份 release 求解器，SHA-256 前缀 `48c963907140e033`，sm_120、MPICH，RTX 6000D 物理卡 1、2、3。单卡基准分别使用其中一张，三卡为三个 MPI 进程，每进程一张卡。CPU 对照使用相同的进程数。此次没有调低守恒要求。

| 核查 | 实测 |
|---|---|
| 逐点雅可比，6 组 | 组分、能量行 CPU 与 GPU 最大归一化差分别为 1.91×10⁻⁹、5.63×10⁻⁹。相对独立守恒变量差分，两端最差分别为 6.83×10⁻⁷、1.62×10⁻⁶。雅可比列守恒误差最大 5.64×10⁻¹⁰。 |
| 单卡短程 | 新增 16 组隐式全部通过，最大场差 1.03×10⁻¹¹。原有 8 组 Mutation++ 显式及 4 组原生对照也通过。 |
| 三卡 MPI_DIRECT | 5 组全部通过，同分区 CPU 与 GPU 最大场差 5.67×10⁻¹²，单卡与三卡最大场差 3.22×10⁻¹¹。 |
| 闭域守恒 | 2D、3D、单卡及三卡与对应 CPU 对照，四项积分的最大相对漂移 1.08×10⁻¹⁷。静止三维三进程 CPU 修正前为 8.07×10⁻¹¹，修正后 6.40×10⁻¹⁸。 |
| 内存检查 | GPU 3 的 `air_11` 隐式黏性和三维闭域 `air_5` 使用 Compute Sanitizer memcheck，各 0 个错误。 |

### 压缩楔 300 步

来流马赫数 3.2，压力 49000 Pa，平动温度 3100 K，振动电子温度 2550 K。CPU 单进程单线程。计时为迭代时间累加，验证任务有并发，不能作为独占设备性能标定。

| 网格 | CPU / GPU 持续达标步 | CPU / GPU 达标耗时 | CPU / GPU 300 步耗时 | 末 20 步最少下降数量级 CPU / GPU | 终场最大归一化差 |
|---|---:|---:|---:|---:|---:|
| 二维 1525 节点，GPU 1 | 142 / 142 | 17.95 / 2.45 s | 37.93 / 5.19 s | 13.66 / 9.99 | 4.56×10⁻¹² |
| 三维 4575 节点，GPU 2 | 168 / 168 | 69.30 / 3.92 s | 123.48 / 6.99 s | 11.28 / 9.97 | 4.80×10⁻¹² |

全程均无非物理点，两端线性迭代次数一致。后段残差存在差异，特别是 GPU 的 `ρEve` 在相对首步下降约 10 个数量级后趋于平稳。两组中最大的终场偏差均在 `Energy_ve`。这验证了规定容差下的一致性，尚未隔离尾段平台的具体成因。
