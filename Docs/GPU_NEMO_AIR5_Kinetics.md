# AIR-5 双温气相反应动力学 · P0、P1

本页说明仅启用动力学表的对照模式。需要同时替换物性、能量交换并启用隐式求解时，见 [AIR-5 双温模型及线性化](GPU_NEMO_AIR5_Thermal.md)。

## 选用与切回

`gpu-nemo` 增加可选的 `TABLE_2T` 模型。它可读取依据本地 FUN3D 12.7 数据生成的机理表。CPU、CUDA 共用双精度计算函数。原生 `NATIVE` 仍为默认设置，沿用原来的 17 条反应、温度平滑和密度相关平衡常数。Mutation++ 保持独立。

以下配置片段需配合原有网格、来流与边界设置。

```ini
SOLVER= NEMO_EULER
MATH_PROBLEM= DIRECT
FLUID_MODEL= SU2_NONEQ
GAS_MODEL= AIR-5
GAS_COMPOSITION= (0.77,0.23,0,0,0)
IONIZATION= NO
FROZEN_MIXTURE= NO
REF_DIMENSIONALIZATION= DIMENSIONAL
TIME_DISCRE_FLOW= EULER_EXPLICIT
NEMO_KINETICS= TABLE_2T
NEMO_MECHANISM_FILE= air5.mech
NEMO_THERMO_FILE= NONE
ENABLE_CUDA= YES
CUDA_FLOW= YES
```

- 对照 CPU 时删除最后两行。切回原生时同时删除 `NEMO_KINETICS` 和 `NEMO_MECHANISM_FILE`，或设为 `NATIVE` 和 `NONE`。
- 文件相对路径按运行目录解析，各 MPI 进程应读取同一份数据。日志应包含 `kinetics=TABLE_2T thermo=SU2_NATIVE reactions=5`，GPU 还须核对 `[CUDA_NEMO]` 的同一标记和 PCI 地址。
- 仅支持中性五组分、SI 量纲、直接求解、显式时间推进。配置允许显式 Euler、显式 RK 和经典 RK4，本次流场验证使用显式 Euler。隐式、Newton–Krylov、伴随和自动微分会被拒绝，避免沿用错误的原生雅可比。已实现的 [Mutation++ 隐式推进](GPU_NEMO_Mutation_Implicit.md)针对另一条物性路径。
- 只替换 `ωs`。原生温度反演、物性、振动弛豫、化学振动能耦合和输运保持不变。开启 `FROZEN_MIXTURE=YES` 后反应关闭，振动弛豫仍起作用。没有额外向总能量添加反应放热。

## 机理准备

[转换程序](../TestCases/nemo_kinetics/prepare_air5.py)在求解前离线运行，需要 Python 3 和 NumPy。只使用在本地有权使用的输入。物性、反应数据及由其生成的机理表均不随本代码分发。示例 [example.mech](../TestCases/nemo_kinetics/example.mech) 为合成测试数据，不应用于物理预测。

```bash
python3 TestCases/nemo_kinetics/prepare_air5.py \
  "$PHYSICS_MODULES/kinetic_data" "$PHYSICS_MODULES/species_thermo_data" air5.mech
```

输入范围为本次核对的 12.7 中性空气五反应和三段物性记录。脚本只处理该子集，不支持任意第三体语法、非整数计量数、用户指定 Kc 覆盖、其他反应方向、电子机理或其它限幅策略。输出记录两份输入的 SHA-256，已存在的目标文件不会被覆盖。

### 格式

[读取器](../Common/include/physics/NEMOKineticsIO.hpp)接受空白分隔的 `.mech` 文本，`#` 至行尾为注释。前三行如下。

```text
SU2_AIR5_TABLE_2T 1
UNITS mol/cm3 s K
SPECIES N2 O2 NO N O
```

之后每条反应占一行。`REACTION id A b theta af ab TminF TmaxF [TminB TmaxB] eff1…eff5 kc0…kc4`。不填反向上下限时沿用正向温区。第三体效率按文件声明的物种顺序映射。求解器的质量分数、分密度向量始终按 N₂、O₂、NO、N、O 排列。每条反应须恰好出现一次。交换反应的五个效率槽均填 0。所有参数需使速率及浓度乘积在 FP64 下可表示，读取器不验证任意自定义参数的整个温度区间。

| 序号 | 反应标识 | 进度浓度因子，正向 / 逆向 |
|---|---|---|
| 0 | `N2+M=2N+M` | N₂ / N²，各乘一次有效第三体浓度 |
| 1 | `O2+M=2O+M` | O₂ / O²，各乘一次有效第三体浓度 |
| 2 | `NO+M=N+O+M` | NO / N·O，各乘一次有效第三体浓度 |
| 3 | `N2+O=NO+N` | N₂·O / NO·N |
| 4 | `NO+O=O2+N` | NO·O / O₂·N |

### 方程与实现

[共用核心](../Common/include/physics/NEMOKinetics.hpp)用 `Cs=10⁻³ρs/Ms` 得到 mol/cm³ 浓度，分密度单位 kg/m³，摩尔质量 kg/kmol。前三条反应各自计算 `CM=ΣεsCs`。求解器保留 SU2 的质量表，因此与其他模型应先在相同摩尔浓度下对比反应进度。

- 正逆向分别对 `T^a Tv^(1−a)` 应用各自的温限。解离正向使用 0.7 指数，逆向用 T。交换反应两向都用 T。导入的 O₂ 解离正向上限约 39573 K，逆向为 50000 K。
- `kf=k(Tf)`，`kb=k(Tb)/Kc(Tb)`，`k(T*)=A (T*)^b exp(−theta/T*)`。逆反应在对数域计算。`ln Kc=kc0/z+kc1+kc2 ln z+kc3 z+kc4 z²`，`z=10000/Tb`。拟合依据是五个温度节点 1000、2000、4000、8000、16000 K 处的标准 Gibbs 自由能和浓度单位换算，精确分段点取低温段。
- `ωs=1000 Ms Σνsr(qf−qb)`，单位 kg/(m³·s)。[CPU 入口](../SU2_CFD/src/fluid/CSU2TCLib.cpp)与 [CUDA 入口](../SU2_CFD/include/fluid/cuda/NEMOThermochemistry.cuh)共用相同的表和函数。主机在配置阶段解析，同一驱动的区域可复用不可变表。设备端随 [气体表](../SU2_CFD/src/fluid/CNEMOGasTable.cpp)上传 768 B 新结构，迭代中无需返回主机计算反应。
- 生产代码采用 5 条紧凑反应。[独立参考](../TestCases/nemo_kinetics/oracle.py)使用 60 位十进制，按 15 个解离碰撞通道和 2 个交换通道展开。五点拟合是模型选择，温度节点间或外推时与直接 Gibbs 法有差异。当前没有复现 FUN3D 求解器组装时的痕量消耗冻结、完整双温闭合及能量交换模型。

## 复测

从 SU2 源码根目录运行，`TABLE` 指向生成的机理表。仅做接口检查可将其指向 `TestCases/nemo_kinetics/example.mech`。设备编号用完整 UUID 选择，`PCI` 为 `0000:xx:00.0` 形式的实际总线地址。

```bash
D=TestCases/nemo_kinetics
c++ -std=c++17 -O3 "$D/test_loader.cpp" -o test_loader
./test_loader "$TABLE"
nvcc -std=c++17 -O3 -arch=sm_120 "$D/test_points.cu" -o test_points
python3 "$D/oracle.py" generate states.txt --mechanism "$TABLE"
CUDA_VISIBLE_DEVICES="$UUID" ./test_points "$TABLE" states.txt cpu.csv gpu.csv "$PCI"
python3 "$D/oracle.py" compare "$TABLE" states.txt cpu.csv gpu.csv report.json
CUDA_VISIBLE_DEVICES="$UUID" python3 "$D/solver_check.py" --binary "$EXE" \
  --mechanism "$TABLE" --pci "$PCI" --case closed3 --out check3
```

`--case` 还可选 `wedge` 或 `closed2`。`--baseline` 可指定增加新模型前的二进制。多卡给出按顺序匹配的 UUID 和 PCI 列表，增加 `--mpiexec` 指向 MPI 启动程序，采用 MPI_DIRECT。逐点测试每次只允许一张可见卡。无可用 GPU 时，已编译的 `test_points` 省去最后两个参数即可走主机路径，比较脚本以 `-` 替代 GPU CSV。

## 2026-12-29 实测

物理 GPU 1、2、3 均为 RTX 6000D，每张卡分别运行 194 个状态、970 条反应记录。三份 GPU CSV 逐字节相同。测试包含温限两侧、不同双温比、纯组分、零及痕量组分、数密度扫描和逐反应详细平衡。正逆系数和单向进度使用相对误差，净进度以正逆进度之和归一，组分源项以各通道绝对贡献之和归一。

| 反应 | kf | kb | qf | qb | 净进度 |
|---|---:|---:|---:|---:|---:|
| N₂ 解离 | 1.59e−14 | 2.15e−14 | 1.55e−14 | 2.14e−14 | 2.14e−14 |
| O₂ 解离 | 1.41e−14 | 7.29e−15 | 1.40e−14 | 7.98e−15 | 1.06e−14 |
| NO 解离 | 1.42e−14 | 1.43e−14 | 1.44e−14 | 1.46e−14 | 1.46e−14 |
| N₂ + O | 7.18e−15 | 7.17e−15 | 7.43e−15 | 7.28e−15 | 7.30e−15 |
| NO + O | 1.94e−16 | 3.80e−15 | 3.41e−16 | 3.87e−15 | 3.87e−15 |

上表为 CPU 与 GPU 逐点最大归一化差。五个组分源项的最大差为 1.47e−14。CPU、GPU 相对独立参考的最大差分别为 2.37e−14 和 2.01e−14。三项源守恒检查中 CPU 最大 1.99e−16，GPU 最大 1.85e−16。单独调用实际 CPU 气体库复测 194 个状态，五个组分相对独立参考最大差 2.26e−14。基于原始分段物性的独立 55 位拟合对照，970 条 ln Kc 最大绝对差为 6.47e−12。拟合与直接 Gibbs 法在 1500、3000、6000、12000 K 的最大 ln Kc 差为 0.06482，属于拟合误差。

| 完整求解器对照 | 新模型 CPU/GPU 最大场差 | 质量、N、O、总能量最大相对漂移 |
|---|---:|---:|
| 二维压缩楔，GPU 1 | 2.39e−15 | 开边界，未按闭域判定 |
| 二维闭域，GPU 2 | 5.29e−15 | 1.07e−17 |
| 三维闭域，GPU 3 | 7.90e−15 | 5.87e−18 |
| 三维闭域，GPU 1+2+3 | 7.90e−15 | 5.87e−18 |

每组 10 步。场差取每个变量最大绝对差除以 `max(1,max|CPU|)`，再跨变量、输出步取最大值。闭域每步 1 ns，逐步积分。三维单卡与三卡最大场差 1.94e−15。同后端上，默认、显式指定 NATIVE、增加本功能前的求解器输出场逐值一致。压缩楔冻结化学后两种模型输出场逐值一致。45 个非法机理输入、9 个错误配置均正确拒绝。GPU 3 的逐点 CUDA memcheck 报告零错误。

本机 `nodet_mpi` 采用占位物理库。本轮验证覆盖本地数据、方程、数值实现及 SU2 装配，尚无完整 FUN3D 可执行程序的逐点或流场对照。
