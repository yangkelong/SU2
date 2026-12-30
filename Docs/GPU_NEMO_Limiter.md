# NEMO 弱梯度限制器与 CPU/GPU 一致性

## 什么时候使用

若高温气体的压力、焓等原始量在某个方向近似不变，原版限制器的逐点系数可能对浮点舍入很敏感。为在 CPU 与 GPU 上采用相同的平滑处理，可设置

```ini
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
NEMO_LIMITER_REGULARIZATION= YES
```

默认值为 `NO`，可复现原版算法。该选项只支持 NEMO 迎风 MUSCL 的 `BARTH_JESPERSEN`、`VENKATAKRISHNAN` 和 `NISHIKAWA_R3/R4/R5`。其他组合会在配置检查阶段报错。组分保正仍由 `NEMO_MUSCL_POSITIVITY` 独立控制。

**变更会影响实际通量。** 若要对照历史算例，保留 `NO`。采用 `YES` 后应同时复核压力、激波位置和守恒量，不能仅凭两端的限制器系数更接近就判断物理精度提高。

## 差异来源

[CPU](../SU2_CFD/include/limiters/computeLimiters_impl.hpp) 与 [GPU](../SU2_CFD/src/solvers/nemo_limiter.cuh) 都从每个节点、每个原始量的邻域提取相对中心值的正负差值极值，以及沿半条边投影的正负极值。两侧分别评价限制函数，再取较小值。NEMO 在一条边上还要取两个端点及全部原始量的最小系数。单个分量的微小扰动可能改变其他分量的重构幅度。

例如二维 AIR-5 黏性回归中，Barth–Jespersen 在第 5 步、输出节点 4 的 CPU 焓约为 13,267,988 J/kg。负侧投影约为 −1.21×10⁶ J/kg，正侧邻点差为 0，正侧投影约为 7.14×10⁻⁷ J/kg。后者仅为局部焓的 5.38×10⁻¹⁴。即使一个方向有强梯度，另一方向也可能接近常量。

原版 Barth–Jespersen 使用 Venkat 形式，记单侧邻点差为 $d$、投影为 $p$，则

$$
\phi=\frac{d(d+2p)+\epsilon}{d(d+p)+2p^2+\epsilon},\qquad \epsilon = 2^{-52}.
$$

原版六个均匀来流算例的逐步诊断显示，首步温度、压力或焓已存在约 1–2 个双精度末位的舍入差，首步梯度和限制系数仍完全相同。到第 5 步，六组中逐分量最大系数差均出现在焓上。插入诊断输出后，六组 CPU/GPU 共 12 个最终 VTU 文件逐字节等同于未插入诊断的原版输出。

以上述 Barth–Jespersen 节点为例，CPU 和 GPU 的中心焓完全相同，均为 13,267,987.824755551 J/kg。但相邻 5 号节点的焓在 GPU 上高了三个浮点间隔。把各自实测的正侧数据代回原公式可复现系数差。

| 正侧量 | CPU | GPU |
|---|---:|---:|
| 最大邻点差（J/kg） | 0 | 5.58793545e−9 |
| 最大投影（J/kg） | 7.13858753e−7 | 7.15255737e−7 |
| 实测系数 | 0.00021781663498 | 0.00802669034940 |
| 公式复算 | 0.00021781663498 | 0.00802669034940 |

即使只使用 CPU，将来流压力从 49,000 Pa 增到下一个可表示的双精度数，原版最小系数的最大差也达到 0.00580。在相同 CPU 上打开正则化后，相同的压力扰动引起的最大系数差降到 5.69×10⁻¹⁰，压力场归一化差从 6.34×10⁻¹¹ 降到 9.06×10⁻¹⁶。此次扰动对照使用独立编译的 CPU 版本。

## 正则化实现

[CPU 与 CUDA 共用函数](../SU2_CFD/include/numerics/NEMO/NEMO_limiter_regularization.hpp) 分别作用于原版计算出的两个单侧系数。对原始量 $v$ 取 $s=|v|$。速度分量用 $s=\max(|v|,a)$，其中 $a$ 是局部声速，避免横向速度近零时参考尺度退化。

- $w=s\sqrt[3]{2^{-52}}$，约为局部尺度的 6.06 ppm。该量级借鉴二阶差分的截断项与相消舍入项平衡，属于数值正则化参数。
- $q=\max(|d|,|p|)$。当 $q\geq w$ 时原样返回该单侧系数，包括 $s=0$。
- 当 $q<w$ 时取 $x=q/w$，令 $\phi_*=1+(\phi-1)x^2(3-2x)$。插值权重在 0 与 1 处的导数均为零。

这个过渡保持大变化方向的原始公式。若另一侧在过渡带内，取最小值后仍可能改变同一节点的整体限制强度，特别是激波捕捉层内。算法未更改梯度、反应源项、时间步、线性迭代预算或回归阈值。

## 实测

2026 年 12 月 29 日，单线程 CPU 与单张物理 GPU 5（RTX 6000D），同一 FP64 可执行文件，SHA-256 前缀 `92011e7ab995`。CPU 进程不暴露 GPU。下表每次比较均在同一算法下对照 CPU 与 GPU。

### 5 步显式空间回归

二维黏性算例 1,525 点，三维 Euler 算例 4,575 点。均为 AIR-5，固定 CFL 0.08、AUSM 和加权最小二乘。每种组合均从均匀来流和非均匀脉冲分别初始化，CPU/GPU 读取相同网格和初场。按每个输出字段计算 $\max|G-C|/\max(1,\max|C|)$，表中取所有限制器字段最坏值。阈值沿用 $10^{-9}$。

| 算例 | 原版均匀 | 正则化均匀 | 原版脉冲 | 正则化脉冲 |
|---|---:|---:|---:|---:|
| 二维 Venkatakrishnan | 1.404e−7 | 1.902e−10 | 9.206e−13 | 9.206e−13 |
| 二维 Barth–Jespersen | 7.809e−3 | 1.190e−10 | 3.970e−10 | 1.234e−12 |
| 二维 Nishikawa R3 | 1.193e−7 | 1.690e−10 | 1.236e−12 | 1.236e−12 |
| 二维 Nishikawa R4 | 1.612e−7 | 1.680e−10 | 2.429e−12 | 2.429e−12 |
| 二维 Nishikawa R5 | 7.863e−8 | 1.695e−10 | 1.057e−12 | 1.057e−12 |
| 三维 Venkatakrishnan | 1.026e−7 | 1.488e−10 | 9.030e−12 | 5.486e−12 |

原版仍有六组均匀初场的原始限制器系数超限。正则化版本 12/12 全部通过，最大归一化物理场差 8.814×10⁻¹⁵，最大归一化 RMS 差 1.278×10⁻¹⁴。单独在 CPU 上切换算法，均匀和脉冲两组的最大归一化压力变化分别为 5.27×10⁻⁶ 和 1.26×10⁻⁴。

### 880 步反应压缩楔

采用[标准 AIR-5 压缩楔](GPU_AIR5_Wedge.md)，原始组分质量分数为 (0.77, 0.23, 0, 0, 0)。二维 120×48 单元，三维 120×48×4 单元。八次计算均采用隐式 FGMRES、LU-SGS、固定 CFL 2、AUSM、Green–Gauss 与 Venkatakrishnan，保留组分保正和第 280 步附近的限制器冻结、MUSCL 渐进启用设置。逐对核对网格文件、除 CUDA 开关外的全部配置及最终场。

**同一算法下 CPU 与 GPU 的差值**

压力按逐点相对差取最大值，速度和质量分数按绝对差取最大值。残差降幅为首步与最后 20 步最差一步的氮分子分密度 RMS 对数差，表中取 CPU 与 GPU 中较小值。净通量取两端质量、氮、氧、动量及总能量归一化边界预算的最大绝对值。

| 算例 | 压力相对差 | 速度差（m/s） | 质量分数差 | 残差降幅（数量级） | 净通量 |
|---|---:|---:|---:|---:|---:|
| 二维 原版 | 3.13e−11 | 3.18e−8 | 2.19e−14 | 13.66 | 9.35e−16 |
| 二维 正则化 | 2.02e−14 | 1.57e−11 | 3.33e−16 | 13.65 | 1.25e−15 |
| 三维 原版 | 4.89e−11 | 4.38e−8 | 1.43e−15 | 13.21 | 2.32e−15 |
| 三维 正则化 | 1.32e−13 | 4.73e−11 | 4.44e−16 | 13.21 | 1.78e−15 |

各算例均无无效组分或重构回退，GPU 逐步线性真残差不超过 10⁻¹⁰。

**与独立参考解对照**

表中报告 CPU 的过楔尖拟合角、42 mm 截面上 35 kPa 交点位置和外推紧后压力。GPU 同样独立验收。参考解采用相同角度拟合区间，位置采用物理激波面。

| 算例 | 拟合角（°） | 位置（mm） | 紧后压力（Pa） |
|---|---:|---:|---:|
| 二维 原版 | 21.5804267 | 11.8493448 | 46557.6868 |
| 二维 正则化 | 21.5804262 | 11.8493456 | 46557.7342 |
| 三维 原版 | 21.5801249 | 11.8493438 | 46557.8400 |
| 三维 正则化 | 21.5804266 | 11.8493451 | 46557.8311 |
| 独立参考 | 21.7471608 | 11.9611854 | 46558.1433 |

**同一 CPU 切换算法的影响**

逐点比较正则化与原版压力，分母取原版局部压力。RMS 按节点等权统计。

| 网格 | 全场最大差 | 全场 RMS | x ≤ 48 mm 最大差 | 全场差值超过 1% 的节点 | 最大差位置 x（mm） |
|---|---:|---:|---:|---:|---:|
| 二维 | 3.159% | 0.136% | 0.0028% | 26 / 5929 | 56.5 |
| 三维 | 2.044% | 0.062% | 0.1525% | 17 / 29645 | 49.5 |

两种算法通过相同的独立激波与热化学回归，超过 1% 的局部压力变化全部位于 x > 48 mm。该区域超出参考解验收窗口，有限上边界的首条特征线约在 x = 50.2 mm 与参考激波相交。这里没有独立参考可判断哪一版更准确，因此保留原算法为默认选项。

## 单元测试

独立启用 Mutation++ 的构建通过 CPU `[NEMO]` 16 个用例、76,820 个断言及物理 GPU 5 上的 `[.cuda-nemo]` 6 个用例、238,622 个断言。上述范围包含 CPU 正则化单测 27 项断言和两项 CUDA 限制器用例。对 `NONE`、`VENKATAKRISHNAN_WANG`、`MUSCL_FLOW=NO` 三类不适用配置，程序均按预期在配置阶段拒绝启用正则化。

## 复现

需要 FP64 CUDA 版本、启用单元测试的 `test_driver` 和独立 `nemo_wedge_reference`。以下命令在源码根目录运行。请把 `GPU_UUID` 与 `GPU_PCI` 设为同一张授权物理卡的完整 UUID 和 CUDA 总线地址，并准备新的输出目录。测试会核对求解器记录中的 PCI。

```bash
export SU2_CFD="$PWD/build-nemo/SU2_CFD/src/SU2_CFD"
export TESTS="$PWD/build-nemo/UnitTests"
CUDA_VISIBLE_DEVICES="" "$TESTS/test_driver" '[NEMO][Solver][Limiter]'
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$TESTS/test_driver" '[.cuda-nemo-limiter]'
python3 -B TestCases/cuda_nemo_limiter_regularization.py \
  --binary "$SU2_CFD" --device "$GPU_UUID" --pci "$GPU_PCI" --out limiter-ab
python3 -B TestCases/nemo_wedge/test_wedge_regression.py
for dim in 2 3
do
  python3 -B TestCases/nemo_wedge/wedge_regression.py \
    --reference "$TESTS/nemo_wedge_reference" --cpu "$SU2_CFD" --gpu "$SU2_CFD" \
    --device "$GPU_UUID" --pci "$GPU_PCI" \
    --dim "$dim" --nx 120 --out "wedge-legacy-$dim"
  python3 -B TestCases/nemo_wedge/wedge_regression.py \
    --reference "$TESTS/nemo_wedge_reference" --cpu "$SU2_CFD" --gpu "$SU2_CFD" \
    --device "$GPU_UUID" --pci "$GPU_PCI" --regularize-limiter \
    --dim "$dim" --nx 120 --out "wedge-regularized-$dim"
done
```

[短程脚本](../TestCases/cuda_nemo_limiter_regularization.py) 将原版、正则化、同平台切换算法的差值分别写入 `summary.json`。其中 `coefficient_failures` 列出各组原始超限字段，原版超限不会从记录中删除。脚本要求原版物理量和正则化全部输出通过原阈值。原有 [综合回归](../TestCases/cuda_nemo_regression.py) 的 `--spatial` 保留默认算法，仍会报告原版六项系数超限。使用 `--spatial --regularize-limiters` 可对适用算例启用新选项。

[压缩楔脚本](../TestCases/nemo_wedge/wedge_regression.py) 使用 `--regularize-limiter` 区分两组配置。复核旧文件时须传入匹配的开关，避免以原版输出代替新算法验证。单元测试覆盖正负两侧、焓量级、过零速度、强梯度、各分量系数及边最小值。测量自检还会交换新旧输入，确认脚本拒绝错配。
