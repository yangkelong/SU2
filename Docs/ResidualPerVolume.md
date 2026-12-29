# 用单位体积残差比较收敛过程

在可压缩有限体积 Euler、Navier–Stokes、RANS 或 NEMO 算例中，将 `RMS_RES_PER_VOLUME` 加入已有的 `HISTORY_OUTPUT`。可同时记录原来的残差、气动力和迭代耗时。以下示例适用于单区算例。

```ini
HISTORY_OUTPUT= (ITER, FLOW_ITER_TIME, RMS_RES, RMS_RES_PER_VOLUME, AERO_COEFF)
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, RMS_DENSITY_PER_VOLUME, LIFT, DRAG)
HISTORY_WRT_FREQ_INNER= 1
```

`relVol[Rho]` 是连续性方程的相对残差。首步为 0，下降三阶为 −3，增大十倍为 +1。每个方程独立取参考值，之后即使出现反弹也保持原参考值。屏幕或历史中只选单个字段也可以启动统计。CPU 上仅在自定义表达式中引用同样会启动统计，例如 `CUSTOM_OUTPUTS= 'q : Function{RMS_DENSITY_PER_VOLUME}'` 搭配 `HISTORY_OUTPUT= (ITER, CUSTOM)`。

| 配置字段 | 历史列 | 范围 |
|---|---|---|
| `RMS_DENSITY_PER_VOLUME` | `relVol[Rho]` | 单组分密度 |
| `RMS_DENSITY_0_PER_VOLUME` 等 | `relVol[Rho_0]` 等 | NEMO 各组分分密度，按所用气体库顺序 |
| `RMS_ENERGY_VE_PER_VOLUME` | `relVol[RhoEve]` | NEMO 振动电子能量 |
| `RMS_MOMENTUM-X_PER_VOLUME` 等 | `relVol[RhoU]`、`relVol[RhoV]`、`relVol[RhoW]` | 动量，Z 仅三维 |
| `RMS_ENERGY_PER_VOLUME` | `relVol[RhoE]` | 总能量 |
| `RMS_NU_TILDE_PER_VOLUME` | `relVol[nu]` | SA |
| `RMS_TKE_PER_VOLUME`、`RMS_DISSIPATION_PER_VOLUME` | `relVol[k]`、`relVol[w]` | SST |

NEMO 的动量和总能量字段沿用上表。组分 0 表示所选气体模型的第一组分，不能将它当作总密度。使用另一套热化学库比较时需先核对组分顺序。CPU 与 GPU 都对同一组方程逐项归一化。

## 计算方式

对方程 $j$，在原有 RMS 的统计点取同一离散残差 $R_{ij}$，包含边界约束和已装配的物理时间项。先按节点控制体积 $V_i$ 相除，再等权统计。周期边界使用与更新一致的有效体积，保留原有的周期行处理和节点计数。

$$
Q_j(k)=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(\frac{R_{ij}(k)}{V_i}\right)^2},
\qquad h_j(k)=\log_{10}\max(Q_j(k),\epsilon^2)-\log_{10}\max(Q_j(k_0),\epsilon^2).
$$

只写出 $h_j$。零值下限沿用 SU2 的 `EPS*EPS`。若初始均匀场使某一动量分量的残差接近舍入误差，该分量后续可能出现很大的正值，分区间微小差异也会被放大。此时应结合密度、能量和载荷判断收敛。

- 原有 `RMS_RES` 记录积分残差 RMS 的常用对数。`REL_RMS_RES` 沿用 SU2 的动态参考规则。以上两组、自适应 CFL 和默认停机条件均保持原行为。
- 默认关闭新统计。启用后，CPU 在现有节点循环中积累平方和，完整 MPI 通信模式下对各进程拥有的节点作全局求和，排除幽灵节点。CPU 精简通信模式沿用本地 RMS 口径，跨分区比较应使用完整通信。CUDA 在设备复用归约空间，合并各分区的平方和后再计算全局 RMS。启用统计会给迭代增加少量计算，计时对比时各组应使用同样的输出设置。
- 仅主动指定 `CONV_FIELD= RMS_DENSITY_PER_VOLUME` 才会按新量判断连续性收敛。例如 `CONV_RESIDUAL_MINVAL= -4` 对应比首步下降四阶。FGMRES 线性容差与此独立。
- 重新启动求解器时，以这次启动的首个迭代为基准。全多重网格启动切换网格层时也重新取基准。连续曲线应保留同一次运行的参考点，不能把多段重启结果直接拼接。

## 非定常

```ini
HISTORY_OUTPUT= (ITER, TIME_DOMAIN, FLOW_ITER_TIME, RMS_RES, RMS_RES_PER_VOLUME, AERO_COEFF)
SCREEN_OUTPUT= (TIME_ITER, INNER_ITER, RMS_DENSITY_PER_VOLUME, LIFT, DRAG)
HISTORY_WRT_FREQ_TIME= 1
HISTORY_WRT_FREQ_INNER= 1
```

**双时间步**每个物理步重新取第一次内迭代为参考。静止网格 BDF2 的单位体积缺陷为

$$
\frac{R_{i,\mathrm{space}}(U^k)}{V_i}+\frac{3U_i^k-4U_i^n+U_i^{n-1}}{2\Delta t}.
$$

BDF1 使用一阶时间导数。求解器直接复用实际组装的残差，不额外加入伪时间对角项。比较相同物理时间步长和阶数下的末次内迭代值、达到目标的内迭代数、未达标比例和同一物理区间的累计 `FlowIterTime(s)`。若每个物理步只算一次内迭代，新列每步都会显示 0，无法据此判断内迭代收敛。

**直接时间推进**沿用整个运行的首步基准。该曲线反映流场的变化，不能要求它逐步趋零。另检查守恒误差、载荷幅值与相位，以及时间步减半后的变化。

## 与 CFlow 对比

对同工况 CFlow 的 `continuity` 也计算 $\log_{10}(q_k/q_0)$，双时间步使用各物理步的首条内迭代记录。若只有物理步末值，无法复原每步的内迭代降幅。匹配初场、物理模型、离散、CFL 和收敛准则。SU2 节点控制体与 CFlow 的单元统计可能不同，下降相同阶数也可能对应不同的误差水平，建议同时检查 CL、CD 和守恒。

CPU 回归可执行 `python3 TestCases/volume_residual.py /path/to/SU2_CFD --mpi mpiexec`。省略 `--mpi mpiexec` 可只跑单进程。
