# 单位体积相对残差

可压缩有限体积 Euler、Navier–Stokes、RANS-SA 和 RANS-SST 可在 CPU 上输出与 `feature/gpu` 同定义的 `relVol`。默认关闭。对于已有算例，保留原来的输出字段，在 `HISTORY_OUTPUT` 中追加 `RMS_RES_PER_VOLUME` 即可。

```ini
HISTORY_OUTPUT= (ITER, RMS_RES, RMS_RES_PER_VOLUME, AERO_COEFF)
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY, RMS_DENSITY_PER_VOLUME, LIFT, DRAG)
HISTORY_WRT_FREQ_INNER= 1
```

也可以只在历史、屏幕或收敛条件中选一个字段。`relVol[Rho]` 首步为 0，降至 −3 表示连续性方程的单位体积残差 RMS 为首步的千分之一。正值表示残差高于参考值，反弹不会重置基准。

| 配置字段 | 历史列 | 方程 |
|---|---|---|
| `RMS_DENSITY_PER_VOLUME` | `relVol[Rho]` | 连续性 |
| `RMS_MOMENTUM-X_PER_VOLUME` | `relVol[RhoU]` | x 动量 |
| `RMS_MOMENTUM-Y_PER_VOLUME` | `relVol[RhoV]` | y 动量 |
| `RMS_MOMENTUM-Z_PER_VOLUME` | `relVol[RhoW]` | z 动量，仅三维 |
| `RMS_ENERGY_PER_VOLUME` | `relVol[RhoE]` | 总能量 |
| `RMS_NU_TILDE_PER_VOLUME` | `relVol[nu]` | SA |
| `RMS_TKE_PER_VOLUME` | `relVol[k]` | SST 湍动能 |
| `RMS_DISSIPATION_PER_VOLUME` | `relVol[w]` | SST 比耗散率 |

## 自定义输出和多区计算

在 `CUSTOM_OUTPUTS` 或 `CUSTOM_OBJFUNC` 里直接引用上表的字段也会启用统计。以下配置只在历史文件中写出迭代号和自定义量 `q`。

```ini
CUSTOM_OUTPUTS= 'q : Function{RMS_DENSITY_PER_VOLUME}'
HISTORY_OUTPUT= (ITER, CUSTOM)
```

若将该残差作为目标函数，可单独使用下面的配置。历史列 `ComboObj` 记录目标值。

```ini
OBJECTIVE_FUNCTION= CUSTOM_OBJFUNC
CUSTOM_OBJFUNC= 'RMS_DENSITY_PER_VOLUME'
HISTORY_OUTPUT= (ITER, COMBO)
```

普通 `MULTIPHYSICS` 的主配置可按区号请求单个字段或整组历史量。以下配置会启动第 0 区的密度残差统计和第 1 区的整组统计，子区无需重复选列。主配置的选列不会改变子区历史文件的列清单。

```ini
HISTORY_OUTPUT= (ITER, RMS_DENSITY_PER_VOLUME[0], RMS_RES_PER_VOLUME[1])
SCREEN_OUTPUT= (OUTER_ITER, RMS_DENSITY_PER_VOLUME[0])
```

在 `FULLMG_CYCLE` 启动阶段，外迭代汇总使用活动层最后一次内迭代的值。读取非活动层的耦合信息时保留原基准，实际切换网格层时才重新取值。静态重叠网格沿用单区限制。

## 统计范围和参考值

对每个方程 $j$，使用原有 `RMS_RES` 的离散残差 $R_{ij}$。将每个节点的残差除以该节点的有效控制体积 $V_i$，再对参与求解的节点等权计算 RMS。周期节点的有效体积含周期贡献。二维算例使用控制面积。

$$
Q_j(k)=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\left(\frac{R_{ij}(k)}{V_i}\right)^2},
\qquad h_j(k)=\log_{10}\max(Q_j(k),\epsilon^2)-\log_{10}\max(Q_j(k_0),\epsilon^2).
$$

输出量为 $h_j$，零值下限沿用 `EPS*EPS`。若均匀初场下某个动量分量的初始残差接近舍入误差，该列可能出现很大的正值。原有 `rms[Rho]` 是积分残差 RMS 的常用对数，无法仅凭它重建逐点除体积后的结果。

- 静态重叠网格只对本进程拥有的 `SOLVE` 点累积，分母使用相同范围的计算点数。`FRINGE`、`HOLE` 和 MPI 幽灵节点均不参与统计。无需修改 DCI。壁面约束与原 RMS 一致。
- 完整 MPI 通信模式先对平方和全局归约，再计算 RMS。精简通信模式沿用原有的本地 RMS 口径。跨分区比较请使用完整通信。
- 稳态每次启动以首个迭代为参考。读取重启文件后重新取基准。全多重网格启动切换网格层时也重置基准。多段重启的曲线应分段解读。
- 普通非重叠网格使用双时间步时，每个物理步取第一个内迭代为参考。已装配的物理时间项计入残差，伪时间对角项不计入。每步只有一次内迭代时，新列会一直为 0。直接时间推进沿用整个运行的首步基准。静态重叠网格仍限稳态。

## 收敛判断

输出新列不改变 `RMS_RES`、`REL_RMS_RES`、自适应 CFL 或默认停止条件。若希望以密度单位体积残差相对首步下降四阶作为停止条件，可显式配置

```ini
CONV_FIELD= RMS_DENSITY_PER_VOLUME
CONV_RESIDUAL_MINVAL= -4
```

原来针对绝对残差设置的阈值需要重新评估。建议同时查看原有残差、气动力和局部场量。

## 验证

在仓库根目录执行下列命令。[字段选择测试](../TestCases/volume_residual_selection.py)使用内置 BOX 网格，对照自定义输出、目标函数、主配置选列和多区 FULLMG 的基准重置，并在临时目录重建 Python 历史字段映射。

[重叠圆柱测试](../TestCases/overset/cylinder/verify_volume_residual.py)自动在临时目录生成网格，独立构造节点控制面积，读取 DCI 和两个迭代时刻的逐点残差，核对 Euler、SA、SST 全部新列、SST 自定义输出及开关前后的解文件。最后一条命令需要 MPI 构建和与之匹配的启动器，使用 MPICH 时可指定 `--mpi mpiexec.mpich`。

```bash
python3 -B TestCases/volume_residual_selection.py /path/to/SU2_CFD
python3 -B TestCases/overset/cylinder/verify_volume_residual.py /path/to/SU2_CFD
python3 -B TestCases/overset/cylinder/verify_volume_residual.py /path/to/SU2_CFD --mpi mpiexec --ranks 4
```
