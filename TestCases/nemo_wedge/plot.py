#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Plot completed runs from cuda_nemo_grid_analysis.py."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from cuda_nemo_grid_analysis import X0, Y0, RefinedWedge, read_field, read_history, profile

root = Path(sys.argv[1])
mpl.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b9c8d6", "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "font.size": 11,
                     "text.color": "#162c44", "axes.labelcolor": "#38536f",
                     "xtick.color": "#38536f", "ytick.color": "#38536f",
                     "axes.grid": True, "grid.color": "#e5eaf0", "axes.axisbelow": True,
                     "legend.frameon": False})
dark, green, red, gold, purple = "#143962", "#008779", "#ce503a", "#d58712", "#6b5ca8"


def panel(title, intro):
    fig, axs = plt.subplots(2, 2, figsize=(13.8, 9.2))
    fig.subplots_adjust(left=.075, bottom=.114, right=.98, top=.815, hspace=.42, wspace=.22)
    fig.text(.055, .938, title, size=21, weight="bold", color=dark)
    fig.text(.055, .896, intro, size=12, color="#486583")
    return fig, axs


def curves():
    fig, axs = panel("压缩楔  /  23% 的压力差从哪里来",
                     "AIR-5  ·  Ma 4  ·  10°  ·  第 440 步  ·  x = 42 mm  ·  三维取展向中面  ·  灰色竖线标记共同测点")
    for col, dim in enumerate([2, 3]):
        case = RefinedWedge(dim, 60, "cpu")
        key = f"{dim}d_60"
        ref = root/"scaled"/key
        replay = root/"cause"/key
        a, b = axs[:, col]
        probes = []
        for folder, color, name, style, mark in (
                (ref/"stock", red, "原版 CPU", "-", "o"),
                (ref/"cpu", dark, "保正 CPU", "-", "o"),
                (ref/"gpu", green, "保正 GPU 1", "--", "x"),
                (replay/"replay", gold, "保正 CPU 回放原版降阶", ":", "+"),
                (replay/"held/replay", purple, "第 220 步固定降阶位置", "-.", None)):
            u = read_field(folder/"field.vtu", case)
            y, p = profile(case, u[:, 11])
            probes.append(np.interp(Y0, y, p)/1000)
            a.plot(y, p/1e3, color=color, lw=2, ls=style, marker=mark, ms=6, mfc="none",
                   label=name)
            v = read_history(folder)["rms[Rho_0]"]
            b.plot(np.arange(1, 1+len(v)), v[0]-v, color=color, lw=1.8, ls=style)
        for val, where, hue in ((probes[0], (13.35, 34), red), (probes[1], (11.1, 19.6), dark)):
            a.annotate(f"{val:.2f} kPa", xy=(Y0, val), xytext=where, color=hue, size=10,
                       arrowprops=dict(arrowstyle="-", lw=.8, color=hue))
        a.axvline(Y0, lw=1.2, color="#72869a", alpha=.7)
        a.set(xlim=(9, 16), ylim=(17, 51), ylabel="压力  /  kPa", xlabel="y  /  mm")
        a.set_title(("二维   60 × 24" if col == 0 else "三维   60 × 24 × 2")+"      压力剖面", pad=9)
        b.set(xlim=(0, 440), ylim=(-.4, 13.2), ylabel="$N_2$ 分密度残差下降量  /  数量级", xlabel="外迭代步")
        b.set_title(("二维" if col == 0 else "三维")+"      降阶位置对收敛的影响", pad=9)
        b.axvline(220, lw=1.2, color="#72869a", alpha=.7)
        b.text(211, 9.4, "从此步固定", color=purple, ha="right")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(.5, .003))
    fig.savefig(root/"pressure.png", dpi=165)
    plt.close(fig)


def rows(file):
    with (root/(file+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if r["kind"] == "scaled"]


def trends():
    summary = sorted(rows("metrics"), key=lambda r: int(r["nx"]))
    fig, axs = panel("网格加密  /  激波位置、厚度与空间收敛",
                     "以流向单元数表示加密程度  ·  激波位置取 35 kPa 交点  ·  原版 CPU 未收敛，虚线仅表示同一步的状态")
    a, b, c, d = axs.ravel()
    for dim, color, mark in (("2", dark, "o"), ("3", green, "s")):
        for lane in ("stock", "gpu"):
            data = [r for r in summary if r["dim"] == dim and r["lane"] == lane]
            def series(key):
                return np.array([float(r[key]) for r in data])
            n = series("nx")
            stock = lane == "stock"
            opts = dict(color=color, marker=mark, ls=":" if stock else "-",
                        lw=1.7, ms=6 if dim == "2" else 8,
                        mfc="white" if stock else (dark if dim == "2" else "none"),
                        label=f"{dim}D "+("原版 CPU" if stock else "保正 GPU"))
            a.plot(n, series("y42"), **opts)
            b.plot(n, series("thickness"), **opts)
            if stock:
                continue
            z = [r for r in data if r["smooth_P"] and int(r["nx"]) >= 60]
            c.plot([int(r["nx"]) for r in z], [float(r["smooth_P"]) for r in z], **opts)
            pairs = [r for r in rows("pairs") if r["name"][0]==dim and r["pair"]=="stock_cpu"]
            pairs.sort(key=lambda r: int(r["name"].split("_")[1]))
            t = [int(r["name"].split("_")[1]) for r in pairs]
            for k, var in enumerate(("P_max", "probe", "P_mean")):
                y = [float(r[var]) if k!=1 else abs(float(r["probe_b"])/float(r["probe_a"])-1) for r in pairs]
                opts.update(color=[red, green, dark][k], ls="-" if dim=="2" else ":", mfc="none")
                d.plot(t, np.array(y)*100, **opts)
    a.set_title("A   x = 42 mm 的激波位置")
    a.set(ylabel="y  /  mm")
    a.legend(ncol=2, loc="best", fontsize=9)
    b.set_title("B   x = 42 mm 的过渡带厚度")
    b.set(ylabel="Δy  /  mm", yscale="log")
    b.plot([60, 240], [1.8, .45], "--", color="#8092a4")
    b.text(203, .59, "一阶", color="#62788d")
    c.set_title("C   上游平滑区与稳态 RK4 参考的压力差")
    c.set(yscale="log", ylabel="相对误差  /  体积加权平均")
    c.plot([60, 240], [6.4e-7, 4.e-8], "--", color="#8092a4")
    c.text(175, 9.4e-8, "二阶", color="#62788d")
    d.set_title("D   原版 CPU 与保正 CPU 的压力差")
    d.set(yscale="log", ylabel="相对差  /  %")
    d.legend([Line2D([], [], color=k) for k in (red, green, dark)], ["全域最大", "原测点", "体积平均"],
             loc="lower left", fontsize=9, ncol=3)
    for ax in axs.ravel():
        ax.set_xscale("log")
        ticks = [60, 90, 120, 180, 240] if ax==c else [30, 45, 60, 90, 120, 180, 240]
        if ax==d:
            ticks = ticks[:-1]
        ax.set_xticks(ticks, labels=ticks)
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("流向单元数")
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    fig.text(.07, .025, "A–C  深蓝为二维，绿色为三维。保正 CPU 与 GPU 在共同网格上重合。     D  实线为二维，点线为三维。各点均以原版 CPU 数值为分母。",
             size=11, color="#486583")
    fig.savefig(root/"refinement.png", dpi=165)
    plt.close(fig)



def error_maps():
    from matplotlib.colors import Normalize
    import matplotlib.cm as cm
    fig, axs = panel("点对点压力差  /  峰值随网格移动",
                     "原版 CPU 对保正 CPU   ·   星号为全域峰值，白圈为原测点   ·   三维在每个 (x, y) 取各展向层绝对差的最大值")
    norm = Normalize(0, 30)
    cmap = "magma_r"
    for ax, (dim, nx) in zip(axs.ravel(), [(2, 60), (2, 180), (3, 60), (3, 90)]):
        c = RefinedWedge(dim, nx, "cpu")
        folder = root/"scaled"/f"{dim}d_{nx}"
        def load(lane):
            row = next(r for r in rows("metrics") if r["lane"] == lane and r["name"] == folder.name)
            file = f"field_{int(row['steps'])-1:06d}.vtu" if int(row['snapshot']) else "field.vtu"
            return read_field(root/row["source"]/file, c)[:, 11]
        a, b = load("stock"), load("cpu")
        diff = 100*abs(b/a-1)
        i = diff.argmax()
        top = diff.reshape(c.nz+1, c.ny+1, c.nx+1).max(axis=0)
        ex = np.r_[0., (np.arange(nx)+.5)*60/nx, 60.]
        eta = np.r_[0., (np.arange(c.ny)+.5)/c.ny, 1.]
        wall = np.maximum(ex-12., 0.)*np.tan(np.deg2rad(10.))
        ey = wall[None, :]+eta[:, None]*(28.-wall[None, :])
        ax.grid(False)
        ax.pcolormesh(np.broadcast_to(ex, ey.shape), ey, top, norm=norm, cmap=cmap, shading="flat")
        ax.plot(ex, wall, lw=1.25, color=dark)
        x, y = c.xy[i, :2]*1000
        ax.plot(X0, Y0, "o", ms=14, color="white", mec=dark, mew=1)
        ax.plot(x, y, "*", ms=12, color="#0be5db", mec=dark, mew=1)
        ax.set(xlim=(0, 60), ylim=(0, 28), xlabel="x  /  mm", ylabel="y  /  mm")
        ax.set_title(f"{dim}D   {nx} × {c.ny}" + (f" × {c.nz}" if dim == 3 else "") +
                     f"      峰值 {diff[i]:.2f}%    ({x:.2f}, {y:.2f}) mm", fontsize=12)
    area = fig.add_axes([.21, .035, .55, .017])
    area.grid(False)
    bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=area,
                       orientation="horizontal", extend="max")
    bar.outline.set_visible(False)
    fig.text(.78, .037, "压力相对差  /  %", size=10)
    fig.savefig(root/"map.png", dpi=165)
    plt.close(fig)

if __name__ == "__main__":
    curves()
    trends()
    error_maps()
