"""Figures. Needs matplotlib (pip install "minimized[plot]").

Every function returns the matplotlib Figure and writes it to `save` if given.
"""
import math
from contextlib import contextmanager
from typing import Any

import numpy as np

from .materials import Magnet, Steel

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e", "#081f45"]
STEEL_COLORS = ["#aab2bb", "#6b7480", "#8a929c"]
MAGNET_OUT, MAGNET_IN = "#ec4647", "#6a4ce2"
RPM = 2 * math.pi / 60


@contextmanager
def _style():
    import matplotlib.pyplot as plt
    rc: dict[Any, Any] = {"font.size": 10, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
          "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
          "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
          "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
          "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
          "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
          "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
          "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"}
    with plt.rc_context(rc):
        yield plt


def _finish(fig, save):
    if save:
        from pathlib import Path
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save)
    return fig


def _blues():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("mz_blues", BLUES)


def _outlines(model, xy):
    """Line segments (mm) along the boundaries between regions."""
    tri, reg = model.tri, model.reg
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.tile(reg, 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    paired = np.zeros(len(edges), dtype=bool)
    paired[1:] |= same
    paired[:-1] |= same
    between = np.where(same & (owner[1:] != owner[:-1]) & ((owner[1:] >= 0) | (owner[:-1] >= 0)))[0]
    alone = np.where(~paired & (owner >= 0))[0]
    return xy[edges[np.concatenate([between, alone])]] * 1e3


def _extent(model):
    return float(np.hypot(*model.cen[model.reg >= 0].T).max() * 1e3) * 1.04


def _frame(ax, model, view):
    r = _extent(model)
    x0, x1, y0, y1 = view or (-r, r, -r, r)
    ax.set(aspect="equal", xlim=(x0, x1), ylim=(y0, y1))
    ax.axis("off")


def _scale_bar(ax, model, view):
    r = _extent(model)
    x0, x1, y0, y1 = view or (-r, r, -r, r)
    length = next(v for v in (50, 20, 10, 5, 2, 1, 0.5) if v <= (x1 - x0) / 5)
    xa, ya = x0 + 0.04 * (x1 - x0), y0 + 0.04 * (y1 - y0)
    ax.plot([xa, xa + length], [ya, ya], color=INK, lw=1.5, solid_capstyle="butt")
    ax.text(xa + length / 2, ya + 0.015 * (y1 - y0), f"{length:g} mm", ha="center", va="bottom", fontsize=8, color=INK,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 1.5})


def cross_section(machine, mesh="coarse", view=None, save=None, ax=None):
    """The machine's cross-section, colored by what each part is. `machine` is a Machine or a Model."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, to_rgba
    from matplotlib.patches import Patch
    model = machine.model(mesh) if hasattr(machine, "geometry") and callable(machine.geometry) else machine
    table = getattr(machine, "coil_table", None)
    colors, legend, steels = [to_rgba(SURFACE)], {}, {}
    index = np.zeros(len(model.tri), dtype=int)
    for i, rg in enumerate(model.geometry.regions):
        if isinstance(rg.material, Magnet):
            out = math.cos(math.radians(rg.magnetization) - math.atan2(*model.cen[model.reg == i].mean(0)[::-1])) > 0
            color, label = (MAGNET_OUT, "Magnet, north pole facing out") if out else (MAGNET_IN, "Magnet, north pole facing in")
        elif rg.coil is not None:
            phase = table[rg.coil.coil][0] if table else 0
            sign = (table[rg.coil.coil][1] if table else 1) * rg.coil.direction
            color, label = to_rgba(SERIES[phase], 1.0 if sign > 0 else 0.45), f"Phase {'ABC'[phase]} coil"
        elif isinstance(rg.material, Steel):
            color = steels.setdefault(rg.material.name, STEEL_COLORS[len(steels) % len(STEEL_COLORS)])
            label = f"{rg.name.capitalize()} ({rg.material.name})"
        else:
            color, label = "#d9d9d9", rg.name.capitalize()
        color = to_rgba(color)
        if color not in colors:
            colors.append(color)
        index[model.reg == i] = colors.index(color)
        if to_rgba(color)[3] == 1.0:
            legend.setdefault(label, color)
    with _style() as plt:
        fig = ax.figure if ax else plt.figure(figsize=(7.5, 6.2))
        ax = ax or fig.add_subplot()
        x, y = model.xy[:, 0] * 1e3, model.xy[:, 1] * 1e3
        solid = model.reg >= 0
        ax.tripcolor(x, y, model.tri[solid], facecolors=index[solid], cmap=ListedColormap(colors), vmin=0,
                     vmax=len(colors) - 1, edgecolors="face", linewidth=0.15, rasterized=True)
        ax.add_collection(LineCollection(_outlines(model, model.xy), colors=INK, linewidths=0.4))
        _frame(ax, model, view)
        _scale_bar(ax, model, view)
        ax.legend(handles=[Patch(color=c, label=n) for n, c in sorted(legend.items(), key=lambda kv: ("Phase" not in kv[0], kv[0]))], loc="center left", bbox_to_anchor=(1.0, 0.5))
        return _finish(fig, save)


def _draw_field(ax, sol, view, vmax, lines):
    from matplotlib.collections import LineCollection
    m = sol.model
    xy = sol.xy
    x, y = xy[:, 0] * 1e3, xy[:, 1] * 1e3
    show = np.hypot(*m.cen.T) * 1e3 < _extent(m) * 1.02
    tp = ax.tripcolor(x, y, m.tri[show], facecolors=sol.B[show], cmap=_blues(), vmin=0, vmax=vmax,
                      edgecolors="face", linewidth=0.15, rasterized=True)
    if lines:
        inside = np.hypot(*m.cen.T) <= np.hypot(*m.cen[m.reg >= 0].T).max()
        n = 2 * (lines // 2)                                 # an even count keeps the noisy A = 0 line out
        levels = (np.arange(n) + 0.5 - n / 2) * 2 * np.abs(sol.A).max() / n
        ax.tricontour(x, y, m.tri[inside], sol.A, levels=levels, colors=INK, linewidths=0.35, alpha=0.55, linestyles="solid")  # pyright: ignore[reportCallIssue]
    ax.add_collection(LineCollection(_outlines(m, xy), colors=INK, linewidths=0.5))
    _frame(ax, m, view)
    return tp


def flux_density(sol, view=None, vmax=2.0, lines=36, title=None, save=None, ax=None):
    """Flux-density map of a Solution with flux lines, the rotor drawn where it is.
    view: (x0, x1, y0, y1) in mm to zoom in."""
    with _style() as plt:
        fig = ax.figure if ax else plt.figure(figsize=(7.2, 6.2))
        ax = ax or fig.add_subplot()
        tp = _draw_field(ax, sol, view, vmax, lines)
        _scale_bar(ax, sol.model, view)
        bar = fig.colorbar(tp, ax=ax, shrink=0.7, pad=0.02)
        bar.set_label("Flux density, T")
        bar.outline.set_visible(False)
        ax.set_title(title or f"Flux density at {sol.torque:.3g} N·m", loc="left")
        return _finish(fig, save)


def animation(machine, motor_map, current, save, frames=30, mesh="normal", view=None, vmax=2.0, lines=30, fps=15):
    """A GIF of the field as the rotor turns through one electrical period at a q-axis phase current amplitude.
    The field pattern repeats after one electrical period, so the animation loops."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    model = machine.model(mesh)
    per = model.n_interface // machine.pole_pairs
    frames = max(f for f in (60, 30, 20, 15, 12, 10, 6) if f <= frames)
    sols, prev = [], None
    for k in range(0, per, per // frames):
        from .characterize import load_amp_turns
        prev = model.solve(k, load_amp_turns(machine, motor_map, model, current, k), motor_map.magnet_temp, start=prev)
        sols.append(prev)
    mean = float(np.mean([s.torque for s in sols]))
    with _style() as plt:
        fig = plt.figure(figsize=(6.4, 6.4), dpi=100)
        ax = fig.add_axes((0.02, 0.02, 0.96, 0.9))

        def draw(i):
            ax.clear()
            _draw_field(ax, sols[i], view, vmax, lines)
            ax.set_title(f"{current:.3g} A   torque {sols[i].torque:.3f} N·m   mean {mean:.3f} N·m", loc="left", fontsize=10)

        anim = FuncAnimation(fig, draw, frames=len(sols))
        from pathlib import Path
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        anim.save(save, writer=PillowWriter(fps=fps), dpi=100)
        plt.close(fig)
    return sols


def motor_curves(m, save=None):
    """Torque against current, back-EMF waveforms and cogging torque of a simulated MotorMap."""
    with _style() as plt:
        fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
        n = m.winding.effective_turns
        i = np.array(m.at) / n
        ax = axs[0]
        ax.plot(i, m.kt * i, color=MUTED, lw=1.2, ls=(0, (4, 3)), label="No saturation")
        ax.plot(i, m.torque_at(i), color=SERIES[0], marker="o", ms=4, label="Simulated")
        ax.set(xlabel="Phase current amplitude, A", ylabel="Torque, N·m", title="Torque against current", xlim=(0, None), ylim=(0, None))
        ax.legend(loc="upper left")

        ax = axs[1]
        rpm = 1000.0
        th, emf = m.back_emf(rpm)
        for ph in range(3):
            ax.plot(th, emf[:, ph], color=SERIES[ph], label=f"Phase {'ABC'[ph]}")
        ax.set(xlabel="Electrical angle, degrees", ylabel="Volts", title=f"Back-EMF at {rpm:g} rpm", xlim=(0, 360))
        ax.set_xticks(range(0, 361, 60))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)

        ax = axs[2]
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.plot(m.cogging["angle_deg"], np.array(m.cogging["torque"]) * 1e3, color=SERIES[0], marker="o", ms=4)
        ax.set(xlabel="Rotor angle, degrees", ylabel="mN·m",
               title=f"Cogging torque, {m.cogging_peak_to_peak * 1e3:.2g} mN·m peak to peak")
        fig.tight_layout(w_pad=3)
        return _finish(fig, save)


def efficiency_map(actuator, max_rpm=None, max_torque=None, winding_temp=60.0, rated=None, save=None, n=70):
    """Efficiency (bus to shaft) over the torque-speed plane, inside the envelope the bus and current limit allow.
    rated: an optional (torque, rpm) point to mark."""
    a = actuator
    max_rpm = max_rpm or a.no_load_speed() * 1.02
    rpm = np.linspace(max_rpm / n, max_rpm, n)
    envelope = a.torque_speed(rpm, winding_temp=winding_temp)
    max_torque = max_torque or envelope.max() * 1.05
    torque = np.linspace(max_torque / n, max_torque, n)
    eff = np.zeros((n, n))
    for j, r in enumerate(rpm):
        for i, t in enumerate(torque):
            loss = a.losses(t, r, winding_temp)["total"]
            eff[i, j] = 100 * t * r * RPM / (t * r * RPM + loss)
    with _style() as plt:
        fig, ax = plt.subplots(figsize=(7.6, 5.0))
        from matplotlib.patches import Polygon
        stall = a.max_torque(0.0, winding_temp=winding_temp)
        reachable = torque[:, None] <= envelope[None, :]
        top = eff[reachable].max()
        levels = np.arange(5 * math.floor((top - 55) / 5), top, 5)
        region = Polygon(np.column_stack([np.r_[0, 0, rpm, rpm[-1]], np.r_[0, stall, envelope, 0]]), transform=ax.transData)
        cf = ax.contourf(rpm, torque, eff, levels=np.linspace(levels[0], top, 60), cmap=_blues(), extend="min")
        cs = ax.contour(rpm, torque, eff, levels=levels[1:], colors=SURFACE, linewidths=0.9)
        cf.set_clip_path(region)
        cs.set_clip_path(region)
        for label in ax.clabel(cs, fmt="%d %%", fontsize=8, colors=INK):
            x, y = label.get_position()
            label.set_visible(y < 0.92 * np.interp(x, np.r_[0, rpm], np.r_[stall, envelope]))
        ax.plot(np.r_[0, rpm], np.r_[stall, envelope], color=INK, lw=2, label="Limit of bus voltage and current")
        if a.thermal is not None:
            cont = [min(a.continuous_torque(r), e) for r, e in zip(rpm[::6], envelope[::6])]
            ax.plot(rpm[::6], cont, color=INK, lw=1.4, ls=(0, (4, 3)), label="Continuous, 100 °C winding")
        if rated:
            ax.plot(rated[1], rated[0], "o", color=SERIES[1], ms=8, mec=SURFACE, mew=2,
                    label=f"{rated[0]:g} N·m at {rated[1]:g} rpm: {100 * a.efficiency(*rated, winding_temp):.1f} %")
        i, j = np.unravel_index(np.argmax(np.where(reachable, eff, -1.0)), eff.shape)
        ax.plot(rpm[j], torque[i], "D", color=INK, ms=6, mec=SURFACE, mew=1.5, label=f"Peak efficiency {top:.1f} %")
        bar = fig.colorbar(cf, ax=ax, pad=0.02, ticks=levels)
        bar.set_label("Efficiency, %")
        bar.outline.set_visible(False)
        ax.grid(False)
        ax.set(xlabel="Output speed, rpm", ylabel="Output torque, N·m", xlim=(0, max_rpm), ylim=(0, max_torque * 1.02),
               title=f"Efficiency map at {a.bus_voltage:g} V")
        ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.9)
        return _finish(fig, save)


def losses(actuator, rpm, max_torque=None, winding_temp=60.0, measured=None, save=None):
    """Where the power goes at a held speed: loss by cause, and efficiency, against output torque.
    measured: optional Measurements to overlay on the efficiency panel."""
    a = actuator
    max_torque = max_torque or a.max_torque(rpm, winding_temp=winding_temp)
    t = np.linspace(max_torque / 60, max_torque, 60)
    parts = [a.losses(x, rpm, winding_temp) for x in t]
    names = [("copper", "Winding heat"), ("iron", "Iron"), ("gears", "Gears"), ("motor_friction", "Motor friction"), ("constant", "Constant")]
    names = [(k, label) for k, label in names if max(p[k] for p in parts) > 1e-9]
    with _style() as plt:
        fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.2))
        ax = axs[0]
        ax.stackplot(t, [[p[k] for p in parts] for k, _ in names], colors=SERIES[:len(names)],
                     labels=[label for _, label in names], edgecolor=SURFACE, linewidth=1.5)
        ax.set(xlabel="Output torque, N·m", ylabel="Loss, W", title=f"Losses at {rpm:g} rpm", xlim=(0, max_torque), ylim=(0, None))
        ax.legend(loc="upper left", reverse=True)

        ax = axs[1]
        eff = [100 * x * rpm * RPM / (x * rpm * RPM + p["total"]) for x, p in zip(t, parts)]
        ax.plot(t, eff, color=SERIES[0], label="Model")
        if measured is not None:
            ax.plot(measured.torque, 100 * measured.torque * measured.rpm * RPM / measured.bus_power, "o", color=INK,
                    ms=5, mec=SURFACE, mew=1, label="Measured")
            ax.legend(loc="lower right")
        best = int(np.argmax(eff))
        ax.annotate(f"{eff[best]:.1f} % at {t[best]:.1f} N·m", (t[best], eff[best]), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
        ax.set(xlabel="Output torque, N·m", ylabel="Efficiency, %", title=f"Efficiency at {rpm:g} rpm, bus to shaft",
               xlim=(0, max_torque), ylim=(max(0.0, min(eff[5:]) - 10), max(eff) + 6))
        fig.tight_layout(w_pad=3)
        return _finish(fig, save)


def compare(actuators, rpm, max_torque, winding_temp=60.0, measured=None, save=None):
    """Efficiency against torque at a held speed, and torque-speed limits, for several actuators.
    actuators: {name: Actuator}. measured: optional {name: Measurements}."""
    with _style() as plt:
        fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.2))
        t = np.linspace(max_torque / 60, max_torque, 60)
        top_rpm = max(a.no_load_speed() for a in actuators.values()) * 1.03
        speeds = np.linspace(0, top_rpm, 120)
        for k, (name, a) in enumerate(actuators.items()):
            held = np.array([a.max_speed(x, rpm, winding_temp) >= rpm * 0.999 for x in t])
            eff = np.array([100 * a.efficiency(x, rpm, winding_temp) for x in t])
            axs[0].plot(t[held], eff[held], color=SERIES[k], label=name)
            if measured and name in measured:
                d = measured[name]
                axs[0].plot(d.torque, 100 * d.torque * d.rpm * RPM / d.bus_power, "o", color=SERIES[k], ms=5, mec=SURFACE,
                            mew=1, label=f"{name}, measured")
            axs[1].plot(speeds, a.torque_speed(speeds, winding_temp=winding_temp), color=SERIES[k], label=name)
        axs[0].set(xlabel="Output torque, N·m", ylabel="Efficiency, %", title=f"Efficiency at {rpm:g} rpm, bus to shaft", xlim=(0, max_torque))
        axs[0].legend(loc="lower center")
        axs[1].set(xlabel="Output speed, rpm", ylabel="Largest output torque, N·m", title="Torque-speed limit", xlim=(0, top_rpm), ylim=(0, None))
        axs[1].legend(loc="upper right")
        fig.tight_layout(w_pad=3)
        return _finish(fig, save)


def propeller_match(motor_map, prop, bus_voltages, current_limit, winding_temp=60.0, save=None):
    """A motor turning a propeller: electrical power and motor efficiency against thrust, up to full throttle
    at each bus voltage in {label: volts}."""
    from .propeller import _point, full_throttle
    with _style() as plt:
        fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.2))
        tops = {label: full_throttle(motor_map, prop, v, current_limit, winding_temp) for label, v in bus_voltages.items()}
        top = max(tops.values(), key=lambda p: p["rpm"])
        rpm = np.linspace(top["rpm"] * 0.15, top["rpm"], 80)
        pts = [_point(motor_map, prop, r, winding_temp) for r in rpm]
        thrust = np.array([p["thrust_g"] for p in pts])
        axs[0].plot(thrust, [p["electrical_power"] for p in pts], color=SERIES[0])
        axs[1].plot(thrust, [100 * p["efficiency"] for p in pts], color=SERIES[0])
        for k, (label, p) in enumerate(tops.items()):
            for ax, value in ((axs[0], p["electrical_power"]), (axs[1], 100 * p["efficiency"])):
                ax.plot(p["thrust_g"], value, "o", color=SERIES[k + 1], ms=8, mec=SURFACE, mew=2,
                        label=f"{label} full throttle: {p['thrust_g']:.0f} g, {p['rpm']:.0f} rpm, {p['electrical_power']:.0f} W")
        axs[0].set(xlabel="Thrust, g", ylabel="Electrical power into the motor, W", title="Power against thrust", xlim=(0, None), ylim=(0, None))
        axs[0].legend(loc="upper left", fontsize=8)
        axs[1].set(xlabel="Thrust, g", ylabel="Motor efficiency, %", title="Motor efficiency against thrust", xlim=(0, None))
        fig.tight_layout(w_pad=3)
        return _finish(fig, save)
