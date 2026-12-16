"""Lumped thermal model: winding -> stator iron -> housing -> still air.

Absolute temperatures are rough until the resistances are fitted to a measured warm-up.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass


def still_air(t_surface, t_ambient, size, emissivity=0.85):
    """Heat transfer coefficient (W/m2 K) from a surface of characteristic size `size` (m) to still air:
    natural convection (Churchill-Chu, horizontal cylinder) plus radiation."""
    dt = max(t_surface - t_ambient, 0.5)
    tf = (t_surface + t_ambient) / 2 + 273.15
    ra = 9.81 / tf * dt * size ** 3 / (1.8e-5 * 2.55e-5)
    nu = (0.6 + 0.387 * ra ** (1 / 6) / (1 + (0.559 / 0.71) ** (9 / 16)) ** (8 / 27)) ** 2
    return nu * 0.028 / size + emissivity * 5.67e-8 * 4 * tf ** 3


def _as_function(loss: float | Callable[[float], float]) -> Callable[[float], float]:
    if callable(loss):
        return loss
    return lambda t: float(loss)


@dataclass
class ThermalNetwork:
    """body_diameter, body_length: the housing, mm. plate: (width, height) in mm of a plate it is bolted to, or None.
    Resistances in K/W, heat capacities in J/K."""
    body_diameter: float
    body_length: float
    winding_to_stator: float = 0.55
    stator_to_housing: float = 1.8
    plate: tuple | None = None
    fin_efficiency: float = 0.85
    ambient: float = 25.0
    winding_capacity: float = 10.0
    stator_capacity: float = 20.0
    housing_capacity: float = 180.0

    def to_ambient(self, t_housing):
        """Conductance from the housing to the air, W/K."""
        d, l = self.body_diameter * 1e-3, self.body_length * 1e-3
        g = still_air(t_housing, self.ambient, d) * (math.pi * d * l + 2 * math.pi * (d / 2) ** 2)
        if self.plate:
            w, h = self.plate[0] * 1e-3, self.plate[1] * 1e-3
            g += self.fin_efficiency * still_air(t_housing, self.ambient, max(w, h)) * 2 * w * h
        return g

    def steady(self, copper_loss, iron_loss=0.0, housing_loss=0.0):
        """Steady temperatures (winding, stator, housing). copper_loss is a number or a function of winding
        temperature; iron_loss enters at the stator, housing_loss (gears, electronics) at the housing."""
        p_cu_at = _as_function(copper_loss)
        tw = th = ts = 60.0
        for _ in range(400):
            p_cu = p_cu_at(tw)
            th_new = self.ambient + (p_cu + iron_loss + housing_loss) / self.to_ambient(th)
            th = 0.5 * th + 0.5 * th_new
            ts = th + (p_cu + iron_loss) * self.stator_to_housing
            tw_new = ts + p_cu * self.winding_to_stator
            if abs(tw_new - tw) < 1e-4 and abs(th_new - th) < 1e-4:
                break
            tw = 0.5 * tw + 0.5 * min(tw_new, 400.0)
        return tw, ts, th

    def time_to(self, limit, copper_loss, iron_loss=0.0, housing_loss=0.0, start=None, t_max=600.0, dt=0.002):
        """Seconds until the winding reaches `limit` C from a uniform start temperature (t_max if it never does)."""
        p_cu_at = _as_function(copper_loss)
        tw = ts = th = self.ambient if start is None else start
        t = 0.0
        while tw < limit and t < t_max:
            q_ws, q_sh = (tw - ts) / self.winding_to_stator, (ts - th) / self.stator_to_housing
            tw += dt * (p_cu_at(tw) - q_ws) / self.winding_capacity
            ts += dt * (q_ws + iron_loss - q_sh) / self.stator_capacity
            th += dt * (q_sh + housing_loss - (th - self.ambient) * self.to_ambient(th)) / self.housing_capacity
            t += dt
        return t
