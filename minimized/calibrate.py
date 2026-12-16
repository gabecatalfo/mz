"""Fit a model's uncertain numbers (flux, resistance, friction, gear and constant losses) to measurements.

Fit only as many numbers as the data can tell apart: two losses that scale the same way cannot be separated.
"""
import csv
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares

if TYPE_CHECKING:
    from .actuator import Actuator

RPM = 2 * math.pi / 60

# name -> (where it lives, attribute, lower bound, upper bound)
PARAMETERS = {
    "flux": ("calibration", "flux", 0.6, 1.3),
    "resistance": ("calibration", "resistance", 0.5, 3.0),
    "iron_loss": ("calibration", "iron_loss", 0.0, 10.0),
    "friction": ("calibration", "friction", 0.0, np.inf),
    "viscous": ("calibration", "viscous", 0.0, np.inf),
    "gear_efficiency": ("gearbox", "efficiency", 0.3, 1.0),
    "gear_drag": ("gearbox", "drag", 0.0, np.inf),
    "constant_loss": ("actuator", "constant_loss", 0.0, np.inf),
}


@dataclass
class Measurements:
    """Dynamometer points: output torque (N.m), output speed (rpm) and electrical power into the drive (W).
    winding_temp: winding temperature during the run, C (one number or one per point)."""
    torque: Any
    rpm: Any
    bus_power: Any
    winding_temp: Any = 60.0

    def __post_init__(self):
        self.torque, self.rpm, self.bus_power = (np.asarray(v, float) for v in (self.torque, self.rpm, self.bus_power))
        self.winding_temp = np.broadcast_to(np.asarray(self.winding_temp, float), self.torque.shape)

    @classmethod
    def from_efficiency(cls, torque, rpm, efficiency, winding_temp=60.0):
        """From an efficiency curve (efficiency as a fraction, bus power in to shaft power out)."""
        torque, rpm = np.asarray(torque, float), np.asarray(rpm, float)
        return cls(torque, rpm, torque * rpm * RPM / np.asarray(efficiency, float), winding_temp)

    @classmethod
    def from_csv(cls, path, torque="torque", rpm="rpm", bus_voltage="bus_voltage", bus_current="bus_current",
                 bus_power=None, winding_temp=None, default_temp=60.0):
        """From a CSV with a header row. Give the column names; bus power is voltage x current unless a
        bus_power column is named."""
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        col = lambda name: np.array([float(r[name]) for r in rows])
        power = col(bus_power) if bus_power else col(bus_voltage) * col(bus_current)
        return cls(col(torque), col(rpm), power, col(winding_temp) if winding_temp else default_temp)

    def where(self, mask):
        return Measurements(self.torque[mask], self.rpm[mask], self.bus_power[mask], self.winding_temp[mask])

    @property
    def loss(self):
        return self.bus_power - self.torque * self.rpm * RPM


def apply(actuator, values):
    """Copy of an Actuator with the named calibration values set."""
    cal, gear, act = {}, {}, {}
    for name, v in values.items():
        where, attr, _, _ = PARAMETERS[name]
        {"calibration": cal, "gearbox": gear, "actuator": act}[where][attr] = float(v)
    motor = actuator.motor.with_calibration(**cal) if cal else actuator.motor
    return replace(actuator, motor=motor, gearbox=replace(actuator.gearbox, **gear), **act)


def current_value(actuator, name):
    where, attr, _, _ = PARAMETERS[name]
    return getattr({"calibration": actuator.motor.calibration, "gearbox": actuator.gearbox, "actuator": actuator}[where], attr)


def predicted_loss(actuator, data):
    return np.array([actuator.losses(t, r, tw)["total"] for t, r, tw in zip(data.torque, data.rpm, data.winding_temp)])


@dataclass
class Fit:
    actuator: "Actuator"
    values: dict
    rms_error: float            # W, model loss against measured loss
    max_error: float
    points: int

    def __str__(self):
        vals = ", ".join(f"{k} = {v:.4g}" for k, v in self.values.items())
        return f"{vals}; loss matched to {self.rms_error:.2f} W rms ({self.max_error:.2f} W worst) over {self.points} points"


def fit(actuator, data, free=("gear_efficiency", "constant_loss"), start=None):
    """Adjust the parameters named in `free` so the actuator's loss matches `data`.
    For a bare motor, wrap it as Actuator(motor). Returns a Fit; its .actuator is the calibrated model."""
    free = list(free)
    if len(data.torque) < len(free):
        raise ValueError(f"{len(free)} parameters cannot be fitted to {len(data.torque)} points")
    lo = np.array([PARAMETERS[n][2] for n in free])
    hi = np.array([PARAMETERS[n][3] for n in free])
    x0 = np.array([(start or {}).get(n, current_value(actuator, n)) for n in free], float)
    x0 = np.clip(x0, lo + 1e-9, np.where(np.isfinite(hi), hi - 1e-9, x0 + 1.0))
    measured = data.loss
    residual = lambda x: predicted_loss(apply(actuator, dict(zip(free, x))), data) - measured
    sol = least_squares(residual, x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 0.1))
    err = residual(sol.x)
    values = dict(zip(free, (float(v) for v in sol.x)))
    return Fit(apply(actuator, values), values, float(np.sqrt(np.mean(err ** 2))), float(np.abs(err).max()), len(err))
