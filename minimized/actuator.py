"""A motor (MotorMap), a gearbox and a supply, seen from the output shaft.

Efficiency is bus power in to shaft power out. With the default Gearbox() this is a direct-drive motor.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .gears import Gearbox
from .motor_map import MotorMap
from .thermal import ThermalNetwork

RPM = 2 * math.pi / 60


@dataclass
class Actuator:
    motor: MotorMap
    gearbox: Gearbox = field(default_factory=Gearbox)
    bus_voltage: float = 24.0
    current_limit: float = 10.0        # phase current amplitude, A
    constant_loss: float = 0.0         # electronics and anything else that does not depend on load, W
    thermal: ThermalNetwork | None = None
    modulation: float = 1.0

    @property
    def ratio(self):
        return self.gearbox.ratio

    @property
    def kt(self):
        """Output torque per amp at low current, before friction."""
        return self.motor.kt * self.ratio * self.gearbox.efficiency

    def current_at(self, torque, rpm=0.0):
        return self.motor.current_at(self.gearbox.motor_torque(np.asarray(torque, float)), rpm * self.ratio)

    def torque_at(self, current, rpm=0.0):
        return self.gearbox.output_torque(self.motor.torque_at(current, rpm * self.ratio))

    def no_load_speed(self):
        return self.motor.no_load_speed(self.bus_voltage, self.modulation) / self.ratio

    def max_torque(self, rpm, current_limit=None, winding_temp=60.0):
        """Largest output torque at an output speed, limited by current and by bus voltage."""
        i = self.motor.max_current(rpm * self.ratio, self.bus_voltage, current_limit or self.current_limit,
                                   winding_temp, self.modulation)
        return max(0.0, float(self.torque_at(i, rpm)))

    def max_speed(self, torque, rpm, winding_temp=60.0):
        """The speed the bus can hold at this torque, up to `rpm`."""
        i = float(self.current_at(torque, rpm))
        fits = lambda s: self.motor.voltage_at(i, s * self.ratio, winding_temp) <= self.bus_voltage / math.sqrt(3) * self.modulation
        if fits(rpm):
            return rpm
        lo, hi = 0.0, rpm
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fits(mid) else (lo, mid)
        return lo

    def losses(self, torque, rpm, winding_temp=60.0):
        """Loss breakdown in watts at an output torque and speed."""
        m = self.motor.operating_point(float(self.gearbox.motor_torque(torque)), rpm * self.ratio, winding_temp)
        out = {"copper": m["copper_loss"], "iron": m["iron_loss"], "motor_friction": m["friction_loss"],
               "gears": float(self.gearbox.loss(torque, rpm)), "constant": self.constant_loss}
        out["total"] = sum(out.values())
        return out

    def operating_point(self, torque, rpm, winding_temp=60.0):
        """Everything at an output torque and (requested) speed. If the bus cannot hold that speed at this
        torque, the point is evaluated at the speed it can hold."""
        rpm = self.max_speed(torque, rpm, winding_temp)
        loss = self.losses(torque, rpm, winding_temp)
        p_out = torque * rpm * RPM
        p_in = p_out + loss["total"]
        return {"torque": torque, "rpm": rpm, "current": float(self.current_at(torque, rpm)), "shaft_power": p_out,
                "bus_power": p_in, "bus_current": p_in / self.bus_voltage, "efficiency": p_out / p_in if p_in > 0 else 0.0,
                "losses": loss}

    def efficiency(self, torque, rpm, winding_temp=60.0):
        return self.operating_point(torque, rpm, winding_temp)["efficiency"]

    def torque_speed(self, rpms, current_limit=None, winding_temp=60.0):
        return np.array([self.max_torque(r, current_limit, winding_temp) for r in rpms])

    def _heat(self, torque, rpm):
        i = float(self.current_at(torque, rpm))
        housing = float(self.gearbox.loss(torque, rpm)) + self.constant_loss + self.motor.drag(rpm * self.ratio) * rpm * self.ratio * RPM
        return (lambda tw: float(self.motor.copper_loss(i, tw))), float(self.motor.iron_loss(rpm * self.ratio)), housing

    def _network(self) -> ThermalNetwork:
        if self.thermal is None:
            raise ValueError("this Actuator has no thermal network: pass thermal=mz.ThermalNetwork(...)")
        return self.thermal

    def temperatures(self, torque, rpm):
        """Steady winding, stator and housing temperatures at a continuous output torque and speed."""
        return self._network().steady(*self._heat(torque, rpm))

    def continuous_torque(self, rpm, winding_limit=100.0):
        """Output torque that brings the winding to `winding_limit` C in steady state."""
        lo, hi = 0.0, float(self.torque_at(self.current_limit, rpm)) * 3
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.temperatures(mid, rpm)[0] < winding_limit else (lo, mid)
        return (lo + hi) / 2

    def time_at_torque(self, torque, winding_limit=120.0, start=None, t_max=600.0):
        """Seconds a stalled actuator can hold a torque before the winding reaches `winding_limit`."""
        cu, _, _ = self._heat(torque, 0.0)
        return self._network().time_to(winding_limit, cu, 0.0, self.constant_loss, start, t_max)

    def report(self, torque, rpm, winding_temp=60.0):
        """The actuator's measurements at a rated output torque and speed, as a printable table."""
        from .report import actuator_report
        return actuator_report(self, torque, rpm, winding_temp)

    def with_calibration(self, **changes):
        """Copy with calibration values changed. Names as in calibrate.PARAMETERS."""
        from .calibrate import apply
        return apply(self, changes)
