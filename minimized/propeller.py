"""Propeller loads from thrust and power coefficients, which are inputs, not simulated.

thrust = ct rho n^2 D^4,  power = cp rho n^3 D^5   (n in revolutions per second, D in meters)
"""
import math
from dataclasses import dataclass

RPM = 2 * math.pi / 60
G = 9.80665


@dataclass
class Propeller:
    diameter: float            # meters
    ct: float
    cp: float
    air_density: float = 1.225

    @classmethod
    def inches(cls, diameter, ct, cp, air_density=1.225):
        return cls(diameter * 0.0254, ct, cp, air_density)

    def thrust(self, rpm):
        """Newtons."""
        return self.ct * self.air_density * (rpm / 60) ** 2 * self.diameter ** 4

    def power(self, rpm):
        """Shaft watts."""
        return self.cp * self.air_density * (rpm / 60) ** 3 * self.diameter ** 5

    def torque(self, rpm):
        return self.power(rpm) / (rpm * RPM) if rpm else 0.0

    def rpm_for_thrust(self, thrust):
        return 60 * math.sqrt(thrust / (self.ct * self.air_density * self.diameter ** 4))


def _point(motor, prop, rpm, winding_temp):
    p = motor.operating_point(prop.torque(rpm), rpm, winding_temp)
    p["thrust_N"] = prop.thrust(rpm)
    p["thrust_g"] = p["thrust_N"] / G * 1000
    p["g_per_W"] = p["thrust_g"] / p["electrical_power"] if p["electrical_power"] else 0.0
    return p


def at_thrust(motor, prop, thrust, winding_temp=60.0):
    """Operating point of a MotorMap turning `prop` at a thrust in newtons (e.g. hover)."""
    return _point(motor, prop, prop.rpm_for_thrust(thrust), winding_temp)


def full_throttle(motor, prop, bus_voltage, current_limit, winding_temp=60.0):
    """Operating point with the whole bus voltage applied: the speed where the torque the motor can still make
    equals the torque the propeller needs. Losses in the speed controller are not included."""
    lo, hi = 0.0, motor.no_load_speed(bus_voltage)
    for _ in range(50):
        mid = (lo + hi) / 2
        if motor.max_torque(mid, bus_voltage, current_limit, winding_temp) >= prop.torque(mid):
            lo = mid
        else:
            hi = mid
    p = _point(motor, prop, lo, winding_temp)
    p["current_limited"] = p["current"] >= current_limit * 0.999
    return p
