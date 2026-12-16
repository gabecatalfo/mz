"""Gear trains: a ratio-and-efficiency gearbox, and planetary stages with calculated losses and tooth stresses.

The planetary numbers are hand formulas (ISO/TR 14179-2 mesh loss, Lewis bending, Hertz contact), not simulation.
"""
import math
from dataclasses import dataclass, field


@dataclass
class Gearbox:
    """ratio: motor turns per output turn. efficiency: fraction of torque that gets through the meshes.
    drag: constant friction torque referred to the output, N.m."""
    ratio: float = 1.0
    efficiency: float = 1.0
    drag: float = 0.0

    def motor_torque(self, output_torque):
        return (output_torque / self.efficiency + self.drag) / self.ratio

    def output_torque(self, motor_torque):
        return (motor_torque * self.ratio - self.drag) * self.efficiency

    def loss(self, output_torque, output_rpm):
        w = abs(output_rpm) * 2 * math.pi / 60
        return (self.drag + output_torque * (1 / self.efficiency - 1)) * w


@dataclass
class PlanetaryStage:
    """One planetary stage: sun in, ring fixed, carrier out. Lengths in mm, angles in degrees.

    addendum: tooth height above the pitch circle, in modules.
    shift: profile shift of the sun, in modules (the planet gets the opposite).
    bearing_friction, bearing_bore: planet bearing friction coefficient and bore.
    """
    sun: int
    planet: int
    ring: int
    module: float
    face: float
    planets: int = 3
    pressure_angle: float = 20.0
    addendum: float = 1.0
    shift: float = 0.0
    bearing_friction: float = 0.0015
    bearing_bore: float = 3.0

    def __post_init__(self):
        assert self.ring == self.sun + 2 * self.planet, "ring teeth must equal sun + 2 x planet"
        assert (self.sun + self.ring) % self.planets == 0, "planets cannot be equally spaced"

    @property
    def ratio(self):
        return 1 + self.ring / self.sun

    @property
    def center_distance(self):
        return self.module * (self.sun + self.planet) / 2

    def analyze(self, carrier_torque=0.0, friction=0.08):
        """Losses (fractions of the power through the stage) and tooth stresses (MPa) at a carrier torque (N.m).
        friction: tooth friction coefficient; 0.05 to 0.12 is the plausible range for greased steel."""
        zs, zp, zr, m, x, add = self.sun, self.planet, self.ring, self.module, self.shift, self.addendum
        a = math.radians(self.pressure_angle)
        pb = math.pi * m * math.cos(a)
        rs, rp, rr = m * zs / 2, m * zp / 2, m * zr / 2
        ra_s, ra_p, ra_r = rs + (add + x) * m, rp + (add - x) * m, rr - (add + x) * m
        ra_r = max(ra_r, rr * math.cos(a) * 1.002)             # ring tips cannot go inside its base circle
        base = lambda r: r * math.cos(a)
        path = lambda ra, r: math.sqrt(ra ** 2 - base(r) ** 2) - r * math.sin(a)
        e_s, e_p = path(ra_s, rs) / pb, path(ra_p, rp) / pb
        e_r = (rr * math.sin(a) - math.sqrt(ra_r ** 2 - base(rr) ** 2)) / pb
        eps_sp, eps_pr = e_s + e_p, e_p + e_r
        u_sp, u_pr = zp / zs, zr / zp
        h_sp = math.pi * (u_sp + 1) / (zs * u_sp) * (1 - eps_sp + e_s ** 2 + e_p ** 2)
        h_pr = math.pi * (u_pr - 1) / (zp * u_pr) * (1 - eps_pr + e_p ** 2 + e_r ** 2)
        rolling = 1 - 1 / self.ratio
        tooth_loss = rolling * friction * (h_sp + h_pr)
        bearing_loss = rolling * self.bearing_friction * self.bearing_bore / rp
        f_t = carrier_torque * zr / (zr + zs) / (rr / 1000) / self.planets
        lewis = lambda z, s: (0.484 - 2.87 / z) * (1 + 0.6 * s) * (1 + 0.03 * (self.pressure_angle - 20))
        bend = max(f_t / (self.face * m * lewis(zs, x)), f_t / (self.face * m * lewis(zp, -x))) * add
        rho = 1 / (rs * math.sin(a)) + 1 / (rp * math.sin(a))
        contact = 0.418 * math.sqrt(f_t / math.cos(a) * 206000 / self.face * rho)
        return {"ratio": self.ratio, "contact_ratio_sun_planet": eps_sp, "contact_ratio_planet_ring": eps_pr,
                "tooth_loss": tooth_loss, "bearing_loss": bearing_loss, "efficiency": 1 - tooth_loss - bearing_loss,
                "tooth_force_N": f_t, "bending_MPa": bend, "contact_MPa": contact}


@dataclass
class Planetary:
    """Planetary stages in series, motor side first."""
    stages: list = field(default_factory=list)

    @property
    def ratio(self):
        return math.prod(s.ratio for s in self.stages)

    def analyze(self, output_torque=0.0, friction=0.08):
        out, t = [], output_torque
        for s in reversed(self.stages):                        # the last stage carries the output torque
            out.append(s.analyze(t, friction))
            t /= s.ratio
        return out[::-1]

    def efficiency(self, friction=0.08):
        return math.prod(r["efficiency"] for r in self.analyze(0.0, friction))

    def gearbox(self, friction=0.08, drag=0.0):
        """The equivalent Gearbox with the calculated mesh efficiency."""
        return Gearbox(self.ratio, self.efficiency(friction), drag)
