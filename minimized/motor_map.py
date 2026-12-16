"""MotorMap: a motor's electrical and loss behavior, from finite-element sweeps or from a data sheet.

Currents and voltages are phase amplitudes of the equivalent wye winding; torque is at the motor shaft in N.m;
speed in rpm. Field-oriented control with no d-axis current.
"""
import json
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .winding import Winding

RPM = 2 * math.pi / 60


@dataclass
class Calibration:
    """Corrections that bring the simulated motor onto a measured one.

    flux: scales flux linkage and torque per amp.
    resistance: scales winding resistance.
    iron_loss: scales the iron-loss estimate.
    friction: constant drag torque at the motor shaft, N.m.
    viscous: drag torque per speed, N.m per rad/s.
    """
    flux: float = 1.0
    resistance: float = 1.0
    iron_loss: float = 1.0
    friction: float = 0.0
    viscous: float = 0.0


@dataclass
class MotorMap:
    pole_pairs: int
    psi_m: float                      # magnet flux linkage per turn, Wb
    at: list                          # q-axis ampere-turns per coil (first entry 0)
    torque: list                      # mean torque at each level, N.m
    psi_d: list                       # d- and q-axis flux linkage per turn at each level, Wb
    psi_q: list
    winding: Winding = field(default_factory=Winding)
    calibration: Calibration = field(default_factory=Calibration)
    magnet_temp: float = 20.0
    ripple: list | None = None        # peak-to-peak torque ripple at each level, N.m
    torque_dq: list | None = None     # torque from flux linkages (a cross-check on `torque`)
    b_magnet_min: list | None = None  # lowest flux density along the magnets' own direction, T
    b_steel: dict | None = None       # 99th-percentile flux density in each steel region, T
    d_cases: list | None = None       # load cases with d-axis current
    noload: dict | None = None
    cogging: dict | None = None
    iron: list | None = None
    coil_side_area: float | None = None   # mm2
    turn_length: float | None = None      # mm
    coils_per_phase: int | None = None
    stack: float | None = None            # mm
    mesh: dict | None = None
    fingerprint: str | None = None
    r_phase_20: float | None = None       # set for data-sheet motors: phase resistance at 20 C, ohms
    inductance_q: float | None = None     # set for data-sheet motors, H

    @classmethod
    def from_datasheet(cls, pole_pairs, resistance, inductance=0.0, kt=None, kv=None, flux_linkage=None):
        """A linear motor from published figures: per-phase resistance (ohms at 20 C) and inductance (H), and one
        of kt (N.m per amp of phase amplitude), kv (rpm per volt) or flux_linkage (Wb)."""
        if flux_linkage is None:
            flux_linkage = kt / (1.5 * pole_pairs) if kt is not None else 1 / (math.sqrt(3) * pole_pairs * kv * RPM)
        big = 1e6
        return cls(pole_pairs=pole_pairs, psi_m=flux_linkage, at=[0.0, big], torque=[0.0, 1.5 * pole_pairs * flux_linkage * big],
                   psi_d=[flux_linkage, flux_linkage], psi_q=[0.0, inductance * big], r_phase_20=resistance,
                   inductance_q=inductance)

    def with_winding(self, **changes):
        """The same motor rewound, e.g. with_winding(turns=18, wire_diameter=0.5)."""
        return replace(self, winding=replace(self.winding, **changes))

    def with_calibration(self, **changes):
        return replace(self, calibration=replace(self.calibration, **changes))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f)

    @classmethod
    def load(cls, path, winding=None):
        """Read a saved map. Pass `winding` to use it in place of the one the map was saved with."""
        with open(path) as f:
            d = json.load(f)
        d["winding"], d["calibration"] = winding or Winding(**d["winding"]), Calibration(**d["calibration"])
        return cls(**d)

    @property
    def _n(self):
        return self.winding.effective_turns

    def _table(self, i, values):
        return np.interp(np.abs(np.asarray(i, float)) * self._n, self.at, values) * self.calibration.flux

    @property
    def flux_linkage(self):
        """Magnet flux linkage of a phase, Wb."""
        return self._n * self.psi_m * self.calibration.flux

    @property
    def kt(self):
        """Torque per amp of phase current amplitude at low current, N.m/A."""
        return 1.5 * self.pole_pairs * self.flux_linkage

    @property
    def kv(self):
        """Speed constant, rpm per volt: no-load speed over the peak line-to-line voltage (the bus voltage)."""
        return 1 / (math.sqrt(3) * self.pole_pairs * self.flux_linkage * RPM)

    def resistance(self, temp=20.0):
        """Phase resistance, ohms."""
        if self.r_phase_20 is not None:
            r = self.r_phase_20 * (1 + self.winding.alpha * (temp - 20.0))
        else:
            r = self.winding.phase_resistance(self.coils_per_phase, self.turn_length, self.coil_side_area, temp)
        return r * self.calibration.resistance

    @property
    def lq(self):
        """q-axis inductance at low current, H."""
        return self.psi_q[1] / self.at[1] * self._n ** 2 * self.calibration.flux

    @property
    def ld(self):
        """d-axis inductance, H (from the case with d-axis current only; lq if there is none)."""
        for c in self.d_cases or []:
            if c["at_q"] == 0:
                return (c["psi_d"] - self.psi_m) / c["at_d"] * self._n ** 2 * self.calibration.flux
        return self.lq

    @property
    def wire_diameter(self):
        """Bare diameter of a single round wire with this winding's copper area, mm."""
        return 2 * math.sqrt(self.winding.copper_area(self.coil_side_area) / math.pi)

    @property
    def copper_mass(self):
        """Mass of copper in the winding, kg."""
        assert self.coils_per_phase and self.turn_length and self.coil_side_area, "needs a simulated motor"
        return 3 * self.coils_per_phase * self.winding.turns * self.winding.copper_area(self.coil_side_area) * 1e-6 \
            * self.turn_length * 1e-3 * 8960.0

    def turns_for_kv(self, kv):
        """Turns per coil (not rounded) that would give a speed constant of `kv` rpm per volt."""
        return self.winding.turns * self.kv / kv

    @property
    def cogging_peak_to_peak(self):
        return float(np.ptp(self.cogging["torque"])) if self.cogging and self.cogging["torque"] else None

    def back_emf(self, rpm):
        """(electrical angle in degrees, phase back-EMF in volts at this speed) from the no-load sweep."""
        assert self.noload, "needs a simulated motor"
        th = np.radians(self.noload["theta_e_deg"])
        psi = np.array(self.noload["psi"]) * self._n * self.calibration.flux
        dpsi = (np.roll(psi, -1, axis=0) - np.roll(psi, 1, axis=0)) / (2 * (th[1] - th[0]))
        return np.degrees(th), -dpsi * self.pole_pairs * rpm * RPM

    def drag(self, rpm):
        """Friction torque at the shaft (from the calibration), N.m."""
        return self.calibration.friction + self.calibration.viscous * abs(rpm) * RPM

    def torque_at(self, current, rpm=0.0):
        """Shaft torque at a phase current amplitude."""
        return self._table(current, self.torque) - self.drag(rpm)

    def current_at(self, torque, rpm=0.0):
        """Phase current amplitude for a shaft torque."""
        t = (np.asarray(torque, float) + self.drag(rpm)) / self.calibration.flux
        return np.interp(t, self.torque, self.at) / self._n

    def voltage_at(self, current, rpm, winding_temp=20.0):
        """Phase voltage amplitude needed to hold a current at a speed."""
        we = self.pole_pairs * rpm * RPM
        vd = -we * self._n * self._table(current, self.psi_q)
        vq = self.resistance(winding_temp) * current + we * self._n * self._table(current, self.psi_d)
        return np.hypot(vd, vq)

    def max_current(self, rpm, bus_voltage, current_limit, winding_temp=20.0, modulation=1.0):
        """Largest current the bus can push at this speed. modulation 1.0 is space-vector modulation's limit."""
        i = np.linspace(0, current_limit, 600)
        ok = self.voltage_at(i, rpm, winding_temp) <= bus_voltage / math.sqrt(3) * modulation
        return float(i[ok].max()) if ok.any() else 0.0

    def max_torque(self, rpm, bus_voltage, current_limit, winding_temp=20.0, modulation=1.0):
        return float(self.torque_at(self.max_current(rpm, bus_voltage, current_limit, winding_temp, modulation), rpm))

    def no_load_speed(self, bus_voltage, modulation=1.0):
        """Speed at which the back-EMF uses the whole bus, rpm (ignoring friction)."""
        return bus_voltage / math.sqrt(3) * modulation / (self.pole_pairs * self.flux_linkage) / RPM

    def copper_loss(self, current, winding_temp=20.0):
        return 1.5 * self.resistance(winding_temp) * np.asarray(current, float) ** 2

    def iron_loss(self, rpm):
        """Stator iron loss from the no-load peak flux densities, W. Zero for data-sheet motors."""
        f = self.pole_pairs * abs(rpm) / 60
        w = sum(r["B2_volume"] * r["density"] * (r["kh"] * f + r["ke"] * f * f) for r in self.iron or [] if r["part"] == "stator")
        return w * self.calibration.iron_loss * self.calibration.flux ** 2

    def operating_point(self, torque, rpm, winding_temp=20.0):
        """Everything at one shaft torque and speed."""
        i = float(self.current_at(torque, rpm))
        w = rpm * RPM
        p = {"torque": torque, "rpm": rpm, "current": i, "voltage": float(self.voltage_at(i, rpm, winding_temp)),
             "copper_loss": float(self.copper_loss(i, winding_temp)), "iron_loss": float(self.iron_loss(rpm)),
             "friction_loss": float(self.drag(rpm) * abs(w)), "shaft_power": torque * w}
        p["loss"] = p["copper_loss"] + p["iron_loss"] + p["friction_loss"]
        p["electrical_power"] = p["shaft_power"] + p["loss"]
        p["efficiency"] = p["shaft_power"] / p["electrical_power"] if p["electrical_power"] > 0 else 0.0
        return p

    def report(self):
        """The motor's measurements as a printable table."""
        from .report import motor_report
        return motor_report(self)

    def summary(self):
        s = {"kt_Nm_per_A": self.kt, "kv_rpm_per_V": self.kv, "flux_linkage_mWb": self.flux_linkage * 1e3,
             "phase_resistance_ohm_20C": self.resistance(20.0), "Ld_uH": self.ld * 1e6, "Lq_uH": self.lq * 1e6,
             "pole_pairs": self.pole_pairs, "magnet_temp_C": self.magnet_temp}
        if self.coil_side_area:
            s.update(turns_per_coil=self.winding.turns, wire_diameter_mm=self.wire_diameter,
                     fill=self.winding.fill_factor(self.coil_side_area))
        if self.cogging_peak_to_peak is not None:
            s["cogging_pk_pk_mNm"] = self.cogging_peak_to_peak * 1e3
        for r in self.iron or []:
            s[f"B_peak_{r['name']}_T"] = r["B_peak_p99"]
        return s
