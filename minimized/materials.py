"""Materials: soft iron with a B-H curve, permanent magnets, conductors.

Values are typical for each class of material, not a supplier's data sheet.
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

MU0 = 4e-7 * math.pi


class Material:
    """A linear, non-magnetic or weakly magnetic material (air, plastic, aluminum, copper)."""

    def __init__(self, name, mu_r=1.0, density=0.0):
        self.name, self.mu_r, self.density = name, mu_r, density

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"


class Steel(Material):
    """Soft magnetic material described by points on its B-H curve (tesla, A/m).

    stacking: lamination stacking factor.
    kh, ke: iron loss in W/kg = (kh f + ke f^2) B^2, f in Hz, B peak in tesla.
    """

    def __init__(self, name, B, H, stacking=1.0, density=7650.0, kh=0.0, ke=0.0):
        super().__init__(name, density=density)
        B = np.asarray(B, float) * stacking
        H = np.asarray(H, float)
        self.kh, self.ke = kh, ke
        self.Bmax, self.Hmax = B[-1], H[-1]
        self._f = PchipInterpolator(B, H)
        self._df = self._f.derivative()
        self._nu0 = H[1] / B[1]

    def nu(self, B2):
        """Reluctivity H/B and its derivative with respect to B^2, for an array of B^2."""
        B = np.sqrt(np.maximum(B2, 1e-12))
        inside = B <= self.Bmax
        Bc = np.minimum(B, self.Bmax)
        H = np.where(inside, self._f(Bc), self.Hmax + (B - self.Bmax) / MU0)   # fully saturated beyond the table
        dH = np.where(inside, self._df(Bc), 1 / MU0)
        nu = np.where(B < 1e-4, self._nu0, H / B)
        dnu = np.where(B < 1e-4, 0.0, (dH - H / B) / (2 * B * B))
        return nu, dnu


class Magnet(Material):
    """Permanent magnet: remanence at 20 C (tesla), its temperature coefficient (per kelvin), recoil permeability."""

    def __init__(self, name, br_20, tempco=-0.0011, mu_rec=1.05, density=7500.0):
        super().__init__(name, mu_r=mu_rec, density=density)
        self.br_20, self.tempco = br_20, tempco

    def br(self, temp_c=20.0):
        return self.br_20 * (1 + self.tempco * (temp_c - 20.0))


class Conductor(Material):
    """Winding material: resistivity at 20 C (ohm meter), its temperature coefficient, specific heat (J/kg K)."""

    def __init__(self, name, rho_20, alpha, density, specific_heat):
        super().__init__(name, density=density)
        self.rho_20, self.alpha, self.specific_heat = rho_20, alpha, specific_heat

    def rho(self, temp_c=20.0):
        return self.rho_20 * (1 + self.alpha * (temp_c - 20.0))


AIR = Material("air")

# 0.2-0.35 mm non-oriented electrical steel, 96 % stacking
M270_35A = Steel("M270-35A",
                 [0, 0.2, 0.5, 0.8, 1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1],
                 [0, 26, 65, 104, 130, 190, 260, 500, 1400, 3500, 7000, 12000, 20000, 40000, 90000],
                 stacking=0.96, density=7650.0, kh=0.02136, ke=5.29e-5)
# low-carbon steel (AISI 1010 class), for rotor bells and back iron
STEEL_1010 = Steel("AISI 1010",
                   [0, 0.5, 1.0, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2],
                   [0, 250, 500, 700, 1200, 1800, 3000, 5500, 10000, 17000, 28000, 50000, 110000],
                   density=7870.0)

N48SH = Magnet("N48SH", 1.38)
N42 = Magnet("N42", 1.30, tempco=-0.0012)
N35 = Magnet("N35", 1.19, tempco=-0.0012)

COPPER = Conductor("copper", 1.72e-8, 0.00393, 8960.0, 385.0)
