"""Windings: which phase each coil belongs to, and what the coils are wound with."""
import math
from dataclasses import asdict, dataclass

from .materials import COPPER


def tooth_wound(slots, pole_pairs):
    """Phase (0..2) and polarity (+1/-1) of the coil on each tooth of a concentrated (tooth-wound,
    double-layer) three-phase winding: each tooth goes to the phase axis nearest its electrical angle."""
    table = []
    for k in range(slots):
        ang = (pole_pairs * 360.0 * k / slots) % 360
        best = min((abs((ang - (ax + 15) + 180) % 360 - 180), ph, sg)
                   for ph, base in enumerate((0, 120, 240)) for sg, ax in ((1, base), (-1, base + 180)))
        table.append((best[1], best[2]))
    counts = [sum(1 for ph, _ in table if ph == p) for p in range(3)]
    phasors = [sum(sg * complex(math.cos(a), math.sin(a)) for k, (ph, sg) in enumerate(table) if ph == p
                   for a in [math.radians(pole_pairs * 360.0 * k / slots)]) for p in range(3)]
    balanced = len(set(counts)) == 1 and all(
        abs(phasors[p] - phasors[0] * complex(math.cos(2 * math.pi * p / 3), math.sin(2 * math.pi * p / 3))) < 1e-6
        for p in range(3))
    if not balanced or abs(phasors[0]) < 1e-6:
        raise ValueError(f"{slots} slots and {2 * pole_pairs} poles do not make a balanced three-phase tooth winding")
    return table


def winding_factor(table, slots, pole_pairs):
    """Fundamental winding factor of a tooth-wound layout (distribution x pitch)."""
    a = [math.radians(pole_pairs * 360.0 * k / slots) for k in range(slots)]
    dist = abs(sum(sg * complex(math.cos(a[k]), math.sin(a[k])) for k, (ph, sg) in enumerate(table) if ph == 0))
    dist /= sum(1 for ph, _ in table if ph == 0)
    return dist * math.sin(math.pi * pole_pairs / slots)


def layout_string(table):
    return "".join("ABC"[ph] if sg > 0 else "abc"[ph] for ph, sg in table)


@dataclass
class Winding:
    """What each coil is wound with.

    turns: turns per coil.
    fill: copper area / winding-window area, used when wire_diameter is not given.
    wire_diameter (mm), strands: the actual wire; overrides fill.
    parallel_paths: parallel branches per phase.
    connection: "wye" or "delta".
    lead_factor: resistance added by phase leads and the star point.
    end_allowance: straight length added to each turn, mm.
    """
    turns: float = 1
    fill: float = 0.5
    wire_diameter: float | None = None
    strands: int = 1
    parallel_paths: int = 1
    connection: str = "wye"
    lead_factor: float = 1.03
    end_allowance: float = 2.0
    rho_20: float = COPPER.rho_20
    alpha: float = COPPER.alpha

    def __post_init__(self):
        assert self.connection in ("wye", "delta"), self.connection

    @property
    def effective_turns(self):
        """Turns of the equivalent series, wye-connected winding (phase current amplitude x this = ampere-turns per coil)."""
        return self.turns / self.parallel_paths / (math.sqrt(3) if self.connection == "delta" else 1.0)

    def copper_area(self, coil_side_area_mm2):
        """Copper cross-section of one turn, mm2."""
        if self.wire_diameter is not None:
            return self.strands * math.pi * self.wire_diameter ** 2 / 4
        return self.fill * coil_side_area_mm2 / self.turns

    def fill_factor(self, coil_side_area_mm2):
        return self.copper_area(coil_side_area_mm2) * self.turns / coil_side_area_mm2

    def phase_resistance(self, coils_per_phase, turn_length_mm, coil_side_area_mm2, temp_c=20.0):
        """Resistance of one phase of the equivalent wye winding, ohms."""
        coil = self.rho_20 * self.turns * turn_length_mm * 1e-3 / (self.copper_area(coil_side_area_mm2) * 1e-6)
        r = coil * coils_per_phase / self.parallel_paths ** 2 * self.lead_factor
        if self.connection == "delta":
            r /= 3
        return r * (1 + self.alpha * (temp_c - 20.0))

    def to_dict(self):
        return asdict(self)
