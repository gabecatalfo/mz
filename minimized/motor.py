"""Machines: a cross-section plus a winding, ready to simulate. Lengths in millimeters.

Override Outrunner's `lamination()`, `coil_side()` or `magnets()` to change a tooth or magnet shape, or
take the whole cross-section from CAD with Motor.from_step.
"""
import math
from dataclasses import dataclass, field

from .fea import Model
from .geometry import (
    Annulus,
    CoilSide,
    Disk,
    Geometry,
    Rect,
    Region,
    Shape,
    polygon,
    ring_sector,
    union,
)
from .materials import COPPER, M270_35A, N48SH, STEEL_1010, Magnet, Material, Steel
from .winding import Winding, layout_string, tooth_wound, winding_factor


class Machine:
    """A three-phase machine. Subclasses provide `geometry()`, `coil_table` (one (phase, sign) per coil),
    `pole_pairs`, `winding` and `turn_length()`."""
    winding: Winding

    @property
    def pole_pairs(self) -> int:
        raise NotImplementedError

    def geometry(self) -> Geometry:
        raise NotImplementedError

    @property
    def coil_table(self):
        raise NotImplementedError

    def turn_length(self, coil_side_area_mm2):
        """Mean length of one turn, mm."""
        raise NotImplementedError

    def model(self, mesh="normal") -> Model:
        """The finite-element model. mesh: "coarse", "normal", "fine", a size in mm, or a Mesh."""
        return Model(self.geometry(), mesh)

    def characterize(self, **kw):
        """Run the finite-element sweeps and return a MotorMap. See characterize.characterize."""
        from .characterize import characterize
        return characterize(self, **kw)

    def solve(self, motor_map, current=0.0, step=0, mesh="normal", model=None):
        """The field at a q-axis phase current amplitude, with the rotor turned by `step` interface steps."""
        from .characterize import load_amp_turns
        model = model or self.model(mesh)
        return model.solve(step, load_amp_turns(self, motor_map, model, current, step), motor_map.magnet_temp)


class ToothWound(Machine):
    """A machine with one coil on each tooth."""
    slots: int
    poles: int

    @property
    def pole_pairs(self) -> int:
        return self.poles // 2

    @property
    def coil_table(self):
        return tooth_wound(self.slots, self.pole_pairs)

    @property
    def layout(self):
        return layout_string(self.coil_table)

    @property
    def winding_factor(self):
        return winding_factor(self.coil_table, self.slots, self.pole_pairs)


@dataclass
class Motor(ToothWound):
    """A tooth-wound machine given as finished regions, usually from Motor.from_step."""
    regions: list
    stack: float
    slots: int
    poles: int
    gap_radii: tuple                 # inner and outer radius of the air gap
    outer_radius: float
    tooth_width: float
    window_depth: float              # radial depth of the winding window
    rotor_outside: bool = True
    winding: Winding = field(default_factory=Winding)
    air_margin: float = 9.0

    @classmethod
    def from_step(cls, path, stator, rotor, **kw):
        """Build from a STEP file. See step.motor_from_step."""
        from .step import motor_from_step
        return motor_from_step(path, stator, rotor, **kw)

    @property
    def air_gap(self):
        return self.gap_radii[1] - self.gap_radii[0]

    def turn_length(self, coil_side_area_mm2):
        coil_width = coil_side_area_mm2 / self.window_depth
        return 2 * self.stack + math.pi * (self.tooth_width + coil_width) + self.winding.end_allowance

    def geometry(self):
        r_mid = sum(self.gap_radii) / 2
        return Geometry(self.regions, r_mid, r_mid + self.air_gap / 4, self.outer_radius + self.air_margin,
                        self.stack, self.rotor_outside, self.pole_pairs)


@dataclass
class ArcMagnet:
    """Arc-segment magnet on the bell's bore, magnetized parallel to its center line."""
    thickness: float
    arc: float                 # angle each magnet spans, degrees
    material: Magnet = N48SH


@dataclass
class BarMagnet:
    """Flat rectangular bar magnet, magnetized through its thickness. Its outer corners touch the bell's bore."""
    width: float
    thickness: float
    material: Magnet = N48SH


@dataclass
class Outrunner(ToothWound):
    """Outer-rotor, surface-magnet motor with one coil on each straight tooth.

    From the center outward: yoke, teeth with shoes, air gap, magnets, steel bell.
    """
    slots: int
    poles: int
    stack: float
    stator_inner_radius: float
    stator_outer_radius: float
    yoke_radius: float
    tooth_width: float
    shoe_height: float
    shoe_width: float
    air_gap: float
    magnet: ArcMagnet | BarMagnet
    bell_thickness: float
    slot_liner: float = 0.25         # insulation between coil and iron
    coil_gap: float = 0.15           # half the gap left between neighboring coils on the slot center line
    wedge: float = 0.2               # coil stops this far below the shoes
    lamination_steel: Steel = M270_35A
    bell_steel: Material = STEEL_1010
    winding: Winding = field(default_factory=Winding)
    air_margin: float = 9.0          # air modeled outside the bell

    @property
    def magnet_radii(self):
        """Radius of the magnets' inner face (at its center) and of the bell's bore."""
        r0 = self.stator_outer_radius + self.air_gap
        if isinstance(self.magnet, BarMagnet):
            return r0, math.hypot(r0 + self.magnet.thickness, self.magnet.width / 2)
        return r0, r0 + self.magnet.thickness

    @property
    def outer_radius(self):
        return self.magnet_radii[1] + self.bell_thickness

    @property
    def shoe_radius(self):
        return self.stator_outer_radius - self.shoe_height

    @property
    def window_radii(self):
        """Radial extent of the winding window."""
        return self.yoke_radius + self.slot_liner, self.shoe_radius - self.wedge

    def turn_length(self, coil_side_area_mm2):
        r0, r1 = self.window_radii
        coil_width = coil_side_area_mm2 / (r1 - r0)
        return 2 * self.stack + math.pi * (self.tooth_width + coil_width) + self.winding.end_allowance

    def lamination(self):
        """The stator lamination: yoke ring, teeth and shoes."""
        parts: list[Shape] = [Annulus(self.stator_inner_radius, self.yoke_radius)]
        x0 = self.yoke_radius - 0.2
        for i in range(self.slots):
            a = 360.0 * i / self.slots
            parts.append(Rect(x0, -self.tooth_width / 2, self.shoe_radius + 0.1 - x0, self.tooth_width).rotated(a))
            parts.append(Rect(self.shoe_radius, -self.shoe_width / 2, self.shoe_height + 1.0, self.shoe_width).rotated(a))
        return union(parts) & Disk(self.stator_outer_radius)

    def coil_side(self, side):
        """Outline of one coil side beside the tooth at angle 0; side = +1 or -1 (sign of y)."""
        y0 = self.tooth_width / 2 + self.slot_liner
        half = math.pi / self.slots
        c, s = math.cos(half), math.sin(half)
        r0, r1 = self.window_radii
        r0 = max(r0, (y0 + self.coil_gap * c + 0.12) / s)        # where the slot is too narrow, the window starts higher
        assert r1 > r0, "no room for a coil: the slot is too narrow or too shallow"
        pts = [(math.sqrt(r0 ** 2 - y0 ** 2), y0), (math.sqrt(r1 ** 2 - y0 ** 2), y0),
               (r1 * c + self.coil_gap * s, r1 * s - self.coil_gap * c),
               (r0 * c + self.coil_gap * s, r0 * s - self.coil_gap * c)]
        return polygon([(x, side * y) for x, y in pts])

    def magnets(self):
        """(shape, magnetization direction in degrees) for each magnet, alternating polarity."""
        out = []
        r0, r1 = self.magnet_radii
        for i in range(self.poles):
            a = 360.0 * (i + 0.5) / self.poles
            if isinstance(self.magnet, BarMagnet):
                shape = Rect(r0, -self.magnet.width / 2, self.magnet.thickness, self.magnet.width).rotated(a)
            else:
                shape = ring_sector(r0, r1, a - self.magnet.arc / 2, a + self.magnet.arc / 2)
            out.append((shape, a if i % 2 == 0 else a + 180.0))
        return out

    def geometry(self):
        assert self.poles % 2 == 0
        regions = [Region("lamination", self.lamination(), self.lamination_steel, "stator")]
        for k in range(self.slots):
            a = 360.0 * k / self.slots
            for side in (1, -1):
                regions.append(Region(f"coil {k}{'+' if side > 0 else '-'}", self.coil_side(side).rotated(a),
                                      COPPER, "stator", coil=CoilSide(k, side)))
        r_bore = self.magnet_radii[1]
        regions.append(Region("bell", Annulus(r_bore, self.outer_radius), self.bell_steel, "rotor"))
        for i, (shape, direction) in enumerate(self.magnets()):
            regions.append(Region(f"magnet {i}", shape, self.magnet.material, "rotor", magnetization=direction))
        r_mid = self.stator_outer_radius + self.air_gap / 2
        return Geometry(regions, r_mid, r_mid + self.air_gap / 4, self.outer_radius + self.air_margin,
                        self.stack, rotor_outside=True, pole_pairs=self.pole_pairs)
