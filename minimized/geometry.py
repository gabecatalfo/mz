"""2D cross-section geometry: shapes, and the regions of a machine built from them.

Knows nothing about any particular motor: a machine is a list of Regions.
Lengths in millimeters, angles in degrees counter-clockwise from +x.
"""
import math
from dataclasses import dataclass, field

from .materials import Magnet, Material


class Shape:
    """A closed 2D area. Combine with | (union), & (intersection), - (difference); turn with .rotated()."""

    def __or__(self, other):
        return Boolean("union", self, other)

    def __and__(self, other):
        return Boolean("intersection", self, other)

    def __sub__(self, other):
        return Boolean("difference", self, other)

    def rotated(self, deg):
        return Rotated(self, deg) if deg else self


@dataclass(frozen=True)
class Disk(Shape):
    r: float
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class Annulus(Shape):
    r0: float
    r1: float


@dataclass(frozen=True)
class Rect(Shape):
    """Axis-aligned rectangle from corner (x, y)."""
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class Outline(Shape):
    """A closed outline through `points`. Edge i runs from point i to point i+1; if i is in `arcs`, that
    edge is a circular arc about the center arcs[i] (less than half a turn), otherwise a straight line."""
    points: tuple
    arcs: dict = field(default_factory=dict, hash=False)


def polygon(points):
    return Outline(tuple(points))


def ring_sector(r0, r1, a0, a1):
    """Part of an annulus between angles a0 and a1 (degrees)."""
    p = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for r, a in ((r0, a0), (r0, a1), (r1, a1), (r1, a0))]
    return Outline(tuple(p), {0: (0.0, 0.0), 2: (0.0, 0.0)})


@dataclass(frozen=True)
class Boolean(Shape):
    op: str
    a: Shape
    b: Shape


@dataclass(frozen=True)
class Rotated(Shape):
    shape: Shape
    deg: float


def union(shapes):
    shapes = list(shapes)
    out = shapes[0]
    for s in shapes[1:]:
        out = out | s
    return out


@dataclass
class CoilSide:
    """One side of a coil. `coil` indexes the machine's coils; `direction` is +1 where a positive coil
    current flows out of the page (+z) and -1 where it returns."""
    coil: int
    direction: int


@dataclass
class Region:
    """One piece of the cross-section. Regions must not overlap; everything else is air.

    part: "stator" or "rotor".
    magnetization: for magnets, the direction in degrees, in the part's own frame.
    coil: for conductors that carry winding current.
    """
    name: str
    shape: Shape
    material: Material
    part: str = "stator"
    magnetization: float | None = None
    coil: CoilSide | None = None

    def __post_init__(self):
        assert self.part in ("stator", "rotor"), self.part
        if isinstance(self.material, Magnet):
            assert self.magnetization is not None, f"{self.name}: a magnet needs a magnetization direction"


@dataclass
class Geometry:
    """A rotating machine's cross-section.

    Stator and rotor meet on `interface_radius`, in the middle of the air gap. The torque is measured in a band
    of air from there out to `band_radius`, which no region may enter. The field is zero at `boundary_radius`.
    `depth` is the stack length.
    """
    regions: list
    interface_radius: float
    band_radius: float
    boundary_radius: float
    depth: float
    rotor_outside: bool = True
    pole_pairs: int = 1

    def interface_nodes(self, size):
        """Equally spaced nodes on the interface: a multiple of 60 per electrical period, so the rotor can be
        stepped in whole electrical degrees, and at least fine enough for the mesh size there."""
        per = 60 * self.pole_pairs
        return per * max(1, math.ceil(2 * math.pi * self.interface_radius / (size * per)))

    @property
    def gap_scale(self):
        return 4 * (self.band_radius - self.interface_radius)      # the band is a quarter of the air gap

    def index(self, name):
        return next(i for i, r in enumerate(self.regions) if r.name == name)
