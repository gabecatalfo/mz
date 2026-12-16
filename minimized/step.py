"""Machines from CAD: slices a STEP file into a cross-section and winds its slots. Uses gmsh, like mesh.py.

Lengths in millimeters. The shaft axis must pass through `center` along `axis`.
"""
import fnmatch
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .geometry import Annulus, CoilSide, Outline, Rect, Region, Shape, union
from .materials import COPPER, Magnet, Steel
from .mesh import _build

ARC_STEP = math.pi / 3
CURVE_SAMPLES = 48


@contextmanager
def _gmsh():
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        yield gmsh
    finally:
        gmsh.finalize()


def _circle(p):
    """Center of the circle through the sampled points, or None if they are not on one."""
    a, b, c = p[0], p[len(p) // 3], p[2 * len(p) // 3]
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    scale = np.ptp(p, axis=0).max()
    if abs(d) < 1e-9 * scale ** 2:
        return None
    sq = (p[[0, len(p) // 3, 2 * len(p) // 3]] ** 2).sum(1)
    cx = (sq[0] * (b[1] - c[1]) + sq[1] * (c[1] - a[1]) + sq[2] * (a[1] - b[1])) / d
    cy = (sq[0] * (c[0] - b[0]) + sq[1] * (a[0] - c[0]) + sq[2] * (b[0] - a[0])) / d
    r = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
    return (float(cx), float(cy)) if np.ptp(r) < 1e-6 * max(1.0, r.mean()) else None


def _edge(gmsh, curve):
    """Points along a curve and, for each segment between them, the arc center or None for a straight line."""
    t0, t1 = (float(v[0]) for v in gmsh.model.getParametrizationBounds(1, curve))

    def at(n):
        return np.asarray(gmsh.model.getValue(1, curve, list(np.linspace(t0, t1, n + 1)))).reshape(-1, 3)[:, :2]

    if gmsh.model.getType(1, curve) == "Line":
        return at(1), [None]
    p = at(CURVE_SAMPLES)
    center = _circle(p)
    if center is None:
        return p, [None] * CURVE_SAMPLES
    turn = np.diff(np.unwrap(np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])))
    n = max(1, math.ceil(abs(turn.sum()) / ARC_STEP))
    return at(n), [center] * n


def _loop(gmsh, curves):
    edges = [_edge(gmsh, int(c)) for c in curves]

    def near(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6

    if len(edges) > 1 and not any(near(edges[0][0][-1], q) for p, _ in edges[1:] for q in (p[0], p[-1])):
        edges[0] = (edges[0][0][::-1], edges[0][1][::-1])
    chain, rest = [edges[0]], edges[1:]
    while rest:
        end = chain[-1][0][-1]
        for i, (p, c) in enumerate(rest):
            if near(end, p[0]) or near(end, p[-1]):
                chain.append((p, c) if near(end, p[0]) else (p[::-1], c[::-1]))
                del rest[i]
                break
        else:
            raise ValueError("the outline of a part is not closed")
    points, arcs = [], {}
    for p, c in chain:
        for i, center in enumerate(c):
            if near(p[i], p[i + 1]):
                continue
            if center is not None:
                arcs[len(points)] = center
            points.append((float(p[i][0]), float(p[i][1])))
    return Outline(tuple(points), arcs)


def _samples(outline, per=16):
    """Points along an outline, arcs included."""
    pts = np.asarray(outline.points)
    out = []
    for i, a in enumerate(pts):
        b = pts[(i + 1) % len(pts)]
        t = np.linspace(0, 1, per, endpoint=False)[:, None]
        if i in outline.arcs:
            c = np.asarray(outline.arcs[i])
            a0, a1 = np.arctan2(*(a - c)[::-1]), np.arctan2(*(b - c)[::-1])
            ang = a0 + ((a1 - a0 + math.pi) % (2 * math.pi) - math.pi) * t
            out.append(c + np.hypot(*(a - c)) * np.hstack([np.cos(ang), np.sin(ang)]))
        else:
            out.append(a + (b - a) * t)
    return np.vstack(out)


def _area(p):
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _has_origin(p):
    ang = np.arctan2(p[:, 1], p[:, 0])
    return abs(np.sum((np.diff(np.r_[ang, ang[0]]) + math.pi) % (2 * math.pi) - math.pi)) > math.pi


@dataclass
class Face:
    """One closed area of a part in the slicing plane."""
    shape: Shape
    area: float
    r_min: float
    r_max: float
    angle: float              # of its centroid, degrees
    boundary: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 2)))


def _face(gmsh, tag):
    loops = [_loop(gmsh, c) for c in gmsh.model.occ.getCurveLoops(tag)[1]]
    pts = [_samples(o) for o in loops]
    outer = int(np.argmax([abs(_area(p)) for p in pts]))
    holes = [o for i, o in enumerate(loops) if i != outer]
    r = np.hypot(*np.vstack(pts).T)
    solid_center = _has_origin(pts[outer]) and not any(_has_origin(p) for i, p in enumerate(pts) if i != outer)
    cx, cy, _ = gmsh.model.occ.getCenterOfMass(2, tag)
    return Face(loops[outer] - union(holes) if holes else loops[outer], float(gmsh.model.occ.getMass(2, tag)),
                0.0 if solid_center else float(r.min()), float(r.max()), math.degrees(math.atan2(cy, cx)) % 360.0, pts[outer])


@dataclass
class Solid:
    """One part of the STEP file, cut by the slicing plane."""
    name: str
    faces: list
    z0: float
    z1: float

    @property
    def shape(self):
        return union(f.shape for f in self.faces)

    @property
    def area(self):
        return sum(f.area for f in self.faces)

    @property
    def r_min(self):
        return min(f.r_min for f in self.faces)

    @property
    def r_max(self):
        return max(f.r_max for f in self.faces)


@dataclass
class Section:
    """The cross-section of a STEP file at height `z`: every part the plane cuts."""
    solids: list
    z: float
    path: str = ""

    def select(self, pattern):
        """Parts whose name matches `pattern` (shell wildcards, any case)."""
        found = [s for s in self.solids if fnmatch.fnmatch(s.name.lower(), pattern.lower())]
        if not found:
            raise KeyError(f"no part named {pattern!r} is cut at z = {self.z:g} mm; parts there: "
                           + _listing([s.name for s in self.solids]))
        return found

    def __str__(self):
        rows = [("Part", "Inner r, mm", "Outer r, mm", "Area, mm2", "Height, mm")]
        rows += [(s.name, f"{s.r_min:.2f}", f"{s.r_max:.2f}", f"{s.area:.1f}", f"{s.z0:.1f} to {s.z1:.1f}") for s in self.solids]
        width = [max(len(r[i]) for r in rows) for i in range(5)]
        title = f"{os.path.basename(self.path)} at z = {self.z:g} mm"
        lines = ["  " + r[0].ljust(width[0]) + "".join(c.rjust(w + 3) for c, w in zip(r[1:], width[1:])) for r in rows]
        return "\n".join([title, "=" * len(title), *lines])

    def motor(self, stator, rotor, **kw):
        """A Motor from this section. See motor_from_step."""
        return _motor(self, stator, rotor, **kw)


def _listing(names, most=40):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _short_names(names):
    out, seen = [], {}
    for i, n in enumerate(names):
        n = n.rstrip("/").split("/")[-1] or f"solid {i + 1}"
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} {seen[n]}")
    return out


def read_step(path, z=None, axis="z", center=(0.0, 0.0)):
    """Slice a STEP file across the shaft.

    z: height of the slicing plane along the shaft; a part name (wildcards allowed) to slice at that part's
    mid-height; or None for the middle of the whole model. axis: the shaft direction, "x", "y" or "z".
    center: where the shaft axis crosses the slicing plane.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with _gmsh() as gmsh:
        occ = gmsh.model.occ
        gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
        ents = occ.importShapes(path)
        occ.synchronize()
        dim = 3 if gmsh.model.getEntities(3) else 2
        tags = [t for _, t in gmsh.model.getEntities(dim)]
        if not tags:
            raise ValueError(f"{path} has no solids or faces")
        names = _short_names([gmsh.model.getEntityName(dim, t) for t in tags])
        if axis == "x":
            occ.rotate(ents, 0, 0, 0, 0, 1, 0, -math.pi / 2)
        elif axis == "y":
            occ.rotate(ents, 0, 0, 0, 1, 0, 0, math.pi / 2)
        occ.translate(ents, -center[0], -center[1], 0)
        occ.synchronize()
        boxes = np.array([gmsh.model.getBoundingBox(dim, t) for t in tags])
        if isinstance(z, str):
            hit = [b for n, b in zip(names, boxes) if fnmatch.fnmatch(n.lower(), z.lower())]
            if not hit:
                raise KeyError(f"no part named {z!r}; parts: " + _listing(names))
            z = float(np.mean([(b[2] + b[5]) / 2 for b in hit]))
        elif z is None:
            z = float((boxes[:, 2].min() + boxes[:, 5].max()) / 2)
        cut = []
        if dim == 3:
            reach = 2 * float(np.abs(boxes[:, [0, 1, 3, 4]]).max()) + 1
            for t, name, b in zip(tags, names, boxes):
                if b[2] < z < b[5]:
                    plane = occ.addRectangle(-reach, -reach, z, 2 * reach, 2 * reach)
                    made, _ = occ.intersect([(3, t)], [(2, plane)], removeObject=False, removeTool=True)
                    cut.append((name, [f for d, f in made if d == 2], b))
        else:
            cut = [(name, [t], b) for t, name, b in zip(tags, names, boxes)]
        occ.synchronize()
        solids = [Solid(name, [_face(gmsh, f) for f in faces], float(b[2]), float(b[5])) for name, faces, b in cut if faces]
    return Section(solids, float(z), path)


def _slot_width(boundary, angle, radii):
    """Width of a slot (mm of arc) at each radius, from its sampled boundary."""
    r = np.hypot(boundary[:, 0], boundary[:, 1])
    a = (np.arctan2(boundary[:, 1], boundary[:, 0]) - math.radians(angle) + math.pi) % (2 * math.pi) - math.pi
    r2, a2 = np.roll(r, -1), np.roll(a, -1)
    out = np.zeros(len(radii))
    for i, q in enumerate(radii):
        m = (r - q) * (r2 - q) <= 0
        if m.sum() >= 2:
            t = np.where(r2[m] != r[m], (q - r[m]) / np.where(r2[m] != r[m], r2[m] - r[m], 1.0), 0.0)
            cross = a[m] + t * (a2[m] - a[m])
            out[i] = q * (cross.max() - cross.min())
    return out


def _wind(lamination, r_in, r_out, gap_outside, liner, coil_gap, wedge):
    """Find the slots of a lamination and put a coil side in each half.

    Returns (coil regions, tooth width, window depth). Coil k is on the tooth between slot k-1 and slot k,
    counting counter-clockwise.
    """
    with _gmsh() as gmsh:
        occ = gmsh.model.occ
        pieces, _ = occ.cut(_build(occ, Annulus(r_in, r_out)), _build(occ, lamination))
        occ.synchronize()
        r_gap = r_out if gap_outside else r_in
        slots = []
        for _, t in pieces:
            f = _face(gmsh, t)
            if f.area > 1e-3 and min(abs(f.r_max - r_gap), abs(f.r_min - r_gap)) < 1e-3:
                slots.append((t, f))
        if len(slots) < 3:
            raise ValueError("found no slots open to the air gap in the stator")
        slots.sort(key=lambda s: s[1].angle)
        inset = []
        for t, f in slots:
            if liner <= 0:
                inset.append(f)
                continue
            loop = int(occ.getCurveLoops(t)[0][0])
            for sign in (-1, 1):
                curves = [c for _, c in occ.offsetCurve(loop, sign * liner)]
                face = occ.addPlaneSurface([occ.addCurveLoop(curves)])
                occ.synchronize()
                if occ.getMass(2, face) < f.area:
                    break
            inset.append(_face(gmsh, face))

    n = len(slots)
    f0 = slots[0][1]
    depth = f0.r_max - f0.r_min
    grid = np.linspace(f0.r_min + 0.01 * depth, f0.r_max - 0.01 * depth, 400)
    if gap_outside:
        grid = grid[::-1]                                   # from the gap toward the slot bottom
    width = _slot_width(f0.boundary, f0.angle, grid)
    opening, widest = width[0], width.max()
    r_shoe = r_gap
    if widest - opening > 0.15 * widest:
        r_shoe = float(grid[np.argmax(width > opening + 0.5 * (widest - opening))])
    sign = -1 if gap_outside else 1
    r_top = r_shoe + sign * max(wedge, liner if r_shoe == r_gap else 0.0)
    r_bottom = (f0.r_min if gap_outside else f0.r_max) - sign * liner
    lo, hi = sorted((r_top, r_bottom))
    if hi - lo < 0.2:
        raise ValueError("no room for a coil: the slot is too shallow")
    r_mid = (lo + hi) / 2
    tooth_width = 2 * math.pi * r_mid / n - float(_slot_width(f0.boundary, f0.angle, np.array([r_mid]))[0])
    window, reach = Annulus(lo, hi), 2 * r_out
    regions = []
    for k in range(n):
        for side, j in ((1, k), (-1, (k - 1) % n)):
            half = Rect(0, -reach, reach, reach - coil_gap) if side > 0 else Rect(0, coil_gap, reach, reach)
            shape = inset[j].shape & window & half.rotated(slots[j][1].angle)
            regions.append(Region(f"coil {k}{'+' if side > 0 else '-'}", shape, COPPER, "stator", coil=CoilSide(k, side)))
    return regions, tooth_width, hi - lo


def _motor(section, stator, rotor, stack=None, winding=None, slot_liner=0.25, coil_gap=0.15, wedge=0.2, air_margin=9.0):
    from .motor import Motor
    from .winding import Winding

    def parts(spec):
        return [(s, material) for pattern, material in spec.items() for s in section.select(pattern)]

    fixed, moving = parts(stator), parts(rotor)
    magnets = [(s, m) for s, m in moving if isinstance(m, Magnet)]
    if not magnets:
        raise ValueError("the rotor has no magnets: give at least one part a Magnet material")
    iron = [s for s, m in fixed if isinstance(m, Steel)] or [s for s, _ in fixed]
    s_in, s_out = min(s.r_min for s in iron), max(s.r_max for s in iron)
    m_in, m_out = min(s.r_min for s, _ in magnets), max(s.r_max for s, _ in magnets)
    rotor_outside = m_in + m_out > s_in + s_out
    if not rotor_outside:
        raise NotImplementedError("the magnets are inside the stator: inner-rotor machines are not supported yet")
    gap = (s_out, min(s.r_min for s, _ in moving))
    if gap[1] - gap[0] < 1e-3:
        raise ValueError(f"no air gap between stator and rotor (stator {s_in:.2f} to {s_out:.2f} mm, "
                         f"rotor parts from {gap[1]:.2f} mm): list only the magnetic parts")

    regions = [Region(s.name, s.shape, m, "stator") for s, m in fixed]
    coils, tooth_width, depth = _wind(union(s.shape for s in iron), s_in, s_out, rotor_outside, slot_liner, coil_gap, wedge)
    regions += coils
    regions += [Region(s.name, s.shape, m, "rotor") for s, m in moving if not isinstance(m, Magnet)]
    poles = sorted(((f, s, m) for s, m in magnets for f in s.faces), key=lambda p: p[0].angle)
    if len(poles) % 2:
        raise ValueError(f"found {len(poles)} magnets; the number of poles must be even")
    for i, (f, s, m) in enumerate(poles):
        name = s.name if len(s.faces) == 1 else f"{s.name} {i}"
        regions.append(Region(name, f.shape, m, "rotor", magnetization=f.angle + 180.0 * (i % 2)))
    if stack is None:
        stack = round(min(s.z1 for s in iron) - max(s.z0 for s in iron), 4)
    outer = max(s.r_max for s, _ in fixed + moving)
    return Motor(regions, stack, len(coils) // 2, len(poles), gap, outer, tooth_width, depth, rotor_outside,
                 winding or Winding(), air_margin)


def motor_from_step(path, stator, rotor, z=None, axis="z", center=(0.0, 0.0), **kw):
    """A Motor from a STEP file.

    stator, rotor: {part name: material}; names may use wildcards ("magnet_*"). List only the magnetic
    parts: laminations, back iron, magnets. Magnets are magnetized through their centers, alternating around
    the rotor. Coils are not read from the file: one is wound on every tooth, filling the slots found in the
    stator up to `slot_liner` from the iron, `wedge` below the tooth tips and `coil_gap` either side of the
    slot's center line. z defaults to the stator's mid-height and `stack` to its height.
    """
    section = read_step(path, next(iter(stator)) if z is None else z, axis, center)
    return _motor(section, stator, rotor, **kw)


def write_step(machine, path, coils=False):
    """Write a machine's cross-section, extruded to its stack length, as a STEP file with named parts."""
    geo = machine.geometry() if hasattr(machine, "geometry") else machine
    regions = [r for r in geo.regions if coils or r.coil is None]
    path = os.fspath(path)
    with _gmsh() as gmsh:
        occ = gmsh.model.occ
        for r in regions:
            made = _build(occ, r.shape)
            if len(made) > 1:
                made = occ.fuse(made[:1], made[1:])[0]
            occ.extrude(made, 0, 0, geo.depth)
        occ.synchronize()
        layer = gmsh.model.getEntities(3)
        used = set(layer)
        while layer and layer[0][0] > 0:
            layer = gmsh.model.getBoundary(layer, combined=False, oriented=False)
            used |= set(layer)
        for dim in (2, 1, 0):                               # construction points and faces would become parts
            occ.remove([e for e in gmsh.model.getEntities(dim) if e not in used])
        occ.synchronize()
        quiet, keep = os.open(os.devnull, os.O_WRONLY), os.dup(1)
        os.dup2(quiet, 1)
        try:
            gmsh.write(path)
        finally:
            os.dup2(keep, 1)
            os.close(quiet)
            os.close(keep)
    with open(path) as f:
        text = f.read()
    names = [r.name.replace("'", "") for r in regions]
    text = re.sub(r"'Open CASCADE STEP translator [\d.]+ \d+\.(\d+)'", lambda m: f"'{names[int(m.group(1)) - 1]}'", text)
    with open(path, "w") as f:
        f.write(text)
