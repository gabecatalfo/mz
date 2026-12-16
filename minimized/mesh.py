"""Triangle meshes of a Geometry, made with gmsh. Only this file and step.py import gmsh.

Both sides of the air-gap interface get the same equally spaced nodes on it, so the rotor turns by
re-pairing those nodes, with no remeshing.
"""
import math
from dataclasses import dataclass

import numpy as np

from .geometry import Annulus, Boolean, Disk, Geometry, Outline, Rect, Rotated

AIR, BAND = -1, -2
SIZES = {"coarse": (0.5, 0.08), "normal": (0.325, 0.05), "fine": (0.2125, 0.035)}   # (size / air gap, growth per mm)


@dataclass
class Mesh:
    xy: np.ndarray            # node coordinates, meters
    tri: np.ndarray           # node indices of each triangle
    dom: np.ndarray           # per triangle: 0 inside the interface, 1 outside
    reg: np.ndarray           # per triangle: index into geometry.regions, or AIR, or BAND
    n_interface: int
    r_interface: float        # meters
    r_band: float
    r_boundary: float

    def save(self, path):
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path):
        m = np.load(path)
        return cls(**{k: (m[k] if m[k].ndim else m[k].item()) for k in m.files})


def _build(occ, s):
    """Create shape `s` in the OpenCASCADE kernel; returns its (dim, tag) list."""
    if isinstance(s, Disk):
        return [(2, occ.addDisk(s.x, s.y, 0, s.r, s.r))]
    if isinstance(s, Annulus):
        return occ.cut([(2, occ.addDisk(0, 0, 0, s.r1, s.r1))], [(2, occ.addDisk(0, 0, 0, s.r0, s.r0))])[0]
    if isinstance(s, Rect):
        return [(2, occ.addRectangle(s.x, s.y, 0, s.w, s.h))]
    if isinstance(s, Outline):
        p = [occ.addPoint(x, y, 0) for x, y in s.points]
        edges = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            if i in s.arcs:
                edges.append(occ.addCircleArc(a, occ.addPoint(*s.arcs[i], 0), b))
            else:
                edges.append(occ.addLine(a, b))
        return [(2, occ.addPlaneSurface([occ.addCurveLoop(edges)]))]
    if isinstance(s, Rotated):
        out = _build(occ, s.shape)
        occ.rotate(out, 0, 0, 0, 0, 0, 1, math.radians(s.deg))
        return out
    if isinstance(s, Boolean):
        # flatten chains of unions so a stator with dozens of teeth is one fuse, not dozens
        if s.op == "union":
            parts, stack = [], [s]
            while stack:
                t = stack.pop()
                if isinstance(t, Boolean) and t.op == "union":
                    stack += [t.b, t.a]
                else:
                    parts.append(t)
            built = [_build(occ, t) for t in parts]
            return occ.fuse(built[0], [tag for b in built[1:] for tag in b])[0]
        a, b = _build(occ, s.a), _build(occ, s.b)
        return (occ.intersect if s.op == "intersection" else occ.cut)(a, b)[0]
    raise TypeError(f"not a shape: {s!r}")


def build_mesh(geo: Geometry, size="normal", growth=None):
    """Mesh a Geometry. `size` is "coarse", "normal", "fine", or the element size at the air gap in mm;
    elements grow by `growth` mm per mm of distance from the gap."""
    import gmsh
    if isinstance(size, str):
        frac, g = SIZES[size]
        size, growth = frac * geo.gap_scale, growth if growth is not None else g
    growth = 0.05 if growth is None else growth
    n_if = geo.interface_nodes(size)
    r_mid, r_band, r_out = geo.interface_radius, geo.band_radius, geo.boundary_radius
    inside_part = "stator" if geo.rotor_outside else "rotor"

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        owner = {}                                    # surface tag -> (domain, region index)

        def fragment(dom, base, extra):
            """Cut `base` by this side's regions; record which region each resulting surface belongs to."""
            tools, who = list(extra), [BAND] * len(extra)
            for i, r in enumerate(geo.regions):
                if (r.part == inside_part) == (dom == 0):
                    made = _build(occ, r.shape)
                    assert made, f"region {r.name!r} is empty"
                    tools += made
                    who += [i] * len(made)
            _, parts = occ.fragment(base, tools)
            claimed = {}
            for w, children in zip(who, parts[len(base):]):
                for _, tag in children:
                    if tag in claimed and claimed[tag] != w:
                        names = [geo.regions[j].name if j >= 0 else "air-gap band" for j in (claimed[tag], w)]
                        raise ValueError(f"regions overlap: {names[0]} and {names[1]}")
                    claimed[tag] = w
            for children in parts[:len(base)]:
                for _, tag in children:
                    claimed.setdefault(tag, AIR)
            for tag, w in claimed.items():
                owner[tag] = (dom, w)

        fragment(0, [(2, occ.addDisk(0, 0, 0, r_mid, r_mid))], [])
        fragment(1, _build(occ, Annulus(r_mid, r_out)), _build(occ, Annulus(r_mid, r_band)))
        occ.synchronize()
        surfaces = {tag for _, tag in gmsh.model.getEntities(2)}
        stray = surfaces - set(owner)
        if stray:
            raise ValueError("a region reaches across the air-gap interface or outside the boundary")

        n_circles = 0
        for _, c in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, c)
            if all(abs(abs(v) - r_mid) < 1e-3 for v in (x0, y0, x1, y1)):
                gmsh.model.mesh.setTransfiniteCurve(c, n_if + 1)
                n_circles += 1
        if n_circles != 2:
            raise ValueError("a region touches the air-gap interface circle")

        f = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(f, "F", f"{size}+{growth}*abs(sqrt(x*x+y*y)-{r_mid})")
        gmsh.model.mesh.field.setAsBackgroundMesh(f)
        for opt in ("MeshSizeFromPoints", "MeshSizeFromCurvature", "MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber("Mesh." + opt, 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)

        tags, xyz, _ = gmsh.model.mesh.getNodes()
        tags, xyz = np.asarray(tags), np.asarray(xyz)
        idx = np.zeros(int(tags.max()) + 1, dtype=np.int64)
        idx[tags.astype(np.int64)] = np.arange(len(tags))
        xy = xyz.reshape(-1, 3)[:, :2] * 1e-3
        tri, dom, reg = [], [], []
        for tag, (d, w) in owner.items():
            types, _, nodes = gmsh.model.mesh.getElements(2, tag)
            if not len(types):
                continue
            t = idx[np.asarray(nodes[0]).astype(np.int64)].reshape(-1, 3)
            tri.append(t)
            dom.append(np.full(len(t), d))
            reg.append(np.full(len(t), w))
    finally:
        gmsh.finalize()
    tri, dom, reg = np.concatenate(tri), np.concatenate(dom), np.concatenate(reg)
    return Mesh(xy, tri, dom, reg, n_if, r_mid * 1e-3, r_band * 1e-3, r_out * 1e-3)
