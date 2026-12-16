"""2D nonlinear magnetostatic finite elements for rotating machines.

Axial vector potential on linear triangles, Newton iteration on the iron B-H curves, magnets as a
remanence source, torque by Arkkio's method. Not specific to any motor layout. SI units.
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .geometry import Geometry
from .materials import MU0, Magnet, Steel
from .mesh import BAND, Mesh, build_mesh


class Solution:
    """The field at one rotor position and set of coil currents."""

    def __init__(self, model, step, A, Bx, By, torque, psi, iterations):
        self.model, self.step, self.A, self.Bx, self.By = model, step, A, Bx, By
        self.torque = torque            # N.m on the rotor
        self.psi = psi                  # Wb linked by one turn of each coil
        self.iterations = iterations

    @property
    def xy(self):
        """Node positions with the rotor turned to this solution's position, meters."""
        xy = self.model.xy.copy()
        a = self.step * self.model.step_angle
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        xy[self.model.rotor_nodes] = xy[self.model.rotor_nodes] @ rot.T
        return xy

    @property
    def B(self):
        """Flux density magnitude in each triangle, tesla."""
        return np.hypot(self.Bx, self.By)

    def B_in(self, name):
        """Flux density in the triangles of region `name` (or every region whose name starts with it)."""
        return self.B[self.model.mask(name)]

    def magnet_B(self):
        """Flux density along each magnet triangle's own magnetization direction. Low or negative values
        mean the magnet is being pushed toward demagnetization."""
        m = self.model
        return (self.Bx * m.mdir[:, 0] + self.By * m.mdir[:, 1])[m.is_mag]

    def plot(self, **kw):
        """Flux-density map with flux lines. See plot.flux_density."""
        from .plot import flux_density
        return flux_density(self, **kw)


class Model:
    def __init__(self, geometry: Geometry, mesh: Mesh | str = "normal"):
        self.geometry = geo = geometry
        self.mesh = m = mesh if isinstance(mesh, Mesh) else build_mesh(geo, mesh)
        self.depth = geo.depth * 1e-3
        self.xy, self.reg, self.n = m.xy, m.reg, len(m.xy)
        tri = m.tri.copy()
        x, y = self.xy[tri, 0], self.xy[tri, 1]
        flip = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]) < 0
        tri[flip] = tri[flip][:, ::-1]
        self.tri = tri
        x, y = self.xy[tri, 0], self.xy[tri, 1]
        self.area = 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        assert (self.area > 0).all()
        d = 2 * self.area[:, None]
        self.b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / d
        self.c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / d
        self.G = (self.b[:, :, None] * self.b[:, None, :] + self.c[:, :, None] * self.c[:, None, :]) \
            * self.area[:, None, None]
        self._I, self._J = np.repeat(tri, 3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel()
        self.cen = self.xy[tri].mean(1)
        ne = len(tri)

        ni = self.n_interface = m.n_interface
        self.step_angle = 2 * math.pi / ni
        r = np.hypot(*self.xy.T)
        ang = np.arctan2(self.xy[:, 1], self.xy[:, 0]) % (2 * math.pi)
        node_dom = np.zeros(self.n, dtype=int)
        node_dom[tri[m.dom == 1].ravel()] = 1
        self.rotor_nodes = node_dom == (1 if geo.rotor_outside else 0)
        on = np.abs(r - m.r_interface) < 1e-8
        slot = np.rint(ang / self.step_angle).astype(int) % ni
        assert np.abs(((ang / self.step_angle) + 0.5) % 1 - 0.5)[on].max() < 1e-6, "interface nodes are not on the grid"
        inner, outer = np.full(ni, -1), np.full(ni, -1)
        inner[slot[on & (node_dom == 0)]] = np.where(on & (node_dom == 0))[0]
        outer[slot[on & (node_dom == 1)]] = np.where(on & (node_dom == 1))[0]
        assert (inner >= 0).all() and (outer >= 0).all()
        # the stator's interface nodes stay; the rotor's are tied to them, shifted by the rotor position
        self._s_if, self._r_if = (inner, outer) if geo.rotor_outside else (outer, inner)
        self._fixed = r > m.r_boundary - 1e-8
        unused = np.ones(self.n, dtype=bool)                 # construction points that carry no element
        unused[tri.ravel()] = False
        self._fixed |= unused

        regions = geo.regions
        self._nu_lin = np.full(ne, 1 / MU0)
        self._steels = []
        self.is_mag = np.zeros(ne, dtype=bool)
        self.mdir = np.zeros((ne, 2))
        self._mag_material = {}
        steel_masks = {}
        for i, rg in enumerate(regions):
            e = self.reg == i
            mat = rg.material
            if isinstance(mat, Steel):
                prev = steel_masks.get(id(mat))
                steel_masks[id(mat)] = (e if prev is None else prev[0] | e, mat)
            else:
                self._nu_lin[e] = 1 / (MU0 * mat.mu_r)
            if isinstance(mat, Magnet):
                self.is_mag |= e
                a = math.radians(rg.magnetization)
                self.mdir[e] = (math.cos(a), math.sin(a))
                self._mag_material[i] = mat
        self._steels = list(steel_masks.values())
        self.is_band = self.reg == BAND
        self._names = [rg.name for rg in regions]

        sides = [(i, rg.coil) for i, rg in enumerate(regions) if rg.coil is not None]
        self.n_coils = 1 + max((cs.coil for _, cs in sides), default=-1)
        rows, cols, vals = [], [], []
        self.coil_side_area = np.zeros(max(self.n_coils, 1))      # m2, mean over each coil's sides
        count = np.zeros(max(self.n_coils, 1))
        for i, cs in sides:
            e = self.reg == i
            a_side = self.area[e].sum()
            nodes = tri[e].ravel()
            rows.append(np.full(len(nodes), cs.coil))
            cols.append(nodes)
            vals.append(np.repeat(cs.direction * self.area[e] / 3 / a_side, 3))
            self.coil_side_area[cs.coil] += a_side
            count[cs.coil] += 1
        self.coil_side_area /= np.maximum(count, 1)
        shape = (max(self.n_coils, 1), self.n)
        if sides:
            W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=shape)
        else:
            W = sp.csr_matrix(shape)
        self._W = W * self.depth          # psi per turn = depth * (mean A on the + side - mean A on the - side)
        self._src = W.T.tocsr()
        self._torque_sign = -1.0 if geo.rotor_outside else 1.0
        self._proj = {}

    def mask(self, name):
        """Triangles of the region called `name`, or of every region whose name starts with `name`."""
        idx = [i for i, n in enumerate(self._names) if n == name] or \
              [i for i, n in enumerate(self._names) if n.startswith(name)]
        if not idx:
            raise KeyError(name)
        return np.isin(self.reg, idx)

    def region_area(self, name):
        """Cross-section area of a region (or group of regions), mm2."""
        return float(self.area[self.mask(name)].sum() * 1e6)

    def _projector(self, k):
        """Rotor turned by k interface steps: which free unknown each node maps to (-1 = held at zero)."""
        k %= self.n_interface
        if k not in self._proj:
            master = np.arange(self.n)
            master[self._r_if] = self._s_if[(np.arange(self.n_interface) + k) % self.n_interface]
            free = (master == np.arange(self.n)) & ~self._fixed
            col = np.full(self.n, -1)
            col[free] = np.arange(free.sum())
            col = col[master]
            rows = np.where(col >= 0)[0]
            nf = int(free.sum())
            P = sp.csr_matrix((np.ones(len(rows)), (rows, col[rows])), shape=(self.n, nf))
            ci, cj = col[self._I], col[self._J]
            keep = (ci >= 0) & (cj >= 0)
            if len(self._proj) > 4:
                self._proj.pop(next(iter(self._proj)))
            self._proj[k] = (P, ci[keep], cj[keep], keep, nf)
        return self._proj[k]

    def solve(self, step=0, amp_turns=None, magnet_temp=20.0, tol=1e-7, start=None):
        """Solve the field with the rotor turned by `step` interface steps (step_angle radians each).

        amp_turns: ampere-turns in each coil, or None for no current.
        start: a previous Solution to start Newton from.
        """
        P, ci, cj, keep, nf = self._projector(step)
        tri, area, b, c = self.tri, self.area, self.b, self.c
        f = np.zeros(self.n)
        if self.is_mag.any():
            br = np.zeros(len(tri))
            for i, mat in self._mag_material.items():
                br[self.reg == i] = mat.br(magnet_temp)
            src = (self._nu_lin * area * br)[:, None] * (self.mdir[:, :1] * c - self.mdir[:, 1:] * b)
            np.add.at(f, tri[self.is_mag].ravel(), src[self.is_mag].ravel())
        if amp_turns is not None and self.n_coils:
            f += self._src @ np.asarray(amp_turns, float)
        fr = P.T @ f
        fnorm = np.linalg.norm(fr)

        def state(a):
            A = (P @ a)[tri]
            gx, gy = (A * b).sum(1), (A * c).sum(1)
            nu, dnu = self._nu_lin.copy(), np.zeros(len(tri))
            if self._steels:
                B2 = gx * gx + gy * gy
                for mask, mat in self._steels:
                    nu[mask], dnu[mask] = mat.nu(B2[mask])
            g = gx[:, None] * b + gy[:, None] * c
            res = P.T @ np.bincount(tri.ravel(), ((nu * area)[:, None] * g).ravel(), self.n) - fr
            return gx, gy, nu, dnu, g, res

        a = np.zeros(nf)
        if start is not None and start.model is self:
            a = P.T @ start.A / np.maximum(np.asarray(P.sum(0)).ravel(), 1)
        gx, gy, nu, dnu, g, res = state(a)
        it, rn = 0, np.inf
        for it in range(60):
            rn = np.linalg.norm(res)
            if rn <= tol * fnorm:
                break
            data = nu[:, None, None] * self.G + (2 * dnu * area)[:, None, None] * g[:, :, None] * g[:, None, :]
            Jm = sp.csc_matrix((data.ravel()[keep], (ci, cj)), shape=(nf, nf))
            da = splu(Jm, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(-res)
            t = 1.0
            while True:
                new = state(a + t * da)
                if np.linalg.norm(new[5]) < rn or t < 0.05:
                    break
                t *= 0.5
            a = a + t * da
            gx, gy, nu, dnu, g, res = new
        else:
            raise RuntimeError(f"Newton did not converge: residual {rn / fnorm:.2e}")
        A = P @ a
        Bx, By = gy, -gx
        # Arkkio's method: torque from the mean shear stress in the band of air-gap elements
        e = self.is_band
        x, y = self.cen[e, 0], self.cen[e, 1]
        r = np.hypot(x, y)
        Br = (Bx[e] * x + By[e] * y) / r
        Bt = (-Bx[e] * y + By[e] * x) / r
        width = self.mesh.r_band - self.mesh.r_interface
        torque = self._torque_sign * self.depth / (MU0 * width) * np.sum(r * Br * Bt * area[e])
        return Solution(self, step, A, Bx, By, float(torque), self._W @ A, it)
