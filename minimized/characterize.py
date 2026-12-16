"""Finite-element sweeps that turn a Machine into a MotorMap.

Solved per turn (ampere-turns per coil), so turns, wire and connection can be changed afterward.
Sweeps: no load over one electrical period, cogging, and q-axis current averaged over 60 electrical degrees.
"""
import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .materials import Steel
from .motor_map import MotorMap

LEVELS = np.array([10, 25, 40, 55, 70, 90, 110, 135, 160, 200, 250, 320]) / 320.0
PEAK_CURRENT_DENSITY = 46.0          # A/mm2 over the winding window at the highest default level (a short-overload figure)


def clarke(v):
    a, b, c = v
    return (2 * a - b - c) / 3 + 1j * (b - c) / math.sqrt(3)


def inv_clarke(z):
    return np.array([z.real, -z.real / 2 + math.sqrt(3) / 2 * z.imag, -z.real / 2 - math.sqrt(3) / 2 * z.imag])


def phase_matrix(machine, n_coils):
    """Phase flux linkage (per turn) from coil flux linkages; its transpose spreads phase ampere-turns to coils."""
    M = np.zeros((3, n_coils))
    for k, (ph, sg) in enumerate(machine.coil_table):
        M[ph, k] = sg
    return M


def load_amp_turns(machine, motor_map, model, current, step=0):
    """Ampere-turns in each coil for a q-axis phase current amplitude with the rotor at `step`."""
    s = motor_map.noload["direction"]
    step_e = 2 * math.pi * machine.pole_pairs / model.n_interface
    d_axis = np.exp(1j * (s * step * step_e + math.radians(motor_map.noload["d_axis_deg"])))
    at = current * motor_map.winding.effective_turns
    return phase_matrix(machine, model.n_coils).T @ inv_clarke(1j * s * at * d_axis)


def _fingerprint(model, magnet_temp, amp_turns, cogging):
    h = hashlib.sha1()
    for a in (model.mesh.xy.round(9), model.mesh.tri, model.mesh.reg):
        h.update(np.ascontiguousarray(a).tobytes())
    regions = [(r.name, r.material.name, getattr(r.material, "br_20", None), r.magnetization) for r in model.geometry.regions]
    h.update(repr((regions, model.geometry.depth, magnet_temp, amp_turns, cogging)).encode())
    return h.hexdigest()


def _print_progress(done, total):
    print(f"\rsolving the magnetic field: {done}/{total}", end="\n" if done >= total else "", flush=True)


def characterize(machine, mesh="normal", magnet_temp=80.0, amp_turns=None, workers=None, cogging=True, progress=None,
                 cache=None):
    """Run the sweeps and return a MotorMap.

    mesh: "coarse", "normal", "fine", a size in mm, or a Mesh.
    magnet_temp: magnet temperature, C.
    amp_turns: peak ampere-turns per coil for the load cases; default is 12 levels up to a short-overload density.
    workers: solves run at once; default is the number of CPUs, at most 8.
    progress: True to print progress, or a function called as progress(done, total).
    cache: a file to keep the result in. It is reused only while the geometry and settings are unchanged.
    """
    model = machine.model(mesh)
    p = machine.pole_pairs
    table = machine.coil_table
    M = phase_matrix(machine, model.n_coils)
    per = model.n_interface // p                        # interface steps per electrical period (a multiple of 60)
    step_e = 2 * math.pi / per
    a_side = float(model.coil_side_area.mean() * 1e6)
    if amp_turns is None:
        amp_turns = np.round(LEVELS * PEAK_CURRENT_DENSITY * a_side, 1)
    amp_turns = [float(a) for a in amp_turns]
    steels = [(r.name, model.mask(r.name), r.material) for r in model.geometry.regions if isinstance(r.material, Steel)]
    workers = workers or min(8, os.cpu_count() or 1)
    key = _fingerprint(model, magnet_temp, amp_turns, cogging)
    if cache and Path(cache).exists():
        saved = MotorMap.load(cache, winding=machine.winding)
        if saved.fingerprint == key:
            return saved
    if progress is True:
        progress = _print_progress

    def run_noload(ks):
        psi, tq, bmax, prev = [], [], np.zeros(len(model.tri)), None
        for k in ks:
            prev = model.solve(k, magnet_temp=magnet_temp, start=prev)
            psi.append(M @ prev.psi)
            tq.append(prev.torque)
            bmax = np.maximum(bmax, prev.B)
        return psi, tq, bmax

    def run_load(at_q, at_d, s, phi0):
        out = {"at_q": at_q, "at_d": at_d, "T": [], "T_dq": [], "psi_d": [], "psi_q": [], "b_magnet_min": [],
               "b_steel": {n: [] for n, _, _ in steels}}
        prev = None
        for k in range(0, per // 6, per // 60):         # 60 electrical degrees in 6-degree steps
            d_axis = np.exp(1j * (s * k * step_e + phi0))
            i = (at_d + 1j * s * at_q) * d_axis
            prev = model.solve(k, amp_turns=M.T @ inv_clarke(i), magnet_temp=magnet_temp, start=prev)
            lam = clarke(M @ prev.psi) / d_axis          # d = real part; q = s x imaginary part
            out["psi_d"].append(lam.real)
            out["psi_q"].append(s * lam.imag)
            out["T_dq"].append(1.5 * p * (lam.real * at_q - s * lam.imag * at_d))
            out["T"].append(prev.torque)
            out["b_magnet_min"].append(float(np.quantile(prev.magnet_B(), 0.002)) if model.is_mag.any() else 0.0)
            for n, mask, _ in steels:
                out["b_steel"][n].append(float(np.quantile(prev.B[mask], 0.99)))
        return out

    n_cog = 0
    cog_period = model.n_interface / math.lcm(len(table), 2 * p)
    if cogging:
        n_cog = round(2 * cog_period) + 1
    total = 60 + n_cog + 10 * (len(amp_turns) + 2)
    done = [0]

    def tick(n):
        done[0] += n
        if progress:
            progress(done[0], total)

    with ThreadPoolExecutor(workers) as pool:
        ks = list(range(0, per, per // 60))
        chunks = [ks[i:i + 10] for i in range(0, 60, 10)]
        jobs = [pool.submit(run_noload, c) for c in chunks]
        cog_job = pool.submit(run_noload, list(range(n_cog))) if cogging else None
        psi, tq, bmax = [], [], np.zeros(len(model.tri))
        for j in jobs:
            a, b, c = j.result()
            psi += a
            tq += b
            bmax = np.maximum(bmax, c)
            tick(10)
        psi = np.array(psi)
        theta = np.array(ks) * step_e
        z = np.array([clarke(v) for v in psi])
        cand = {s: np.mean(z * np.exp(-1j * s * theta)) for s in (1, -1)}
        s = max(cand, key=lambda q: abs(cand[q]))
        psi_m, phi0 = abs(cand[s]), float(np.angle(cand[s]))
        cog = cog_job.result()[1] if cog_job else []
        tick(n_cog)

        cases = [(at, 0.0) for at in amp_turns]
        ref = amp_turns[min(len(amp_turns) - 1, len(amp_turns) // 3)]
        cases += [(0.0, -ref), (ref, -ref)]
        jobs = [pool.submit(run_load, q, d, s, phi0) for q, d in cases]
        load = []
        for j in jobs:
            load.append(j.result())
            tick(10)

    q_rows = [r for r in load if r["at_d"] == 0]
    iron = [{"name": n, "B2_volume": float(np.sum(bmax[mask] ** 2 * model.area[mask]) * model.depth),
             "B_peak_median": float(np.quantile(bmax[mask], 0.5)), "B_peak_p99": float(np.quantile(bmax[mask], 0.99)),
             "density": mat.density, "kh": mat.kh, "ke": mat.ke,
             "part": next(r.part for r in model.geometry.regions if r.name == n)} for n, mask, mat in steels]
    result = MotorMap(
        fingerprint=key,
        pole_pairs=p,
        magnet_temp=magnet_temp,
        psi_m=float(psi_m),
        at=[0.0] + [r["at_q"] for r in q_rows],
        torque=[0.0] + [float(np.mean(r["T"])) for r in q_rows],
        psi_d=[float(psi_m)] + [float(np.mean(r["psi_d"])) for r in q_rows],
        psi_q=[0.0] + [float(np.mean(r["psi_q"])) for r in q_rows],
        ripple=[0.0] + [float(np.ptp(r["T"])) for r in q_rows],
        torque_dq=[0.0] + [float(np.mean(r["T_dq"])) for r in q_rows],
        b_magnet_min=[None] + [float(np.min(r["b_magnet_min"])) for r in q_rows],
        b_steel={n: [None] + [float(np.max(r["b_steel"][n])) for r in q_rows] for n, _, _ in steels},
        d_cases=[{"at_q": r["at_q"], "at_d": r["at_d"], "torque": float(np.mean(r["T"])),
                  "psi_d": float(np.mean(r["psi_d"])), "psi_q": float(np.mean(r["psi_q"]))} for r in load if r["at_d"] != 0],
        noload={"theta_e_deg": np.degrees(theta).tolist(), "psi": psi.tolist(), "torque": [float(t) for t in tq],
                "direction": int(s), "d_axis_deg": math.degrees(phi0)},
        cogging={"angle_deg": (np.arange(n_cog) * math.degrees(model.step_angle)).tolist(),
                 "torque": [float(t) for t in cog]},
        iron=iron,
        coil_side_area=a_side,
        turn_length=float(machine.turn_length(a_side)),
        coils_per_phase=sum(1 for ph, _ in table if ph == 0),
        stack=float(model.geometry.depth),
        mesh={"nodes": int(model.n), "triangles": len(model.tri)},
        winding=machine.winding,
    )
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        result.save(cache)
    return result
