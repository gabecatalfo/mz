"""Run with:  .venv/bin/python -m pytest

The finite-element reference numbers are from the Zeno IV project's own solver (sim/out/fea_results.json,
183 000-triangle mesh); the normal mesh here should land within half a percent of them.
"""
import math
from typing import Any

import numpy as np
import pytest

import minimized as mz
from minimized.characterize import inv_clarke


def zeno(**kw):
    args: dict[str, Any] = {"slots": 24, "poles": 28, "stack": 9.7, "stator_inner_radius": 11.0, "stator_outer_radius": 20.7, "yoke_radius": 12.3,
                "tooth_width": 1.7, "shoe_height": 0.8, "shoe_width": 3.78, "air_gap": 0.4, "magnet": mz.ArcMagnet(1.2, 10.8),
                "bell_thickness": 1.1, "slot_liner": 0.15, "winding": mz.Winding(turns=21, fill=0.5)}
    args.update(kw)
    return mz.Outrunner(**args)


@pytest.fixture(scope="module")
def zeno_model():
    return zeno().model("normal")


def test_winding_layouts():
    assert zeno().layout == "AacCBbaACcbBAacCBbaACcbB"
    assert mz.winding.layout_string(mz.tooth_wound(12, 7)) == "AacCBbaACcbB"
    assert zeno().winding_factor == pytest.approx(0.933, abs=1e-3)
    with pytest.raises(ValueError):
        mz.tooth_wound(12, 6)          # 12 slots, 12 poles: every tooth sees the same phase


def test_geometry_areas(zeno_model):
    assert zeno_model.coil_side_area.mean() * 1e6 == pytest.approx(6.9017, rel=1e-4)
    assert zeno_model.region_area("lamination") == pytest.approx(475.66, rel=1e-3)
    assert zeno_model.region_area("magnet") == pytest.approx(137.43, rel=1e-3)


def test_fea_matches_reference(zeno_model):
    m, table = zeno_model, zeno().coil_table
    M = np.zeros((3, 24))
    for k, (ph, sg) in enumerate(table):
        M[ph, k] = sg
    phi0, torque, prev = 1.30900033901852, [], None
    for k in range(0, 20, 2):
        d_axis = np.exp(1j * (14 * k * m.step_angle + phi0))
        prev = m.solve(k, amp_turns=M.T @ inv_clarke(1j * 110 * d_axis), magnet_temp=20.0, start=prev)
        torque.append(prev.torque)
    assert np.mean(torque) == pytest.approx(0.476313, rel=5e-3)
    noload = m.solve(0, magnet_temp=20.0)
    assert abs(noload.torque) < 2e-3
    assert np.quantile(noload.magnet_B(), 0.002) > 0.5


def test_other_shapes_solve():
    """Bar magnets, and a tooth shape changed by overriding one method."""
    class Tapered(mz.Outrunner):
        def lamination(self):
            teeth = [mz.polygon([(7.5, -2.0), (12.6, -1.2), (12.6, -2.6), (13.5, -2.6), (13.5, 2.6), (12.6, 2.6),
                                 (12.6, 1.2), (7.5, 2.0)]).rotated(30.0 * i) for i in range(12)]
            return (mz.Annulus(7.0, 8.0) | mz.union(teeth)) & mz.Disk(13.5)

    args: dict[str, Any] = {"slots": 12, "poles": 14, "stack": 20.0, "stator_inner_radius": 7.0, "stator_outer_radius": 13.5, "yoke_radius": 8.5,
                "tooth_width": 4.0, "shoe_height": 1.0, "shoe_width": 5.0, "air_gap": 1.4, "magnet": mz.BarMagnet(5.0, 2.0, mz.N35),
                "bell_thickness": 1.5}
    flux = []
    for cls in (mz.Outrunner, Tapered):
        model = cls(**args).model("coarse")
        sol = model.solve(0)
        assert model.region_area("magnet") == pytest.approx(14 * 10.0, rel=1e-3)
        flux.append(np.abs(sol.psi).max())
    assert flux[0] > 1e-5 and flux[1] > 1e-5 and flux[0] != pytest.approx(flux[1], rel=1e-3)


def test_overlapping_regions_are_rejected():
    geo = zeno().geometry()
    geo.regions.append(mz.Region("stray", mz.Disk(12.0), mz.M270_35A, "stator"))
    with pytest.raises(ValueError, match="overlap"):
        mz.build_mesh(geo, "coarse")


def test_planetary_losses_match_zeno_calculation():
    gears = mz.Planetary([
        mz.PlanetaryStage(15, 45, 105, 0.4, 3.5, pressure_angle=22.5, addendum=0.8, bearing_friction=0.0015, bearing_bore=3.0),
        mz.PlanetaryStage(24, 36, 96, 0.45, 8.0, pressure_angle=22.5, addendum=0.8, bearing_friction=0.0035, bearing_bore=4.0)])
    assert gears.ratio == pytest.approx(40.0)
    assert gears.efficiency() == pytest.approx(0.977, abs=1e-3)
    s1, s2 = gears.analyze(30.0)
    assert s2["contact_MPa"] == pytest.approx(1206, rel=5e-3) and s1["contact_MPa"] == pytest.approx(1038, rel=5e-3)


def datasheet_actuator():
    motor = mz.MotorMap.from_datasheet(pole_pairs=14, resistance=0.5, inductance=300e-6, kv=90.0)
    return mz.Actuator(motor, mz.Gearbox(40.0, 0.9), bus_voltage=24.0, current_limit=10.0, constant_loss=2.0)


def test_datasheet_motor_and_actuator():
    a = datasheet_actuator()
    m = a.motor
    assert m.kv == pytest.approx(90.0)
    assert m.kt == pytest.approx(1.5 * 14 * m.flux_linkage)
    assert a.no_load_speed() == pytest.approx(90.0 * 24 / 40)
    assert float(a.torque_at(a.current_at(8.0))) == pytest.approx(8.0)
    p = a.operating_point(8.0, 30.0)
    assert p["bus_power"] == pytest.approx(p["shaft_power"] + p["losses"]["total"])
    assert 0 < p["efficiency"] < 0.9
    assert a.max_torque(a.no_load_speed() * 1.01) == 0.0
    rewound = m.with_winding(turns=2)
    assert rewound.kt == pytest.approx(2 * m.kt) and rewound.kv == pytest.approx(m.kv / 2)


def test_fit_recovers_known_losses():
    truth = datasheet_actuator().with_calibration(gear_efficiency=0.87, constant_loss=4.0, resistance=1.15)
    torque = np.linspace(1, 14, 14)
    rpm = np.full(14, 30.0)
    power = [truth.operating_point(t, r)["bus_power"] for t, r in zip(torque, rpm)]
    data = mz.Measurements(torque, rpm, power)
    result = mz.fit(datasheet_actuator(), data, free=("gear_efficiency", "constant_loss", "resistance"))
    assert result.rms_error < 1e-3
    assert result.values["gear_efficiency"] == pytest.approx(0.87, abs=1e-3)
    assert result.values["constant_loss"] == pytest.approx(4.0, abs=1e-2)
    assert result.values["resistance"] == pytest.approx(1.15, abs=1e-2)


def test_thermal_and_propeller():
    net = mz.ThermalNetwork(body_diameter=57.0, body_length=56.5)
    cool, hot = net.steady(5.0)[0], net.steady(10.0)[0]
    assert 25 < cool < hot
    assert net.time_to(120.0, 90.0) < net.time_to(120.0, 45.0)
    prop = mz.Propeller.inches(10.0, ct=0.11, cp=0.045)
    assert prop.thrust(prop.rpm_for_thrust(5.0)) == pytest.approx(5.0)
    assert prop.power(6000) == pytest.approx(prop.torque(6000) * 6000 * 2 * math.pi / 60)
    motor = mz.MotorMap.from_datasheet(pole_pairs=7, resistance=0.03, inductance=20e-6, kv=850.0)
    p = mz.propeller.full_throttle(motor, prop, bus_voltage=14.8, current_limit=60.0)
    assert 0 < p["rpm"] < 850 * 14.8 and p["thrust_g"] > 500


def test_reports_and_figures(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    a = datasheet_actuator()
    assert "Efficiency, bus to shaft" in a.report(torque=8.0, rpm=30.0)
    assert "Torque constant" in a.motor.report()
    mz.plot.efficiency_map(a, rated=(8.0, 30.0), n=12, save=tmp_path / "map.png")
    mz.plot.losses(a, rpm=30.0, save=tmp_path / "losses.png")
    mz.plot.compare({"a": a, "b": a.with_calibration(gear_efficiency=0.8)}, rpm=30.0, max_torque=10.0, save=tmp_path / "cmp.png")
    motor = mz.Outrunner(slots=12, poles=14, stack=20.0, stator_inner_radius=7.0, stator_outer_radius=13.5, yoke_radius=8.0,
                         tooth_width=3.0, shoe_height=1.0, shoe_width=5.0, air_gap=1.4, magnet=mz.BarMagnet(5.0, 2.0, mz.N35),
                         bell_thickness=1.5)
    model = motor.model("coarse")
    mz.plot.cross_section(motor, save=tmp_path / "section.png")
    mz.plot.flux_density(model.solve(3), save=tmp_path / "field.png")
    assert all((tmp_path / f).stat().st_size > 10_000 for f in ("map.png", "losses.png", "cmp.png", "section.png", "field.png"))


def test_step_round_trip(tmp_path, zeno_model):
    from minimized.characterize import phase_matrix
    path = tmp_path / "zeno.step"
    mz.write_step(zeno(), path)
    section = mz.read_step(path, z="lamination")
    assert len(section.select("magnet *")) == 28
    with pytest.raises(KeyError, match="no part named"):
        section.select("gearbox")
    motor = mz.Motor.from_step(path, stator={"lamination": mz.M270_35A}, rotor={"bell": mz.STEEL_1010, "magnet *": mz.N48SH},
                               winding=mz.Winding(turns=21, fill=0.5), slot_liner=0.15)
    assert (motor.slots, motor.poles, motor.stack) == (24, 28, 9.7)
    assert motor.gap_radii == pytest.approx((20.7, 21.1), abs=1e-6)
    assert motor.tooth_width == pytest.approx(1.7, abs=0.02)
    model = motor.model("normal")
    amp_turns = phase_matrix(motor, model.n_coils).T @ inv_clarke(110 * np.exp(0.7j))
    assert np.mean(model.coil_side_area) == pytest.approx(np.mean(zeno_model.coil_side_area), rel=0.02)
    assert model.solve(7, amp_turns, 20.0).torque == pytest.approx(zeno_model.solve(7, amp_turns, 20.0).torque, rel=0.005)
    with pytest.raises(ValueError, match="no magnets"):
        section.motor(stator={"lamination": mz.M270_35A}, rotor={"bell": mz.STEEL_1010})
