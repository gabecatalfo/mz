"""Zeno IV: a 40:1 actuator in the Damiao DM-J4340P's envelope. Figures go to examples/out/zeno_iv/.

    python examples/zeno_iv.py
"""
from pathlib import Path

import minimized as mz

OUT = Path(__file__).parent / "out" / "zeno_iv"

motor = mz.Outrunner(
    slots=24, poles=28, stack=9.7,
    stator_inner_radius=11.0, stator_outer_radius=20.7, yoke_radius=12.3,
    tooth_width=1.7, shoe_height=0.8, shoe_width=3.78,
    air_gap=0.4, magnet=mz.ArcMagnet(thickness=1.2, arc=10.8, material=mz.N48SH), bell_thickness=1.1,
    slot_liner=0.15,
    winding=mz.Winding(turns=21, fill=0.50),
)
gears = mz.Planetary([
    mz.PlanetaryStage(sun=15, planet=45, ring=105, module=0.4, face=3.5, pressure_angle=22.5, addendum=0.8,
                      bearing_friction=0.0015, bearing_bore=3.0),
    mz.PlanetaryStage(sun=24, planet=36, ring=96, module=0.45, face=8.0, pressure_angle=22.5, addendum=0.8,
                      bearing_friction=0.0035, bearing_bore=4.0),
])

if __name__ == "__main__":
    m = motor.characterize(magnet_temp=80.0, cache=OUT / "map.json", progress=True)
    print(m.report(), "\n")

    # 4.3 W of constant loss was fitted to the Damiao's measured curve and includes its iron loss;
    # the Zeno IV's iron loss is simulated, so it is taken out here.
    actuator = mz.Actuator(
        m, gears.gearbox(), bus_voltage=24.0, current_limit=10.6, constant_loss=4.3 - m.iron_loss(36 * 40),
        thermal=mz.ThermalNetwork(body_diameter=57.0, body_length=56.5, plate=(150.0, 150.0),
                                  winding_capacity=m.copper_mass * 385 * 1.2),
    )
    print(actuator.report(torque=9.0, rpm=36.0))

    rated = float(actuator.current_at(9.0, 36.0))
    mz.plot.cross_section(motor, save=OUT / "cross_section.png")
    mz.plot.flux_density(motor.solve(m, rated), save=OUT / "flux_density.png", title="Flux density at 9 N·m output")
    mz.plot.flux_density(motor.solve(m, rated, mesh="fine"), view=(12, 23.5, -4, 6), save=OUT / "flux_density_teeth.png",
                         title="Flux density in the teeth at 9 N·m output")
    mz.plot.animation(motor, m, rated, save=OUT / "field.gif")
    mz.plot.motor_curves(m, save=OUT / "motor_curves.png")
    mz.plot.efficiency_map(actuator, rated=(9.0, 36.0), save=OUT / "efficiency_map.png")
    mz.plot.losses(actuator, rpm=36.0, save=OUT / "losses.png")
    print(f"\nfigures written to {OUT}")
