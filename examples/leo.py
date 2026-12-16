"""Leo: a 12-slot, 14-pole drone motor with flat bar magnets. Figures go to examples/out/leo/.

    python examples/leo.py

Inputs marked ESTIMATE have not been measured, so the numbers show the workflow, not the real motor.
"""
from pathlib import Path

import minimized as mz

OUT = Path(__file__).parent / "out" / "leo"

motor = mz.Outrunner(
    slots=12, poles=14, stack=20.0,
    stator_inner_radius=7.0,
    stator_outer_radius=13.5,         # 27 mm from the STEP file; the real one may be 28
    yoke_radius=8.0,
    tooth_width=3.0,                  # ESTIMATE
    shoe_height=1.0, shoe_width=5.0,  # ESTIMATE
    air_gap=1.4,                      # 1.0 mm to the cage + 0.4 mm printed lip in front of the magnets
    magnet=mz.BarMagnet(width=5.0, thickness=2.0, material=mz.N35),   # grade is an ESTIMATE
    bell_thickness=1.5,
    winding=mz.Winding(turns=10, fill=0.45, connection="delta"),      # ESTIMATE
)
prop = mz.Propeller.inches(10.0, ct=0.11, cp=0.045)   # ESTIMATE: typical static coefficients for a 10 x 4.5

if __name__ == "__main__":
    m = motor.characterize(magnet_temp=60.0, cache=OUT / "map.json", progress=True)
    m = m.with_winding(turns=round(m.turns_for_kv(850)))
    print(m.report(), "\n")

    hover = mz.propeller.at_thrust(m, prop, thrust=5.0)
    print(f"Hover at 5 N: {hover['rpm']:.0f} rpm, {hover['current']:.1f} A, {hover['electrical_power']:.0f} W, "
          f"{hover['g_per_W']:.1f} g/W")
    print("Winding and iron losses only: no bearing friction, windage, magnet eddy currents or speed controller.")

    mz.plot.cross_section(motor, save=OUT / "cross_section.png")
    mz.plot.flux_density(motor.solve(m, hover["current"]), save=OUT / "flux_density.png", title="Flux density at hover")
    mz.plot.animation(motor, m, hover["current"], save=OUT / "field.gif")
    mz.plot.motor_curves(m, save=OUT / "motor_curves.png")
    mz.plot.propeller_match(m, prop, {"3S": 11.1, "4S": 14.8}, current_limit=60.0, save=OUT / "propeller.png")
    print(f"\nfigures written to {OUT}")
