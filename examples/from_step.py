"""A motor straight from a STEP file. Figures go to examples/out/from_step/.

    python examples/from_step.py

The file here is the Zeno IV written out by mz, standing in for a CAD export. For your own file, change
the path, the part names and the materials: coils are wound into the slots automatically.
"""
from pathlib import Path

import zeno_iv

import minimized as mz

OUT = Path(__file__).parent / "out" / "from_step"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mz.write_step(zeno_iv.motor, OUT / "zeno_iv.step")

    section = mz.read_step(OUT / "zeno_iv.step", z="lamination")
    print(section, "\n")

    motor = section.motor(
        stator={"lamination": mz.M270_35A},
        rotor={"bell": mz.STEEL_1010, "magnet *": mz.N48SH},
        winding=mz.Winding(turns=21, fill=0.50),
        slot_liner=0.15,
    )
    print(f"{motor.slots} slots, {motor.poles} poles, {motor.air_gap:.2f} mm air gap, {motor.stack:g} mm stack\n")

    m = motor.characterize(magnet_temp=80.0, cache=OUT / "map.json", progress=True)
    print(m.report())

    mz.plot.cross_section(motor, save=OUT / "cross_section.png")
    mz.plot.flux_density(motor.solve(m, 8.0), save=OUT / "flux_density.png", title="Flux density at 8 A, geometry from STEP")
    print(f"\nfigures written to {OUT}")
