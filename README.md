# mz

mz is a physics simulation for electric motors and actuators: draw a motor, solve its magnetic
field, and get torque, speed, losses, efficiency and temperatures before anything is built.

```bash
pip install minimized
```

```python
import minimized as mz

motor = mz.Outrunner(
    slots=24, poles=28, stack=9.7,                                  # lengths in mm
    stator_inner_radius=11.0, stator_outer_radius=20.7, yoke_radius=12.3,
    tooth_width=1.7, shoe_height=0.8, shoe_width=3.78,
    air_gap=0.4, magnet=mz.ArcMagnet(thickness=1.2, arc=10.8), bell_thickness=1.1,
    winding=mz.Winding(turns=21, fill=0.5),
)
m = motor.characterize()                  # finite-element sweeps, about a minute -> mz.MotorMap
print(m.kt, m.kv, m.resistance())         # N.m/A, rpm/V, ohms

actuator = mz.Actuator(m, mz.Gearbox(ratio=40, efficiency=0.9), bus_voltage=24, current_limit=10)
print(actuator.efficiency(torque=9, rpm=36), actuator.max_torque(rpm=36))
```

Or take the cross-section from CAD instead of dimensions:

```python
motor = mz.Motor.from_step(
    "motor.step",
    stator={"stator": mz.M270_35A},                            # part name in the file: material
    rotor={"ring": mz.STEEL_1010, "magnet_*": mz.N35},
    winding=mz.Winding(turns=10),
)
```

`mz.read_step("motor.step")` lists the parts in the file with their radii. The file is sliced across the
shaft at the stator's mid-height, a coil is wound into every slot it finds, and the magnets are magnetized
through their centers with alternating polarity.

Units: lengths in millimeters, everything else SI, speed in rpm, temperature in °C. Currents and voltages
are phase amplitudes.

## See it run

```bash
python examples/zeno_iv.py           # 40:1 actuator: field, animation, efficiency map, losses, thermal ratings
python examples/leo.py               # drone motor with bar magnets and a propeller (inputs are estimates)
python examples/calibrate_damiao.py  # fit a model to a measured efficiency curve, then compare designs
python examples/from_step.py         # the same motor, read back from a STEP file
```

Each script prints its measurements as tables and writes figures to `examples/out/`. The first run of a
motor takes about a minute; the field results are cached and reused until the geometry changes.

| | |
|---|---|
| ![Cross-section](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/cross_section.png) | ![Flux density](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/flux_density.png) |
| ![Rotating field](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/field.gif) | ![Efficiency map](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/efficiency_map.png) |

![Motor curves](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/motor_curves.png)
![Losses](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/losses.png)
![Zeno IV against the Damiao](https://raw.githubusercontent.com/gabecatalfo/mz/main/docs/zeno_iv_vs_damiao.png)

The figures come from `mz.plot`: `cross_section`, `flux_density`, `animation`, `motor_curves`,
`efficiency_map`, `losses`, `compare` and `propeller_match`. The tables come from `m.report()` and
`actuator.report(torque, rpm)`.

## How it is built

| Layer | Module | What it does |
|---|---|---|
| Geometry | `geometry.py` | Shapes (`Disk`, `Annulus`, `Rect`, `polygon`, outlines with arcs; combine with `\|`, `&`, `-`) and `Region`s: shape + material + stator or rotor. Knows nothing about any motor layout. |
| Mesh | `mesh.py` | Triangles from gmsh. The only file that imports gmsh. |
| Field | `fea.py` | 2D nonlinear magnetostatics: saturating iron, magnets, coil currents; torque by Arkkio's method; the rotor turns without remeshing. |
| Machines | `motor.py`, `winding.py` | `Outrunner` turns a few dimensions into regions. Override `lamination()`, `coil_side()` or `magnets()` for a different tooth or magnet shape, or subclass `Machine` and return any `Geometry`. |
| CAD | `step.py` | `Motor.from_step` slices a STEP assembly into regions, finds the slots and winds them. `read_step` lists a file's parts; `write_step` exports a machine. |
| Motor behavior | `characterize.py`, `motor_map.py` | Sweeps the field solver and stores the result per turn in a `MotorMap`: torque constant, KV, resistance, inductances, voltage-limited torque, copper and iron loss. Turns, wire and wye/delta can be changed afterward without solving again (`m.with_winding(turns=18)`). `MotorMap.from_datasheet(...)` makes the same object from published figures. |
| Systems | `actuator.py`, `gears.py`, `thermal.py`, `propeller.py` | Gear ratio and losses (planetary tooth losses and stresses are hand formulas), a three-node thermal network, propeller loads. |
| Calibration | `calibrate.py` | `mz.fit(actuator, measurements, free=[...])` fits the numbers a drawing cannot give (flux, resistance, friction, gear efficiency, constant loss) to dynamometer data. |

Dependencies: numpy, scipy and gmsh. matplotlib only for `mz.plot`.

## What is and is not simulated

- **Simulated:** the 2D magnetic field, with saturation. On the Zeno IV motor the fine mesh reproduces the
  original project solver's torque and flux linkage to five digits or better; the default mesh is within 0.1 %.
- **Calculated from the field results:** resistance, voltage limits, iron loss (peak flux density and loss
  coefficients), temperatures (lumped network).
- **Hand formulas:** gear tooth friction and stresses, propeller thrust and power from coefficients you supply.
- **Not modeled yet:** 3D end effects (a few percent of torque), magnet and bell eddy losses, AC copper
  loss, windage and bearing friction (enter them through the calibration), field weakening, the inverter,
  inner-rotor and axial-flux machines. From a STEP file only the iron and magnets are read: coils are
  generated, every tooth gets one coil, and magnets are assumed to be magnetized through their centers.

Until a design has been checked against a dynamometer, treat its absolute numbers as estimates and its
comparisons between designs as the reliable part.

## Calibrating to measurements

```python
data = mz.Measurements.from_csv("dyno.csv")       # columns: torque, rpm, bus_voltage, bus_current
result = mz.fit(actuator, data, free=("gear_efficiency", "constant_loss"))
print(result)                                     # fitted values and how well the model matches
actuator = result.actuator                        # the calibrated model
```

A bench measurement of resistance or KV can be applied directly:
`m.with_calibration(resistance=measured_ohms / m.resistance(), flux=m.kv / measured_kv)`.

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[plot,test]"
.venv/bin/python -m pytest
```

## License

MIT. See [LICENSE](https://github.com/gabecatalfo/mz/blob/main/LICENSE).
