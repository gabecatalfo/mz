"""Calibration: fit an actuator model to the Damiao DM-J4340's published efficiency curve, then compare
the Zeno IV against it. Figures go to examples/out/damiao/.

    python examples/calibrate_damiao.py
"""
from pathlib import Path

import numpy as np
from zeno_iv import gears, motor

import minimized as mz

OUT = Path(__file__).parent / "out"

# Damiao 2026 Product Selection Manual p. 21: torque swept at a held 36 rpm, 24 V (digitized from the chart)
TORQUE = np.arange(1.0, 19.0)
RPM = [35.7, 35.85, 36.01, 35.85, 35.8, 35.96, 35.75, 35.87, 35.8, 35.6, 35.8, 36.01, 36.01, 35.8, 34.73, 32.62, 30.22, 27.61]
EFF = [39.82, 54.21, 59.42, 62.49, 63.74, 63.92, 63.92, 63.56, 62.43, 61.51, 60.36, 59.2, 57.74, 56.06, 53.75, 50.3, 46.73, 41.94]

if __name__ == "__main__":
    # published: 0.88 ohm (taken as per phase, at 25 C), 360 uH, 52.5 rpm no-load at the output
    datasheet = mz.MotorMap.from_datasheet(pole_pairs=14, resistance=0.88 / (1 + mz.COPPER.alpha * 5), inductance=360e-6,
                                           kv=52.5 * 40 / 24)
    damiao = mz.Actuator(datasheet, mz.Gearbox(40.0), bus_voltage=24.0, current_limit=8.25)

    data = mz.Measurements.from_efficiency(TORQUE, RPM, np.array(EFF) / 100, winding_temp=60.0)
    held = data.where(data.torque <= 14.0)             # above 14 N.m the Damiao can no longer hold 36 rpm
    result = mz.fit(damiao, held, free=("gear_efficiency", "gear_drag", "constant_loss"))
    print(result, "\n")
    damiao = result.actuator
    print(damiao.report(torque=9.0, rpm=36.0))

    m = motor.characterize(magnet_temp=80.0, cache=OUT / "zeno_iv" / "map.json", progress=True)
    zeno = mz.Actuator(m, gears.gearbox(), bus_voltage=24.0, current_limit=10.6, constant_loss=4.3 - m.iron_loss(36 * 40))

    mz.plot.losses(damiao, rpm=36.0, max_torque=14.0, measured=held, save=OUT / "damiao" / "fit.png")
    mz.plot.compare({"Zeno IV, simulated": zeno, "Damiao 4340P": damiao}, rpm=36.0, max_torque=22.0,
                    measured={"Damiao 4340P": held}, save=OUT / "damiao" / "zeno_iv_vs_damiao.png")
    print(f"\nfigures written to {OUT / 'damiao'}")
