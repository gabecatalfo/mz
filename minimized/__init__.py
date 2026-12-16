"""mz: physics simulation for electric motors and actuators.

    import minimized as mz

    motor = mz.Outrunner(slots=24, poles=28, ...)
    m = motor.characterize()
    act = mz.Actuator(m, mz.Gearbox(40, 0.9), bus_voltage=24)
    act.efficiency(torque=9, rpm=36)

Lengths are millimeters; everything else is SI, with speed in rpm and temperature in C.
"""
from . import calibrate, plot, propeller
from .actuator import Actuator
from .calibrate import Fit, Measurements, fit
from .characterize import characterize
from .fea import Model, Solution
from .gears import Gearbox, Planetary, PlanetaryStage
from .geometry import (
    Annulus,
    CoilSide,
    Disk,
    Geometry,
    Outline,
    Rect,
    Region,
    Shape,
    polygon,
    ring_sector,
    union,
)
from .materials import (
    AIR,
    COPPER,
    M270_35A,
    N35,
    N42,
    N48SH,
    STEEL_1010,
    Conductor,
    Magnet,
    Material,
    Steel,
)
from .mesh import Mesh, build_mesh
from .motor import ArcMagnet, BarMagnet, Machine, Motor, Outrunner
from .motor_map import Calibration, MotorMap
from .propeller import Propeller
from .step import Section, read_step, write_step
from .thermal import ThermalNetwork
from .winding import Winding, tooth_wound, winding_factor

__version__ = "0.4"

__all__ = [
    "AIR",
    "COPPER",
    "M270_35A",
    "N35",
    "N42",
    "N48SH",
    "STEEL_1010",
    "Actuator",
    "Annulus",
    "ArcMagnet",
    "BarMagnet",
    "Calibration",
    "CoilSide",
    "Conductor",
    "Disk",
    "Fit",
    "Gearbox",
    "Geometry",
    "Machine",
    "Magnet",
    "Material",
    "Measurements",
    "Mesh",
    "Model",
    "Motor",
    "MotorMap",
    "Outline",
    "Outrunner",
    "Planetary",
    "PlanetaryStage",
    "Propeller",
    "Rect",
    "Region",
    "Section",
    "Shape",
    "Solution",
    "Steel",
    "ThermalNetwork",
    "Winding",
    "build_mesh",
    "calibrate",
    "characterize",
    "fit",
    "plot",
    "polygon",
    "propeller",
    "read_step",
    "ring_sector",
    "tooth_wound",
    "union",
    "winding_factor",
    "write_step",
]
