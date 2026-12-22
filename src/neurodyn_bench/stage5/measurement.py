"""R09 measurement precision shared by public data, fitting, controls and replay."""
from ..stage4 import candidate, inverse, pv_crossed

RESOLUTION = .00025
CELL = RESOLUTION / 2
LIMIT = CELL + inverse.NUMERICAL_HZ


def fine_system(system):
    return candidate.fine_system(system, cell=CELL)


def make_case(root, system, active):
    return pv_crossed.make_case(root, system, active, cell=CELL)


def source():
    return pv_crossed.source(cell=CELL)
