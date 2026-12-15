"""Independent CPU-first SE(3) mathematics; xi=[omega,v], column-vector poses.

No historical modules, datasets, training entry points, or GPU allocation.
"""
TWIST_ORDER = ('rx', 'ry', 'rz', 'tx', 'ty', 'tz')
VEC_ORDER = 'column-major: T.transpose(-1,-2).reshape(...,16)'
