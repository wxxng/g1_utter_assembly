"""Isaac Lab 3 task registration (W2).

Importing this package registers the tasks with gymnasium. It needs isaaclab (Python 3.12,
requirements-newton.txt); fad_sim.scene does not.

  Fad-G1Sharpa-Touch-Direct   touch the tabletop (port of g1_utter/env_touch.py)
"""
from . import touch  # noqa: F401
