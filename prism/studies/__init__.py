"""Every Prism method as a ``prism.core.Study``. Importing this package registers them all.

    model.py     studies of a network's internals (where, who, how sure the shortcut is)
    agent.py     studies of multi-step, tool-using runs, with the inside of the model at every step
    geometry.py  the shape of the residual stream around a tool decision
"""
from . import model, agent, geometry  # noqa: F401
