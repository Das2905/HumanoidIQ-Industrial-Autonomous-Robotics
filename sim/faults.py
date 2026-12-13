"""Injected faults for testing recovery (phase 7, Sim).

Three transient faults, each drawn independently at every grasp attempt or placement with its own probability:

  nudge    just before the fingers close, the part is kicked sideways (0.20-0.35 m/s: it slides 3-10 mm on the belt),
           as belt vibration or a finger brushing it would do: the grasp misses or lands off-centre
  slip     during the lift the grip is lost (the pad friction drops to 0.003 for that lift, as an oil film or a
           momentary drive fault would cause): the part falls back
  knock    at release the part is knocked sideways (0.4-0.8 m/s): it may end up on a wall or in the next compartment

The random stream is separate from the task's, so the same episode without faults is unchanged.
"""
import numpy as np

DEFAULT = dict(nudge=0.15, slip=0.10, knock=0.10)


class Faults:
    def __init__(self, cell, rng, rates=None):
        self.cell = cell; self.rng = rng
        self.rates = dict(DEFAULT if rates is None else rates)
        m = cell.m
        self.pads = [m.geom("pad_left").id, m.geom("pad_right").id]
        self.pad_mu = m.geom_friction[self.pads, 0].copy()
        self.log = []

    def draw(self, kind):
        hit = self.rng.random() < self.rates.get(kind, 0.0)
        if hit:
            self.log.append(kind)
        return hit

    def _kick(self, name, speed):
        c = self.cell; v = c.part_vadr[name]
        a = self.rng.uniform(0, 2 * np.pi)
        c.d.qvel[v:v + 2] = speed * np.array([np.cos(a), np.sin(a)])

    def before_close(self, name):
        if self.draw("nudge"):
            self._kick(name, self.rng.uniform(0.20, 0.35))

    def start_lift(self):
        """Returns True if the grip slips during this lift (call end_lift afterwards)."""
        if self.draw("slip"):
            self.cell.m.geom_friction[self.pads, 0] = 0.003
            return True
        return False

    def end_lift(self):
        self.cell.m.geom_friction[self.pads, 0] = self.pad_mu

    def at_release(self, name):
        if self.draw("knock"):
            self._kick(name, self.rng.uniform(0.4, 0.8))
