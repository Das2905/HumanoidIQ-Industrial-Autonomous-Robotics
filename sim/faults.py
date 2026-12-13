"""Injected faults for testing recovery (phase 7, Sim).

Three transient faults, each drawn independently at every grasp attempt or placement with its own probability:

  nudge    just before the fingers close, the part is kicked sideways (0.20-0.35 m/s: it slides 3-10 mm on the belt),
           as belt vibration or a finger brushing it would do: the grasp misses or lands off-centre
  slip     during the lift the grip is lost (the pad friction drops to 0.003 for that lift, as an oil film or a
           momentary drive fault would cause): the part falls back
  knock    at release the part is knocked sideways (0.4-0.8 m/s): it may end up on a wall or in the next compartment
  misplace (test only, off by default) the part ends up in another, empty compartment

The random stream is separate from the task's, so the same episode without faults is unchanged.
"""
import numpy as np

DEFAULT = dict(nudge=0.15, slip=0.10, knock=0.10)


class Faults:
    def __init__(self, cell, rng, rates=None, knock_speed=(0.4, 0.8)):
        self.cell = cell; self.rng = rng
        self.rates = dict(DEFAULT if rates is None else rates)
        self.knock_speed = knock_speed
        m = cell.m
        self.pads = [m.geom("pad_left").id, m.geom("pad_right").id]
        self.pad_mu = m.geom_friction[self.pads, 0].copy()
        self.log = []

    def draw(self, kind):
        rate = self.rates.get(kind, 0.0)
        if rate <= 0.0:                     # no draw at all: a fault that is off leaves the random sequence alone
            return False
        hit = self.rng.random() < rate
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
            self._kick(name, self.rng.uniform(*self.knock_speed))
        if self.draw("misplace"):
            self._misplace(name)

    def _misplace(self, name):
        """Test fault (rate 0 unless asked for): the part ends up in another, empty compartment, as a hand-shifted
        or bounced part would. Knocks alone never got a part out of its compartment (the walls hold it), so the
        re-pick is tested with this. Uses the simulator's knowledge of where the other parts are."""
        from cad import params as P
        from perception.estimator import rack_compartment
        c = self.cell; own = P.RACK_SLOT[name]
        taken = {rack_compartment(c.part_pose(n)[0][:2]) for n in c.part_body if n != name}
        free = [(col, row) for col in range(P.RACK["cols"]) for row in range(P.RACK["rows"])
                if (col, row) != own and not any(t and t[0] == (col, row) for t in taken)]
        col, row = free[self.rng.integers(len(free))]
        x, y = P.rack_slot_xy(col, row); room = P.RACK["cell"] / 2000 - 0.032
        g = P.part_geometry()[name]
        c.place_part(name, [x + self.rng.uniform(-room, room), y + self.rng.uniform(-room, room),
                            P.SURFACE_Z + g["half_h"] + 0.004], self.rng.uniform(-np.pi, np.pi))
