import numpy as np

from intercept.core.dynamics import PointMassDynamics
from intercept.core.types import AgentState, vec3


def make(**kw):
    p = dict(v_max=10.0, a_max=5.0, max_turn_rate=2.0, vz_max=2.0, dt=0.05)
    p.update(kw)
    return PointMassDynamics(**p)


def test_acceleration_and_speed_limits():
    dyn = make()
    s = AgentState()
    prev = s.vel.copy()
    for _ in range(200):
        s = dyn.step(s, vec3(100, 0, 0))
        assert np.linalg.norm(s.vel - prev) <= dyn.a_max * dyn.dt + 1e-9
        assert np.hypot(*s.vel[:2]) <= dyn.v_max + 1e-9
        prev = s.vel.copy()
    assert np.isclose(s.vel[0], dyn.v_max)


def test_first_step_from_rest():
    dyn = make()
    s = dyn.step(AgentState(), vec3(100, 0, 0))
    assert np.isclose(s.vel[0], dyn.a_max * dyn.dt)


def test_turn_rate_limit():
    dyn = make()
    s = AgentState(vel=vec3(10, 0, 0))
    for _ in range(100):
        new = dyn.step(s, vec3(-10, 0.1, 0))
        a0 = np.arctan2(s.vel[1], s.vel[0])
        a1 = np.arctan2(new.vel[1], new.vel[0])
        dang = abs((a1 - a0 + np.pi) % (2 * np.pi) - np.pi)
        assert dang <= dyn.max_turn_rate * dyn.dt + 1e-9
        assert np.linalg.norm(new.vel - s.vel) <= dyn.a_max * dyn.dt + 1e-9
        s = new


def test_2_5d_keeps_altitude():
    dyn = make(vz_max=0.0)
    s = AgentState(pos=vec3(0, 0, 10))
    for _ in range(50):
        s = dyn.step(s, vec3(5, 5, 5))
    assert s.pos[2] == 10 and s.vel[2] == 0


def test_vertical_limit():
    dyn = make()
    s = AgentState()
    for _ in range(100):
        s = dyn.step(s, vec3(0, 0, 50))
    assert np.isclose(s.vel[2], dyn.vz_max)
