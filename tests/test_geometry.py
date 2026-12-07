import numpy as np
import pytest

from intercept.core.geometry import (
    Box,
    Cylinder,
    ObstacleSet,
    box_exit_fraction,
    first_time_within,
    raycast,
    sdf,
    segment_intersects,
)

C = Cylinder(np.array([10.0, 0.0, 10.0]), 2.0, 20.0)  # z от 0 до 20
B = Box(np.array([0.0, 10.0, 10.0]), np.array([4.0, 2.0, 20.0]), np.pi / 2)  # повёрнут на 90°


def test_cylinder_sdf():
    assert sdf(C, [15, 0, 10]) == pytest.approx(3.0)
    assert sdf(C, [10, 0, 10]) == pytest.approx(-2.0)
    assert sdf(C, [10, 0, 25]) == pytest.approx(5.0)  # над крышкой
    assert sdf(C, [13, 0, 25]) == pytest.approx(np.hypot(1, 5))  # у угла


def test_box_sdf_with_yaw():
    # после поворота на 90° размер 4 идёт вдоль y: полуразмеры (x:1, y:2)
    assert sdf(B, [0, 10 + 2 + 3, 10]) == pytest.approx(3.0)
    assert sdf(B, [1 + 3, 10, 10]) == pytest.approx(3.0)
    assert sdf(B, [0, 10, 10]) == pytest.approx(-1.0)


def test_ray_cylinder():
    t = raycast(C, [0, 0, 10], [[1, 0, 0]])
    assert t[0] == pytest.approx(8.0)
    assert np.isinf(raycast(C, [0, 0, 10], [[-1, 0, 0]])[0])
    assert np.isinf(raycast(C, [0, 0, 25], [[1, 0, 0]])[0])  # луч выше крыши
    assert raycast(C, [10, 0, 10], [[1, 0, 0]])[0] == 0  # старт внутри
    # сверху вниз
    assert raycast(C, [10, 0, 30], [[0, 0, -1]])[0] == pytest.approx(10.0)
    # вдоль оси мимо
    assert np.isinf(raycast(C, [20, 0, 30], [[0, 0, -1]])[0])


def test_ray_box_with_yaw():
    t = raycast(B, [0, 0, 10], [[0, 1, 0]])
    assert t[0] == pytest.approx(10 - 2)
    t = raycast(B, [-10, 10, 10], [[1, 0, 0]])
    assert t[0] == pytest.approx(10 - 1)


def test_ray_max_dist_and_many_rays():
    s = ObstacleSet([C, B])
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
    t = s.raycast([0, 0, 10], dirs)
    assert t[0] == pytest.approx(8.0)  # +x
    assert t[9] == pytest.approx(8.0)  # +y (ang=90°) до бокса: 10-2
    assert np.isinf(t[18])
    assert np.isinf(s.raycast([0, 0, 10], dirs, max_dist=5)).all()


def test_segment_intersection():
    assert segment_intersects(C, [0, 0, 10], [20, 0, 10])
    assert not segment_intersects(C, [0, 5, 10], [20, 5, 10])
    assert segment_intersects(C, [0, 3, 10], [20, 3, 10], margin=1.5)
    assert not segment_intersects(C, [0, 0, 10], [7, 0, 10])  # отрезок короче
    assert not segment_intersects(C, [0, 0, 25], [20, 0, 25])  # поверх


def test_segment_hit_fraction():
    s = ObstacleSet([C])
    assert s.segment_hit([0, 0, 10], [16, 0, 10]) == pytest.approx(0.5)


def test_first_time_within():
    s = first_time_within(np.array([10.0, 0, 0]), np.array([-10.0, 0, 0]), 2.0)
    assert s == pytest.approx(0.4)
    assert first_time_within(np.array([10.0, 5, 0]), np.array([-10.0, 5, 0]), 2.0) is None
    assert first_time_within(np.array([1.0, 0, 0]), np.array([5.0, 0, 0]), 2.0) == 0.0


def test_box_exit():
    lo, hi = np.zeros(3), np.array([10.0, 10, 10])
    assert box_exit_fraction([5, 5, 5], [15, 5, 5], lo, hi) == pytest.approx(0.5)
    assert box_exit_fraction([5, 5, 5], [6, 5, 5], lo, hi) is None
    assert box_exit_fraction([-1, 5, 5], [6, 5, 5], lo, hi) == 0.0
