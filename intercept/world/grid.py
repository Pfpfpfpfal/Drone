"""Сетка занятости (с «раздуванием» препятствий), A*, сглаживание пути, поля расстояний."""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..core.geometry import ObstacleSet
from .world import World

_SQ2 = math.sqrt(2.0)
_NB = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


class OccupancyGrid:
    """Двумерная сетка на высоте `z`. occ[ix, iy] = True — клетка непроходима для дрона."""

    def __init__(self, occ: np.ndarray, res: float, z: float = 0.0):
        self.occ = np.asarray(occ, bool)
        self.res = float(res)
        self.z = z
        self.nx, self.ny = self.occ.shape
        # дополненная рамкой «занято» плоская карта для быстрого A*
        self._W = self.ny + 2
        padded = np.ones((self.nx + 2, self.ny + 2), bool)
        padded[1:-1, 1:-1] = self.occ
        self._free_flat = (~padded).ravel().tolist()
        self._graph: csr_matrix | None = None
        self._fields: dict[int, np.ndarray] = {}
        self._snap: np.ndarray | None = None

    # ---------- построение ----------
    @classmethod
    def from_world(
        cls, world: World, res: float = 0.5, inflate: float = 0.5, z: float | None = None
    ) -> OccupancyGrid:
        z = world.flight_z if z is None else z
        nx, ny = int(np.ceil(world.size[0] / res)), int(np.ceil(world.size[1] / res))
        xs = (np.arange(nx) + 0.5) * res
        ys = (np.arange(ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        occ = np.zeros((nx, ny), bool)
        # граница мира
        occ |= (X < inflate) | (X > world.size[0] - inflate)
        occ |= (Y < inflate) | (Y > world.size[1] - inflate)
        # препятствия: считаем sdf только в окрестности каждого
        for o in world.obstacles:
            rb = o.bounding_radius_xy + inflate + res
            ix0 = max(int((o.center[0] - rb) / res), 0)
            ix1 = min(int((o.center[0] + rb) / res) + 1, nx)
            iy0 = max(int((o.center[1] - rb) / res), 0)
            iy1 = min(int((o.center[1] + rb) / res) + 1, ny)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            sub = np.stack(
                [X[ix0:ix1, iy0:iy1], Y[ix0:ix1, iy0:iy1], np.full((ix1 - ix0, iy1 - iy0), z)], axis=-1
            ).reshape(-1, 3)
            d = ObstacleSet([o]).sdf(sub).reshape(ix1 - ix0, iy1 - iy0)
            occ[ix0:ix1, iy0:iy1] |= d < inflate
        return cls(occ, res, z)

    # ---------- преобразования ----------
    def to_cell(self, xy) -> tuple[int, int]:
        xy = np.asarray(xy)
        ix = int(np.clip(xy[0] // self.res, 0, self.nx - 1))
        iy = int(np.clip(xy[1] // self.res, 0, self.ny - 1))
        return ix, iy

    def to_world(self, cell) -> np.ndarray:
        return (np.asarray(cell, float) + 0.5) * self.res

    def is_free(self, xy) -> bool:
        return not self.occ[self.to_cell(xy)]

    def nearest_free(self, cell: tuple[int, int]) -> tuple[int, int]:
        if not self.occ[cell]:
            return cell
        if self._snap is None:
            _, self._snap = ndimage.distance_transform_edt(self.occ, return_indices=True)
        ix, iy = self._snap[:, cell[0], cell[1]]
        return int(ix), int(iy)

    def line_of_sight(self, a_xy, b_xy) -> bool:
        a, b = np.asarray(a_xy, float), np.asarray(b_xy, float)
        n = max(int(np.linalg.norm(b - a) / (self.res * 0.5)) + 1, 2)
        pts = a + (b - a) * np.linspace(0, 1, n)[:, None]
        ix = np.clip((pts[:, 0] // self.res).astype(int), 0, self.nx - 1)
        iy = np.clip((pts[:, 1] // self.res).astype(int), 0, self.ny - 1)
        return not self.occ[ix, iy].any()

    # ---------- A* ----------
    def astar_cells(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        W = self._W
        free = self._free_flat
        s = (start[0] + 1) * W + start[1] + 1
        g = (goal[0] + 1) * W + goal[1] + 1
        gx, gy = goal[0] + 1, goal[1] + 1
        offs = [(dx * W + dy, _SQ2 if dx and dy else 1.0, dx, dy) for dx, dy in _NB]

        def h(i: int) -> float:
            dx = abs(i // W - gx)
            dy = abs(i % W - gy)
            return (dx + dy) + (_SQ2 - 2.0) * min(dx, dy)

        gscore = {s: 0.0}
        parent = {s: -1}
        heap = [(h(s), s)]
        closed = set()
        while heap:
            _, i = heapq.heappop(heap)
            if i == g:
                break
            if i in closed:
                continue
            closed.add(i)
            gi = gscore[i]
            for off, cost, dx, dy in offs:
                j = i + off
                if not free[j] or j in closed:
                    continue
                if dx and dy and not (free[i + dx * W] and free[i + dy]):
                    continue  # не режем углы
                ng = gi + cost
                if ng < gscore.get(j, 1e18):
                    gscore[j] = ng
                    parent[j] = i
                    heapq.heappush(heap, (ng + h(j), j))
        else:
            return None
        if g not in parent:
            return None
        path = []
        i = g
        while i != -1:
            path.append((i // W - 1, i % W - 1))
            i = parent[i]
        return path[::-1]

    def plan(self, start_xy, goal_xy, smooth: bool = True) -> np.ndarray | None:
        """Путь (n, 2) в мировых координатах от start до goal; None — пути нет."""
        sc = self.nearest_free(self.to_cell(start_xy))
        gc = self.nearest_free(self.to_cell(goal_xy))
        cells = self.astar_cells(sc, gc)
        if cells is None:
            return None
        pts = np.array([self.to_world(c) for c in cells])
        pts[0] = np.asarray(start_xy, float)[:2] if self.is_free(start_xy) else pts[0]
        pts[-1] = np.asarray(goal_xy, float)[:2] if self.is_free(goal_xy) else pts[-1]
        return self.smooth(pts) if smooth else pts

    def smooth(self, path: np.ndarray) -> np.ndarray:
        """Жадное «натягивание нити»: убрать промежуточные точки с прямой видимостью."""
        if len(path) <= 2:
            return path
        out = [path[0]]
        anchor, j = 0, 1
        while j < len(path):
            if j + 1 < len(path) and self.line_of_sight(path[anchor], path[j + 1]):
                j += 1
                continue
            out.append(path[j])
            anchor = j
            j += 1
        if not np.array_equal(out[-1], path[-1]):
            out.append(path[-1])
        return np.array(out)

    # ---------- поле расстояний (Dijkstra от цели) ----------
    def _build_graph(self) -> csr_matrix:
        nx, ny = self.nx, self.ny
        idx = np.arange(nx * ny).reshape(nx, ny)
        free = ~self.occ
        rows, cols, w = [], [], []
        for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            ys0, ys1 = (0, ny - dy) if dy >= 0 else (-dy, ny)
            a = (slice(0, nx - dx), slice(ys0, ys1))
            b = (slice(dx, nx), slice(ys0 + dy, ys1 + dy))
            ok = free[a] & free[b]
            if dx and dy:
                # без срезания углов
                c1 = free[(slice(dx, nx), slice(ys0, ys1))]
                c2 = free[(slice(0, nx - dx), slice(ys0 + dy, ys1 + dy))]
                ok = ok & c1 & c2
            rows.append(idx[a][ok])
            cols.append(idx[b][ok])
            w.append(np.full(ok.sum(), _SQ2 * self.res if dx and dy else self.res))
        r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        return csr_matrix((ww, (r, c)), shape=(nx * ny, nx * ny))

    def distance_field(self, goal_xy) -> np.ndarray:
        """Стоимость пути (м) от каждой клетки до цели; inf для недостижимых. Кэшируется."""
        gc = self.nearest_free(self.to_cell(goal_xy))
        key = gc[0] * self.ny + gc[1]
        if key not in self._fields:
            if self._graph is None:
                self._graph = self._build_graph()
            d = dijkstra(self._graph, directed=False, indices=key)
            self._fields[key] = d.reshape(self.nx, self.ny)
        return self._fields[key]

    def cost_to_go(self, goal_xy, xy) -> float:
        return float(self.distance_field(goal_xy)[self.to_cell(xy)])

    def components(self) -> tuple[np.ndarray, int]:
        return ndimage.label(~self.occ, structure=np.ones((3, 3)))
