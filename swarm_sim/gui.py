#!/usr/bin/env python3
"""Визуальное окно: выбор сценария и пошаговый просмотр симуляции роя.

Пример:
    python gui.py

Слева — список сценариев из configs/ и кнопки управления,
справа — вид сверху (XY) с дронами, следами, препятствиями и целью,
а также графики ошибки формации и минимальной дистанции во времени.

Мышь на карте:
    ЛКМ             — цель роя или препятствие (переключатель на панели;
                      для препятствия: нажать в центре и протянуть до радиуса)
    ПКМ             — удалить препятствие под курсором
    ПКМ + протяжка  — сдвиг карты
    колесо          — масштаб вокруг курсора
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swarm_sim.obstacle import Obstacle
from swarm_sim.simulation import Simulation, build_swarm_from_config
from swarm_sim.utils import load_config, parse_position

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
FRAME_MS = 40  # период перерисовки окна (мс)
ZOOM_STEP = 1.25  # множитель масштаба за один щелчок колеса / кнопку
DRAG_PIXELS = 4  # сдвиг мыши (пикс.), после которого нажатие считается протяжкой
LEADER_COLOR = "#d62728"
# палитра ведомых без красного, чтобы не путать с лидером
FOLLOWER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd",
                   "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


class SwarmGui:
    """Главное окно: список сценариев, управление и анимация."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Симулятор роя дронов")
        self.root.geometry("1280x780")

        self.config_path: Optional[Path] = None
        self.config: Dict = {}
        self.sim: Optional[Simulation] = None
        self.running = False
        self.finished = False
        self.after_id: Optional[str] = None
        # цель, заданная вручную (XY); None — цель из конфига
        self.custom_goal: Optional[np.ndarray] = None
        # препятствия, изменённые вручную; None — препятствия из конфига
        self.custom_obstacles: Optional[List[Obstacle]] = None

        # вид карты: auto_view — границы подстраиваются под рой и сцену;
        # после ручного масштаба/сдвига границы фиксируются до «Вписать»
        self.auto_view = True
        self.xlim: Tuple[float, float] = (0.0, 1.0)
        self.ylim: Tuple[float, float] = (0.0, 1.0)
        # состояние мыши: нажатие ПКМ (сдвиг/удаление) и ЛКМ (новое препятствие)
        self._pan_start: Optional[tuple] = None
        self._obstacle_start: Optional[np.ndarray] = None
        self._obstacle_press_px: Tuple[float, float] = (0.0, 0.0)
        self._obstacle_preview: Optional[Tuple[np.ndarray, float]] = None

        # история для отрисовки
        self.trails: List[List[np.ndarray]] = []
        self.hist_t: List[float] = []
        self.hist_ferr: List[float] = []
        self.hist_mind: List[float] = []

        self._build_controls()
        self._build_plot()
        self._refresh_scenarios()

    # ------------------------------------------------------------------
    # Построение интерфейса
    # ------------------------------------------------------------------
    def _build_controls(self) -> None:
        panel = ttk.Frame(self.root, padding=8)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        # управление прогоном — всегда на виду
        run_row = ttk.Frame(panel)
        run_row.pack(fill=tk.X)
        for text, cmd in (("▶ Пуск", self._start), ("⏸ Пауза", self._pause),
                          ("⏭ Шаг", self._single_step), ("⟲ Сброс", self._reset)):
            ttk.Button(run_row, text=text, width=8, command=cmd).pack(
                side=tk.LEFT, expand=True, fill=tk.X
            )

        tabs = ttk.Notebook(panel)
        tabs.pack(fill=tk.X, pady=(8, 0))
        self._build_scenario_tab(tabs)
        self._build_map_tab(tabs)

        ttk.Label(panel, text="Метрики", font=("", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.metrics_var = tk.StringVar(value="—")
        ttk.Label(
            panel, textvariable=self.metrics_var, justify=tk.LEFT,
            font=("TkFixedFont", 10),
        ).pack(anchor="w", pady=(4, 0))

        self.status_var = tk.StringVar(value="Выберите сценарий")
        ttk.Label(
            panel, textvariable=self.status_var, wraplength=290,
            foreground="#1f5fa8",
        ).pack(anchor="w", pady=(10, 0))

    def _build_scenario_tab(self, tabs: ttk.Notebook) -> None:
        tab = ttk.Frame(tabs, padding=8)
        tabs.add(tab, text="Сценарий")

        self.listbox = tk.Listbox(tab, height=6, width=34, exportselection=False)
        self.listbox.pack(fill=tk.X)
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._on_select())
        self.listbox.bind("<Double-Button-1>", lambda _e: self._start())

        row = ttk.Frame(tab)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(row, text="Обновить", command=self._refresh_scenarios).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        ttk.Button(row, text="Открыть файл…", command=self._open_file).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        ttk.Label(tab, text="Скорость (шагов за кадр):").pack(anchor="w", pady=(10, 0))
        self.speed = tk.IntVar(value=3)
        speed_row = ttk.Frame(tab)
        speed_row.pack(fill=tk.X)
        ttk.Scale(
            speed_row, from_=1, to=30, variable=self.speed,
            command=lambda v: self.speed.set(int(float(v))),
        ).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Label(speed_row, textvariable=self.speed, width=3).pack(side=tk.LEFT)

        self.stop_when_reached = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            tab, text="Остановить при достижении цели",
            variable=self.stop_when_reached,
        ).pack(anchor="w", pady=(6, 0))
        self.show_safe = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            tab, text="Показать safe_distance", variable=self.show_safe,
            command=self._redraw,
        ).pack(anchor="w")
        self.show_targets = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            tab, text="Показать точки формации", variable=self.show_targets,
            command=self._redraw,
        ).pack(anchor="w")

    def _build_map_tab(self, tabs: ttk.Notebook) -> None:
        tab = ttk.Frame(tabs, padding=8)
        tabs.add(tab, text="Карта")

        mode_row = ttk.Frame(tab)
        mode_row.pack(fill=tk.X)
        ttk.Label(mode_row, text="ЛКМ ставит:").pack(side=tk.LEFT)
        self.click_mode = tk.StringVar(value="goal")
        ttk.Radiobutton(mode_row, text="цель", value="goal",
                        variable=self.click_mode).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Radiobutton(mode_row, text="препятствие", value="obstacle",
                        variable=self.click_mode).pack(side=tk.LEFT, padx=(4, 0))

        ttk.Label(tab, text="Цель", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        goal_row = ttk.Frame(tab)
        goal_row.pack(fill=tk.X, pady=(2, 2))
        self.goal_x = tk.StringVar()
        self.goal_y = tk.StringVar()
        for label, var in (("X:", self.goal_x), ("Y:", self.goal_y)):
            ttk.Label(goal_row, text=label).pack(side=tk.LEFT)
            entry = ttk.Entry(goal_row, textvariable=var, width=7)
            entry.pack(side=tk.LEFT, padx=(2, 8))
            entry.bind("<Return>", lambda _e: self._goal_from_entries())
        btn_row = ttk.Frame(tab)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Установить", command=self._goal_from_entries).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        ttk.Button(btn_row, text="Из конфига", command=self._goal_from_config).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        ttk.Label(tab, text="Препятствия", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        obs_row = ttk.Frame(tab)
        obs_row.pack(fill=tk.X, pady=(2, 2))
        self.obs_radius = tk.StringVar(value="1.5")
        self.obs_zone = tk.StringVar(value="2")
        ttk.Label(obs_row, text="R, м:").pack(side=tk.LEFT)
        ttk.Entry(obs_row, textvariable=self.obs_radius, width=5).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(obs_row, text="зона ×R:").pack(side=tk.LEFT)
        ttk.Entry(obs_row, textvariable=self.obs_zone, width=4).pack(side=tk.LEFT, padx=2)
        obs_btns = ttk.Frame(tab)
        obs_btns.pack(fill=tk.X)
        ttk.Button(obs_btns, text="Очистить", command=self._clear_obstacles).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        ttk.Button(obs_btns, text="Из конфига", command=self._obstacles_from_config).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        ttk.Label(tab, text="Вид", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        view_row = ttk.Frame(tab)
        view_row.pack(fill=tk.X, pady=(2, 0))
        ttk.Button(view_row, text="+", width=3,
                   command=lambda: self._zoom(1 / ZOOM_STEP)).pack(side=tk.LEFT)
        ttk.Button(view_row, text="−", width=3,
                   command=lambda: self._zoom(ZOOM_STEP)).pack(side=tk.LEFT)
        ttk.Button(view_row, text="Вписать", command=self._fit_view).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        ttk.Label(
            tab, justify=tk.LEFT, foreground="#666666",
            text="колесо — масштаб, ПКМ+протяжка — сдвиг\n"
                 "ПКМ по препятствию — удалить\n"
                 "препятствие: нажать в центре и протянуть\n"
                 "до нужного радиуса (клик — R из поля)",
        ).pack(anchor="w", pady=(6, 0))

    def _build_plot(self) -> None:
        # constrained layout пересчитывает отступы при каждой отрисовке,
        # поэтому подписи осей не обрезаются при любых границах карты
        self.fig = Figure(figsize=(9, 7.5), dpi=100, layout="constrained")
        gs = self.fig.add_gridspec(3, 2, height_ratios=[3, 3, 1.4])
        self.ax = self.fig.add_subplot(gs[0:2, :])
        self.ax_ferr = self.fig.add_subplot(gs[2, 0])
        self.ax_mind = self.fig.add_subplot(gs[2, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        # при изменении размера окна пересчитываем границы (равный масштаб осей)
        self.canvas.mpl_connect("resize_event", lambda _e: self._redraw())

    # ------------------------------------------------------------------
    # Сценарии
    # ------------------------------------------------------------------
    def _refresh_scenarios(self) -> None:
        self.scenario_paths = sorted(CONFIGS_DIR.glob("*.yaml"))
        self.listbox.delete(0, tk.END)
        for p in self.scenario_paths:
            self.listbox.insert(tk.END, p.stem)

    def _on_select(self) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        self._load(self.scenario_paths[sel[0]])

    def _open_file(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=CONFIGS_DIR, filetypes=[("YAML", "*.yaml *.yml")]
        )
        if path:
            self.listbox.selection_clear(0, tk.END)
            self._load(Path(path))

    def _load(self, path: Path) -> None:
        try:
            self.config = load_config(str(path))
        except Exception as exc:  # noqa: BLE001 — показываем любую ошибку пользователю
            messagebox.showerror("Ошибка конфига", f"{path.name}:\n{exc}")
            return
        self.config_path = path
        # у нового сценария свои цель и препятствия
        self.custom_goal = None
        self.custom_obstacles = None
        self.auto_view = True
        self._reset()

    def _reset(self) -> None:
        """Пересоздание симуляции из текущего конфига."""
        self._pause()
        if not self.config:
            return
        try:
            swarm = build_swarm_from_config(self.config)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка сценария", str(exc))
            return
        sim_cfg = self.config.get("simulation", {})
        self.sim = Simulation(
            swarm,
            dt=sim_cfg.get("dt", 0.1),
            duration=sim_cfg.get("duration", 60.0),
        )
        self.finished = False
        self.trails = [[d.position.copy()] for d in swarm.drones]
        self.hist_t, self.hist_ferr, self.hist_mind = [], [], []
        if self.custom_obstacles is not None:
            swarm.obstacles = [self._copy_obstacle(o) for o in self.custom_obstacles]
        if self.custom_goal is not None:
            self._apply_goal(self.custom_goal)
        self._sync_goal_entries()
        self._record_metrics()
        if self.auto_view:
            self._compute_limits()
        name = self.config.get("name", self.config_path.stem if self.config_path else "")
        self.status_var.set(f"Сценарий «{name}» загружен. Нажмите «Запуск».")
        self._redraw()

    # ------------------------------------------------------------------
    # Мышь на карте
    # ------------------------------------------------------------------
    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or self.sim is None:
            return
        if event.button == 3:
            # ПКМ: протяжка — сдвиг карты, простой клик — удаление препятствия
            self._pan_start = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim(),
                               event.xdata, event.ydata, False)
        elif event.button == 1:
            if self.click_mode.get() == "obstacle":
                self._obstacle_start = np.array([event.xdata, event.ydata])
                self._obstacle_press_px = (event.x, event.y)
            else:
                self._set_goal(event.xdata, event.ydata)

    def _on_motion(self, event) -> None:
        if self._pan_start is not None:
            x0, y0, xlim, ylim, dx0, dy0, _ = self._pan_start
            if abs(event.x - x0) + abs(event.y - y0) < DRAG_PIXELS:
                return
            self._pan_start = (x0, y0, xlim, ylim, dx0, dy0, True)
            # пиксели -> метры по текущему масштабу
            bbox = self.ax.get_window_extent()
            sx = (xlim[1] - xlim[0]) / bbox.width
            sy = (ylim[1] - ylim[0]) / bbox.height
            dx, dy = (event.x - x0) * sx, (event.y - y0) * sy
            self.xlim = (xlim[0] - dx, xlim[1] - dx)
            self.ylim = (ylim[0] - dy, ylim[1] - dy)
            self.auto_view = False
            self._redraw()
        elif self._obstacle_start is not None and event.inaxes is self.ax \
                and event.xdata is not None:
            r = float(np.hypot(event.xdata - self._obstacle_start[0],
                               event.ydata - self._obstacle_start[1]))
            self._obstacle_preview = (self._obstacle_start, r)
            self._redraw()

    def _on_release(self, event) -> None:
        if self._pan_start is not None:
            *_, dx0, dy0, dragged = self._pan_start
            self._pan_start = None
            if not dragged:
                self._remove_obstacle_at(dx0, dy0)
        elif self._obstacle_start is not None:
            center = self._obstacle_start
            px0 = self._obstacle_press_px
            self._obstacle_start = None
            self._obstacle_preview = None
            dragged = abs(event.x - px0[0]) + abs(event.y - px0[1]) >= DRAG_PIXELS
            radius = None
            if dragged and event.xdata is not None and event.inaxes is self.ax:
                radius = float(np.hypot(event.xdata - center[0], event.ydata - center[1]))
            self._add_obstacle(center, radius)

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None:
            return
        factor = 1 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        self._zoom(factor, (event.xdata, event.ydata))

    # ------------------------------------------------------------------
    # Масштаб карты
    # ------------------------------------------------------------------
    def _zoom(self, factor: float, center: Optional[Tuple[float, float]] = None) -> None:
        """Масштаб вида: factor < 1 — приблизить, > 1 — отдалить."""
        if self.sim is None:
            return
        # берём фактические границы (с учётом равного масштаба осей)
        xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
        if center is None:
            center = ((xlim[0] + xlim[1]) / 2, (ylim[0] + ylim[1]) / 2)
        cx, cy = center
        width = (xlim[1] - xlim[0]) * factor
        if not 1.0 <= width <= 2000.0:
            return
        self.xlim = (cx - (cx - xlim[0]) * factor, cx + (xlim[1] - cx) * factor)
        self.ylim = (cy - (cy - ylim[0]) * factor, cy + (ylim[1] - cy) * factor)
        self.auto_view = False
        self._redraw()

    def _equal_scale_limits(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Границы вида с равным масштабом по X и Y под текущий размер карты.

        Нужная область (self.xlim, self.ylim) расширяется по одной из осей,
        чтобы метр по X и по Y занимал одинаково пикселей и карта заполняла
        всю отведённую область окна.
        """
        bbox = self.ax.get_window_extent()
        ratio = bbox.height / bbox.width if bbox.width > 0 else 1.0
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        w, h = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if h < w * ratio:
            h = w * ratio
        else:
            w = h / ratio
        return (cx - w / 2, cx + w / 2), (cy - h / 2, cy + h / 2)

    def _fit_view(self) -> None:
        if self.sim is None:
            return
        self.auto_view = True
        self._compute_limits()
        self._redraw()

    # ------------------------------------------------------------------
    # Ручные препятствия
    # ------------------------------------------------------------------
    @staticmethod
    def _copy_obstacle(o: Obstacle) -> Obstacle:
        return Obstacle(center=o.center.copy(), radius=o.radius,
                        influence_radius=o.influence_radius)

    def _store_obstacles(self) -> None:
        """Запоминание текущих препятствий: переживают «Сброс»."""
        assert self.sim is not None
        self.custom_obstacles = [self._copy_obstacle(o) for o in self.sim.swarm.obstacles]

    def _add_obstacle(self, center: np.ndarray, radius: Optional[float]) -> None:
        if self.sim is None:
            return
        try:
            zone = float(self.obs_zone.get().replace(",", "."))
            if radius is None:
                radius = float(self.obs_radius.get().replace(",", "."))
        except ValueError:
            messagebox.showerror("Препятствие", "Введите числа в поля R и «зона ×R»")
            return
        if radius < 0.2 or zone < 1.0:
            self.status_var.set("Препятствие не добавлено: R ≥ 0.2 м, зона ≥ 1×R")
            self._redraw()
            return
        radius = round(radius, 2)
        obs = Obstacle(center=[round(center[0], 2), round(center[1], 2), 0.0],
                       radius=radius, influence_radius=radius * zone)
        sw = self.sim.swarm
        sw.add_obstacle(obs)
        self._store_obstacles()
        self.obs_radius.set(f"{radius:g}")

        msg = f"Препятствие ({obs.center[0]:g}, {obs.center[1]:g}), R = {radius:g} м"
        if any(obs.inside([d.x, d.y, obs.center[2]]) for d in sw.drones):
            msg += " — ⚠ накрывает дрон, его вытолкнет наружу"
        if obs.inside([sw.goal_position[0], sw.goal_position[1], obs.center[2]]):
            msg += " — ⚠ цель внутри препятствия, она недостижима"
        self.status_var.set(msg)
        if self.auto_view:
            self._compute_limits()
        self._redraw()

    def _remove_obstacle_at(self, x: float, y: float) -> None:
        if self.sim is None:
            return
        sw = self.sim.swarm
        hits = [o for o in sw.obstacles if o.inside([x, y, o.center[2]])]
        if not hits:
            return
        obs = min(hits, key=lambda o: o.distance_from([x, y, o.center[2]]))
        sw.obstacles.remove(obs)
        self._store_obstacles()
        self.status_var.set(
            f"Препятствие ({obs.center[0]:g}, {obs.center[1]:g}) удалено"
        )
        self._redraw()

    def _clear_obstacles(self) -> None:
        if self.sim is None:
            return
        self.sim.swarm.obstacles.clear()
        self._store_obstacles()
        self.status_var.set("Все препятствия удалены")
        self._redraw()

    def _obstacles_from_config(self) -> None:
        if self.sim is None:
            return
        self.custom_obstacles = None
        self.sim.swarm.obstacles = build_swarm_from_config(self.config).obstacles
        self.status_var.set("Препятствия из конфига восстановлены")
        if self.auto_view:
            self._compute_limits()
        self._redraw()

    # ------------------------------------------------------------------
    # Ручная установка цели
    # ------------------------------------------------------------------

    def _goal_from_entries(self) -> None:
        try:
            x = float(self.goal_x.get().replace(",", "."))
            y = float(self.goal_y.get().replace(",", "."))
        except ValueError:
            messagebox.showerror("Цель", "Введите числа в поля X и Y")
            return
        self._set_goal(x, y)

    def _goal_from_config(self) -> None:
        if self.sim is None:
            return
        self.custom_goal = None
        goal = parse_position(self.config.get("leader", {}).get("goal_position", [0, 0, 0]))
        self._set_goal(goal[0], goal[1], remember=False)

    def _set_goal(self, x: float, y: float, remember: bool = True) -> None:
        """Перенацеливание роя «на лету» (в т.ч. после завершения прогона)."""
        if self.sim is None:
            return
        xy = np.array([round(x, 2), round(y, 2)])
        if remember:
            self.custom_goal = xy
        self._apply_goal(xy)
        self._sync_goal_entries()

        sim = self.sim
        if self.finished:
            self.finished = False
            # если время сценария вышло — даём ещё один интервал на новый перелёт
            if sim.t >= sim.duration - 1e-9:
                base = float(self.config.get("simulation", {}).get("duration", 60.0))
                sim.duration = sim.t + base

        # расширяем вид, чтобы цель была видна
        gx, gy = xy
        if self.auto_view:
            self.xlim = (min(self.xlim[0], gx - 3), max(self.xlim[1], gx + 3))
            self.ylim = (min(self.ylim[0], gy - 3), max(self.ylim[1], gy + 3))

        msg = f"Новая цель: ({gx:.2f}, {gy:.2f})"
        if any(o.inside([gx, gy, o.center[2]]) for o in sim.swarm.obstacles):
            msg += " — ⚠ внутри препятствия, рой не сможет её достичь"
        elif not self.running:
            msg += ". Нажмите «Запуск»."
        self.status_var.set(msg)
        self._redraw()

    def _apply_goal(self, xy: np.ndarray) -> None:
        """Запись цели в рой; высота Z сохраняется прежней."""
        assert self.sim is not None
        sw = self.sim.swarm
        goal = np.array([xy[0], xy[1], sw.goal_position[2]], dtype=float)
        sw.goal_position = goal
        for d in sw.drones:
            d.set_target(goal)

    def _sync_goal_entries(self) -> None:
        assert self.sim is not None
        g = self.sim.swarm.goal_position
        self.goal_x.set(f"{g[0]:g}")
        self.goal_y.set(f"{g[1]:g}")

    def _compute_limits(self) -> None:
        """Границы вида: старт, цель, точки формации у цели и препятствия."""
        assert self.sim is not None
        sw = self.sim.swarm
        pts = [d.position[:2] for d in sw.drones]
        pts.append(sw.goal_position[:2])
        pts += [sw.goal_position[:2] + d.formation_offset[:2] for d in sw.drones]
        for o in sw.obstacles:
            pts += [o.center[:2] - o.influence_radius, o.center[:2] + o.influence_radius]
        arr = np.array(pts)
        lo, hi = arr.min(axis=0) - 3.0, arr.max(axis=0) + 3.0
        self.xlim, self.ylim = (lo[0], hi[0]), (lo[1], hi[1])

    # ------------------------------------------------------------------
    # Управление прогоном
    # ------------------------------------------------------------------
    def _start(self) -> None:
        if self.sim is None:
            self._on_select()
            if self.sim is None:
                self.status_var.set("Сначала выберите сценарий")
                return
        if self.finished:
            self._reset()
        if not self.running:
            self.running = True
            self.status_var.set("Идёт симуляция…")
            self._tick()

    def _pause(self) -> None:
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.sim is not None and not self.finished:
            self.status_var.set("Пауза")

    def _single_step(self) -> None:
        if self.sim is None or self.finished:
            return
        self._pause()
        self._advance(1)
        self._redraw()

    def _tick(self) -> None:
        if not self.running:
            return
        self._advance(self.speed.get())
        self._redraw()
        if self.running:
            self.after_id = self.root.after(FRAME_MS, self._tick)

    def _advance(self, n_steps: int) -> None:
        """Выполнение n шагов симуляции с проверкой условий завершения."""
        assert self.sim is not None
        sim = self.sim
        for _ in range(n_steps):
            if sim.t >= sim.duration - 1e-9:
                self._finish("Время сценария истекло")
                return
            sim.swarm.step(sim.dt)
            sim.t += sim.dt
            for trail, d in zip(self.trails, sim.swarm.drones):
                trail.append(d.position.copy())
            self._record_metrics()
            if self.stop_when_reached.get() and sim.swarm.all_reached_goal():
                self._finish("✔ Рой достиг цели")
                return

    def _finish(self, reason: str) -> None:
        self.running = False
        self.finished = True
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        assert self.sim is not None
        s = self.sim.summary()
        self.status_var.set(
            f"{reason}. t = {s['time']} с, "
            f"мин. дистанция = {s['min_distance_overall']} м"
        )

    def _record_metrics(self) -> None:
        assert self.sim is not None
        sw = self.sim.swarm
        self.hist_t.append(self.sim.t)
        self.hist_ferr.append(sw.formation_error())
        md = sw.min_distance()
        self.hist_mind.append(md if np.isfinite(md) else np.nan)

    # ------------------------------------------------------------------
    # Отрисовка
    # ------------------------------------------------------------------
    def _redraw(self) -> None:
        if self.sim is None:
            return
        sw = self.sim.swarm
        ax = self.ax
        ax.clear()
        name = self.config.get("name", "")
        ax.set_title(f"{name}   t = {self.sim.t:5.1f} с")
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")

        ax.grid(True, alpha=0.3)

        # препятствия
        for o in sw.obstacles:
            c = o.center[:2]
            ax.add_patch(Circle(c, o.influence_radius, fill=False, ls="--",
                                ec="#d08a2b", alpha=0.7))
            ax.add_patch(Circle(c, o.radius, color="#7a7a7a", alpha=0.6))
        if self._obstacle_preview is not None:
            c, r = self._obstacle_preview
            ax.add_patch(Circle(c, r, fill=False, ec="#444444", lw=1.5, ls="--"))
            ax.plot(*c, marker="+", color="#444444", ms=10)
            ax.annotate(f"R = {r:.2f}", c, xytext=(8, -14), textcoords="offset points",
                        fontsize=8, color="#444444")

        # цель
        g = sw.goal_position
        ax.plot(g[0], g[1], marker="*", color="#2a9d3c", ms=18, ls="none", label="Цель")

        leader = sw.leader
        for i, (d, trail) in enumerate(zip(sw.drones, self.trails)):
            col = LEADER_COLOR if d.is_leader else FOLLOWER_COLORS[i % len(FOLLOWER_COLORS)]
            tr = np.array(trail)
            ax.plot(tr[:, 0], tr[:, 1], color=col, lw=1.3, alpha=0.7)
            ax.plot(tr[0, 0], tr[0, 1], marker="o", mfc="none", mec=col, ms=7)
            ax.plot(d.x, d.y, marker="^" if d.is_leader else "o", color=col,
                    ms=12 if d.is_leader else 9, ls="none",
                    label=f"{'Лидер' if d.is_leader else 'Дрон'} {d.id}")
            ax.annotate(str(d.id), (d.x, d.y), xytext=(6, 6),
                        textcoords="offset points", fontsize=8)
            # вектор скорости
            ax.arrow(d.x, d.y, d.velocity[0] * 0.5, d.velocity[1] * 0.5,
                     head_width=0.25, color=col, alpha=0.8, length_includes_head=True)
            if self.show_safe.get():
                ax.add_patch(Circle((d.x, d.y), sw.collision_avoidance.safe_distance / 2,
                                    fill=False, ec=col, alpha=0.4))
            if self.show_targets.get() and leader is not None and not d.is_leader:
                tgt = sw.formation_target(d)
                ax.plot(tgt[0], tgt[1], marker="x", color=col, ms=7, alpha=0.6)
                ax.plot([d.x, tgt[0]], [d.y, tgt[1]], color=col, lw=0.6,
                        ls=":", alpha=0.6)

        # в авто-режиме расширяем вид, если дроны вылетели за границы
        if self.auto_view:
            xs = [d.x for d in sw.drones]
            ys = [d.y for d in sw.drones]
            self.xlim = (min(self.xlim[0], min(xs) - 2), max(self.xlim[1], max(xs) + 2))
            self.ylim = (min(self.ylim[0], min(ys) - 2), max(self.ylim[1], max(ys) + 2))
        xlim, ylim = self._equal_scale_limits()
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.legend(loc="best", fontsize=8, framealpha=0.8)

        # графики метрик
        safe = sw.collision_avoidance.safe_distance
        self.ax_ferr.clear()
        self.ax_ferr.plot(self.hist_t, self.hist_ferr, color="#1f77b4")
        self.ax_ferr.set_title("Ошибка формации, м", fontsize=9)
        self.ax_ferr.grid(True, alpha=0.3)
        self.ax_mind.clear()
        self.ax_mind.plot(self.hist_t, self.hist_mind, color="#9467bd")
        self.ax_mind.axhline(safe, color="#d62728", ls="--", lw=1, label="safe_distance")
        self.ax_mind.set_ylim(bottom=0)
        self.ax_mind.set_title("Мин. дистанция между дронами, м", fontsize=9)
        self.ax_mind.legend(fontsize=7, loc="upper right")
        self.ax_mind.grid(True, alpha=0.3)
        for a in (self.ax_ferr, self.ax_mind):
            a.tick_params(labelsize=8)
            a.set_xlim(0, max(self.sim.t, 10.0))

        self.canvas.draw_idle()
        self._update_metrics_text()

    def _update_metrics_text(self) -> None:
        assert self.sim is not None
        sw = self.sim.swarm
        leader_dist = sw.leader.distance_to_goal() if sw.leader else float("nan")
        md = sw.min_distance()
        lines = [
            f"Время:          {self.sim.t:6.1f} / {self.sim.duration:.0f} с",
            f"Дронов:         {len(sw.drones)}",
            f"Препятствий:    {len(sw.obstacles)}",
            f"Ошибка форм.:   {sw.formation_error():6.3f} м",
            f"  до достижимых: {sw.reachable_formation_error():5.3f} м",
            f"Мин. дистанция: {md:6.3f} м" if np.isfinite(md) else "Мин. дистанция:   —",
            f"Лидер → цель:   {leader_dist:6.2f} м",
            f"Цель достигнута: {'да' if sw.all_reached_goal() else 'нет'}",
        ]
        if np.isfinite(md) and md < sw.collision_avoidance.safe_distance:
            lines.append("⚠ ниже safe_distance!")
        self.metrics_var.set("\n".join(lines))


def main() -> None:
    root = tk.Tk()
    app = SwarmGui(root)
    if app.scenario_paths:
        app.listbox.selection_set(0)
        app._on_select()
    root.protocol("WM_DELETE_WINDOW", lambda: (app._pause(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()
