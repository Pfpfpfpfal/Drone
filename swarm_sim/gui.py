#!/usr/bin/env python3
"""Визуальное окно: выбор сценария и пошаговый просмотр симуляции роя.

Пример:
    python gui.py

Слева — список сценариев из configs/ и кнопки управления,
справа — вид сверху (XY) с дронами, следами, препятствиями и целью,
а также графики ошибки формации и минимальной дистанции во времени.

Сценарии с полем «type: interception» открываются в режиме игры
«нарушитель против перехватчиков»: зоны цели и перехвата, исход игры,
графики дистанций нарушителя до цели и до перехватчиков. В этом режиме
правки карты (цель, препятствия, стартовые позиции дронов) вносятся в копию
конфига, проверяются как при загрузке YAML и перезапускают игру с t = 0.

Мышь на карте:
    ЛКМ             — цель или препятствие, в режиме игры также старт нарушителя
                      или новый перехватчик (переключатель на панели; для
                      препятствия: нажать в центре и протянуть до радиуса)
    ЛКМ + протяжка  — (режим игры) перетащить дрон на новую стартовую позицию
    ПКМ             — удалить препятствие (в режиме игры — и перехватчик) под курсором
    ПКМ + протяжка  — сдвиг карты
    колесо          — масштаб вокруг курсора
"""

from __future__ import annotations

import copy
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
import yaml
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrow

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swarm_sim.interception import (
    InterceptionGame,
    Outcome,
    build_game,
    export_episode,
    is_interception_config,
    validate_config,
)
from swarm_sim.obstacle import Obstacle
from swarm_sim.simulation import Simulation, build_swarm_from_config
from swarm_sim.utils import load_config, parse_position

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
FRAME_MS = 40  # период перерисовки окна (мс)
ZOOM_STEP = 1.25  # множитель масштаба за один щелчок колеса / кнопку
DRAG_PIXELS = 4  # сдвиг мыши (пикс.), после которого нажатие считается протяжкой
PICK_PIXELS = 12  # радиус захвата дрона мышью (пикс.)
LEADER_COLOR = "#d62728"
# палитра ведомых без красного, чтобы не путать с лидером
FOLLOWER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd",
                   "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]
# режим игры: нарушитель — красный ромб, перехватчики — треугольники
INTRUDER_COLOR = "#d62728"
INTERCEPTOR_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#17becf",
                      "#8c564b", "#e377c2", "#bcbd22", "#7f7f7f"]
GOAL_COLOR = "#2a9d3c"
OUTCOME_LABELS = {
    Outcome.RUNNING: "идёт игра",
    Outcome.CAPTURE: "ПЕРЕХВАТ",
    Outcome.BREAKTHROUGH: "ПРОРЫВ",
    Outcome.TIMEOUT: "ТАЙМ-АУТ",
}


class _EpisodeSeries:
    """Ряды игры для отрисовки, накапливаемые инкрементально по EpisodeRecorder.

    Пересчёт всей истории на каждом кадре рос бы с длиной эпизода; здесь
    обрабатываются только новые кадры. Новый рекордер (сброс игры) — новые ряды.
    """

    def __init__(self) -> None:
        self._recorder = None
        self._n = 0
        self.t: List[float] = []
        self.goal: List[float] = []
        self.near: List[float] = []
        self.trails: Dict[int, List[Tuple[float, float]]] = {}

    def sync(self, recorder) -> None:
        if recorder is not self._recorder or len(recorder.frames) < self._n:
            self.__init__()
            self._recorder = recorder
        for f in recorder.frames[self._n:]:
            self.t.append(f.t)
            self.goal.append(f.intruder_goal_distance())
            self.near.append(f.nearest_interceptor()[1])
            for a in f.agents:
                self.trails.setdefault(a.id, []).append((a.x, a.y))
        self._n = len(recorder.frames)

    def trail(self, agent_id: int) -> np.ndarray:
        return np.asarray(self.trails[agent_id])


class SwarmGui:
    """Главное окно: список сценариев, управление и анимация."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Симулятор роя дронов")
        self.root.geometry("1280x780")

        self.config_path: Optional[Path] = None
        self.config: Dict = {}
        self.sim: Optional[Simulation] = None
        # режим игры перехвата (type: interception); тогда sim is None
        self.game: Optional[InterceptionGame] = None
        # конфиг игры с ручными правками карты; None — конфиг из файла
        self.game_config: Optional[Dict] = None
        # перетаскивание дрона в режиме игры: (id, пиксели нажатия), превью позиции
        self._agent_drag: Optional[Tuple[int, Tuple[float, float]]] = None
        self._agent_preview: Optional[Tuple[int, np.ndarray]] = None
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

        # отрисовка с blitting (см. _redraw / _refresh)
        self._background = None
        self._animated: List = []
        self._title = None
        self._preview_artists: tuple = ()
        self._update_scene = None
        self._scene_outcome: Optional[Outcome] = None
        self._agent_xy: List[Tuple[float, float]] = []
        self._shown_view: tuple = ()
        self._series: List[tuple] = []
        self._series_lim: Dict = {}
        self._time_cap = 60.0
        self._episode = _EpisodeSeries()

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
        self.save_btn = ttk.Button(tab, text="Сохранить итоги игры…",
                                   command=self._save_game_results, state=tk.DISABLED)
        self.save_btn.pack(fill=tk.X, pady=(4, 0))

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
        # режимы расстановки дронов — только в игре (см. _show_game_tools)
        self.game_modes_holder = ttk.Frame(tab)
        self.game_modes_holder.pack(fill=tk.X)
        self.game_modes = ttk.Frame(self.game_modes_holder)
        ttk.Label(self.game_modes, text="", width=11).pack(side=tk.LEFT)
        ttk.Radiobutton(self.game_modes, text="нарушитель", value="intruder",
                        variable=self.click_mode).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Radiobutton(self.game_modes, text="перехватчик", value="interceptor",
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

        # дроны игры — только в режиме перехвата
        self.game_tools_holder = ttk.Frame(tab)
        self.game_tools_holder.pack(fill=tk.X)
        self.game_tools = ttk.Frame(self.game_tools_holder)
        ttk.Label(self.game_tools, text="Дроны игры", font=("", 10, "bold")).pack(
            anchor="w", pady=(8, 0))
        drone_btns = ttk.Frame(self.game_tools)
        drone_btns.pack(fill=tk.X, pady=(2, 0))
        ttk.Button(drone_btns, text="Из конфига", command=self._agents_from_config).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        ttk.Button(drone_btns, text="Всё из конфига", command=self._game_from_config).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        ttk.Button(self.game_tools, text="Сохранить сценарий…",
                   command=self._save_game_config).pack(fill=tk.X, pady=(2, 0))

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
                 "до нужного радиуса (клик — R из поля)\n"
                 "игра: перетащить дрон ЛКМ — новый старт,\n"
                 "ПКМ по перехватчику — удалить его",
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
        self.game_config = None
        self.auto_view = True
        self._reset()

    @property
    def loaded(self) -> bool:
        """Загружен ли сценарий (рой или игра)."""
        return self.sim is not None or self.game is not None

    def _reset(self) -> None:
        """Пересоздание симуляции из текущего конфига."""
        self._pause()
        if not self.config:
            return
        if is_interception_config(self.config):
            self._reset_game()
            return
        try:
            swarm = build_swarm_from_config(self.config)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка сценария", str(exc))
            return
        self.game = None
        self._show_game_tools(False)
        sim_cfg = self.config.get("simulation", {})
        self.sim = Simulation(
            swarm,
            dt=sim_cfg.get("dt", 0.1),
            duration=sim_cfg.get("duration", 60.0),
        )
        self.finished = False
        self._series_lim = {}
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

    def _game_cfg(self) -> Dict:
        """Действующий конфиг игры: с ручными правками или из файла."""
        return self.game_config if self.game_config is not None else self.config

    def _show_game_tools(self, show: bool) -> None:
        """Кнопки и режимы мыши, которые имеют смысл только в игре."""
        self.save_btn.configure(state=tk.NORMAL if show else tk.DISABLED)
        for widget in (self.game_modes, self.game_tools):
            if show:
                widget.pack(fill=tk.X)
            else:
                widget.pack_forget()
        if not show and self.click_mode.get() in ("intruder", "interceptor"):
            self.click_mode.set("goal")

    def _reset_game(self) -> None:
        """Пересоздание игры перехвата из текущего конфига (с ручными правками)."""
        try:
            game = build_game(self._game_cfg())
        except Exception as exc:  # noqa: BLE001 — в т.ч. ConfigError со списком проблем
            messagebox.showerror("Ошибка сценария игры", str(exc))
            return
        self.sim = None
        self.game = game
        self.finished = game.is_over
        self._series_lim = {}
        self._show_game_tools(True)
        self._sync_goal_entries()
        if self.auto_view:
            self._compute_limits()
        self.status_var.set(f"Игра «{game.name}» загружена. Нажмите «Пуск».")
        if self.finished:
            self._finish_game()
        self._redraw()

    def _save_game_results(self) -> None:
        """Экспорт trajectory.csv и summary.json — как в run_interception.py."""
        if self.game is None:
            return
        out = filedialog.askdirectory(
            initialdir=Path(__file__).resolve().parent / "results",
            title="Каталог для trajectory.csv и summary.json",
        )
        if not out:
            return
        paths = export_episode(self.game, out)
        state = "" if self.game.is_over else " (игра ещё не завершена)"
        self.status_var.set(f"Итоги сохранены в {paths['summary'].parent}{state}")

    # ------------------------------------------------------------------
    # Ручное редактирование игры
    # ------------------------------------------------------------------
    def _edit_game(self, mutate, msg: str) -> bool:
        """Правка конфига игры: проверка, затем перезапуск игры с t = 0.

        Некорректная правка (старт в зоне перехвата, цель в препятствии и т.п.)
        не применяется — проверка та же, что при загрузке YAML.
        """
        cfg = copy.deepcopy(self._game_cfg())
        mutate(cfg)
        errors = validate_config(cfg)
        if errors:
            more = f" (и ещё {len(errors) - 1})" if len(errors) > 1 else ""
            self.status_var.set(f"Не применено: {errors[0]}{more}")
            self._redraw()
            return False
        restarted = self.game is not None and self.game.t > 0
        self._pause()
        self.game_config = cfg
        self._reset_game()
        self.status_var.set(msg + (" — игра начата заново" if restarted else ""))
        return True

    def _altitude(self) -> float:
        """Высота игры (z старта нарушителя): все участники летят на ней."""
        return float(parse_position(self._game_cfg()["intruder"]["start_position"])[2])

    def _point(self, x: float, y: float) -> List[float]:
        """Точка на высоте игры; обычные float (numpy-числа не пишутся в YAML)."""
        return [round(float(x), 2), round(float(y), 2), self._altitude()]

    def _agent_at(self, px: float, py: float) -> Optional[int]:
        """id дрона игры под курсором (в пикселях экрана) или None."""
        if self.game is None:
            return None
        best, best_d = None, float(PICK_PIXELS)
        for a in self.game.state().agents:
            ax_px, ay_px = self.ax.transData.transform((a.x, a.y))
            d = float(np.hypot(ax_px - px, ay_px - py))
            if d <= best_d:
                best, best_d = a.id, d
        return best

    def _move_agent(self, agent_id: int, x: float, y: float) -> None:
        pos = self._point(x, y)

        def mutate(cfg: Dict) -> None:
            if agent_id == cfg["intruder"].get("id", 0):
                cfg["intruder"]["start_position"] = pos
            for a in cfg["interceptors"]["agents"]:
                if a.get("id") == agent_id:
                    a["start_position"] = pos

        self._edit_game(mutate, f"Дрон {agent_id}: старт ({pos[0]:g}, {pos[1]:g})")

    def _set_intruder_start(self, x: float, y: float) -> None:
        assert self.game is not None
        self._move_agent(self.game.intruder_spec.id, x, y)

    def _add_interceptor(self, x: float, y: float) -> None:
        pos = self._point(x, y)
        cfg = self._game_cfg()
        agents = cfg["interceptors"].get("agents") or []
        ids = [a.get("id") for a in agents] + [cfg["intruder"].get("id", 0), 100]
        new_id = max(i for i in ids if isinstance(i, int)) + 1
        agent: Dict = {"id": new_id, "start_position": pos}
        if "max_velocity" not in cfg["interceptors"] and agents:
            # без общей скорости группы берём скорость первого перехватчика
            agent["max_velocity"] = agents[0].get("max_velocity")

        def mutate(c: Dict) -> None:
            c["interceptors"]["agents"] = list(c["interceptors"].get("agents") or []) + [agent]

        self._edit_game(mutate, f"Перехватчик {new_id} добавлен в ({pos[0]:g}, {pos[1]:g})")

    def _remove_interceptor(self, agent_id: int) -> None:
        def mutate(c: Dict) -> None:
            c["interceptors"]["agents"] = [
                a for a in c["interceptors"]["agents"] if a.get("id") != agent_id
            ]

        self._edit_game(mutate, f"Перехватчик {agent_id} удалён")

    def _agents_from_config(self) -> None:
        if self.game is None:
            return
        base = self.config

        def mutate(c: Dict) -> None:
            c["intruder"]["start_position"] = copy.deepcopy(base["intruder"]["start_position"])
            c["interceptors"]["agents"] = copy.deepcopy(base["interceptors"]["agents"])

        self._edit_game(mutate, "Дроны расставлены по конфигу")

    def _game_from_config(self) -> None:
        if self.game is None:
            return
        self._pause()
        self.game_config = None
        self._reset_game()
        self.status_var.set("Цель, препятствия и дроны восстановлены из конфига")

    def _save_game_config(self) -> None:
        """Сохранение отредактированного сценария в YAML."""
        if self.game is None:
            return
        stem = self.config_path.stem if self.config_path else "interception"
        path = filedialog.asksaveasfilename(
            initialdir=CONFIGS_DIR, initialfile=f"{stem}_edited.yaml",
            defaultextension=".yaml", filetypes=[("YAML", "*.yaml *.yml")],
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self._game_cfg(), fh, allow_unicode=True, sort_keys=False)
        self.status_var.set(f"Сценарий сохранён: {path}")
        if Path(path).resolve().parent == CONFIGS_DIR:
            self._refresh_scenarios()

    # ------------------------------------------------------------------
    # Мышь на карте
    # ------------------------------------------------------------------
    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or not self.loaded:
            return
        if event.button == 3:
            # ПКМ: протяжка — сдвиг карты, простой клик — удаление препятствия
            self._pan_start = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim(),
                               event.xdata, event.ydata, False)
        elif event.button == 1:
            mode = self.click_mode.get()
            agent_id = self._agent_at(event.x, event.y)
            if agent_id is not None:
                # дрон игры под курсором — перетаскивание его старта
                self._agent_drag = (agent_id, (event.x, event.y))
            elif mode == "obstacle":
                self._obstacle_start = np.array([event.xdata, event.ydata])
                self._obstacle_press_px = (event.x, event.y)
            elif mode == "intruder" and self.game is not None:
                self._set_intruder_start(event.xdata, event.ydata)
            elif mode == "interceptor" and self.game is not None:
                self._add_interceptor(event.xdata, event.ydata)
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
            self._refresh()
        elif self._agent_drag is not None and event.inaxes is self.ax \
                and event.xdata is not None:
            agent_id, (x0, y0) = self._agent_drag
            if abs(event.x - x0) + abs(event.y - y0) >= DRAG_PIXELS:
                self._agent_preview = (agent_id, np.array([event.xdata, event.ydata]))
                self._refresh()

    def _on_release(self, event) -> None:
        if self._pan_start is not None:
            px0, py0, _xlim, _ylim, dx0, dy0, dragged = self._pan_start
            self._pan_start = None
            if not dragged:
                agent_id = self._agent_at(px0, py0)
                if agent_id is not None:
                    self._remove_agent(agent_id)
                else:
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
        elif self._agent_drag is not None:
            preview = self._agent_preview
            self._agent_drag = None
            self._agent_preview = None
            if preview is not None:
                self._move_agent(preview[0], preview[1][0], preview[1][1])
            else:
                self._refresh()

    def _remove_agent(self, agent_id: int) -> None:
        assert self.game is not None
        if agent_id == self.game.intruder_spec.id:
            self.status_var.set("Нарушителя удалить нельзя — его можно перетащить")
        else:
            self._remove_interceptor(agent_id)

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
        if not self.loaded:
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
        if not self.loaded:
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
        if not self.loaded:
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
        if self.game is not None:
            new = {"center": obs.center.tolist(), "radius": float(radius),
                   "influence_radius": round(float(obs.influence_radius), 3)}

            def mutate(c: Dict) -> None:
                c["obstacles"] = list(c.get("obstacles") or []) + [new]

            if self._edit_game(mutate, f"Препятствие ({obs.center[0]:g}, "
                                       f"{obs.center[1]:g}), R = {radius:g} м"):
                self.obs_radius.set(f"{radius:g}")
            return
        assert self.sim is not None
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
        if self.game is not None:
            # порядок препятствий игры совпадает с порядком в конфиге
            hits = [i for i, o in enumerate(self.game.obstacles)
                    if o.inside([x, y, o.center[2]])]
            if not hits:
                return
            obstacles = self.game.obstacles
            idx = min(hits, key=lambda i: obstacles[i].distance_from(
                [x, y, obstacles[i].center[2]]))
            c = obstacles[idx].center

            def mutate(cfg: Dict) -> None:
                cfg["obstacles"] = [o for i, o in enumerate(cfg.get("obstacles") or [])
                                    if i != idx]

            self._edit_game(mutate, f"Препятствие ({c[0]:g}, {c[1]:g}) удалено")
            return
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
        if self.game is not None:
            self._edit_game(lambda c: c.__setitem__("obstacles", []),
                            "Все препятствия удалены")
            return
        if self.sim is None:
            return
        self.sim.swarm.obstacles.clear()
        self._store_obstacles()
        self.status_var.set("Все препятствия удалены")
        self._redraw()

    def _obstacles_from_config(self) -> None:
        if self.game is not None:
            base = copy.deepcopy(self.config.get("obstacles") or [])
            self._edit_game(lambda c: c.__setitem__("obstacles", base),
                            "Препятствия из конфига восстановлены")
            return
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
        if self.game is not None:
            goal = copy.deepcopy(self.config["intruder"]["goal_position"])
            self._edit_game(lambda c: c["intruder"].__setitem__("goal_position", goal),
                            "Цель из конфига восстановлена")
            return
        if self.sim is None:
            return
        self.custom_goal = None
        goal = parse_position(self.config.get("leader", {}).get("goal_position", [0, 0, 0]))
        self._set_goal(goal[0], goal[1], remember=False)

    def _set_goal(self, x: float, y: float, remember: bool = True) -> None:
        """Перенацеливание роя «на лету» (в т.ч. после завершения прогона).

        В режиме игры цель — часть правил, поэтому игра начинается заново.
        """
        if self.game is not None:
            goal = self._point(x, y)
            self._edit_game(lambda c: c["intruder"].__setitem__("goal_position", goal),
                            f"Новая цель: ({goal[0]:g}, {goal[1]:g})")
            return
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
        if self.game is not None:
            g = self.game.goal
        else:
            assert self.sim is not None
            g = self.sim.swarm.goal_position
        self.goal_x.set(f"{g[0]:g}")
        self.goal_y.set(f"{g[1]:g}")

    def _compute_limits(self) -> None:
        """Границы вида: старт, цель, точки формации у цели и препятствия."""
        if self.game is not None:
            g = self.game
            st = g.state()
            pts = [a.position[:2] for a in st.agents]
            pts += [g.goal[:2] - g.rules.goal_radius, g.goal[:2] + g.rules.goal_radius]
            for o in g.obstacles:
                pts += [o.center[:2] - o.influence_radius, o.center[:2] + o.influence_radius]
            arr = np.array(pts)
            lo, hi = arr.min(axis=0) - 3.0, arr.max(axis=0) + 3.0
            self.xlim, self.ylim = (lo[0], hi[0]), (lo[1], hi[1])
            return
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
        if not self.loaded:
            self._on_select()
            if not self.loaded:
                self.status_var.set("Сначала выберите сценарий")
                return
        if self.finished:
            self._reset()
        if not self.running:
            self.running = True
            self.status_var.set("Идёт игра…" if self.game is not None else "Идёт симуляция…")
            self._tick()

    def _pause(self) -> None:
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.loaded and not self.finished:
            self.status_var.set("Пауза")

    def _single_step(self) -> None:
        if not self.loaded or self.finished:
            return
        self._pause()
        self._advance(1)
        self._refresh()

    def _tick(self) -> None:
        if not self.running:
            return
        self._advance(self.speed.get())
        self._refresh()
        if self.running:
            self.after_id = self.root.after(FRAME_MS, self._tick)

    def _advance(self, n_steps: int) -> None:
        """Выполнение n шагов симуляции с проверкой условий завершения."""
        if self.game is not None:
            for _ in range(n_steps):
                self.game.step()
                if self.game.is_over:
                    self._finish_game()
                    return
            return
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
        self._stop_animation()
        assert self.sim is not None
        s = self.sim.summary()
        self.status_var.set(
            f"{reason}. t = {s['time']} с, "
            f"мин. дистанция = {s['min_distance_overall']} м"
        )

    def _finish_game(self) -> None:
        """Остановка анимации по исходу игры."""
        assert self.game is not None
        self._stop_animation()
        r = self.game.result
        msg = f"{OUTCOME_LABELS[r.outcome]}: t = {r.end_time:.2f} с"
        if r.outcome is Outcome.CAPTURE:
            msg += f", перехватчик {r.captor_id}"
        self.status_var.set(msg)

    def _stop_animation(self) -> None:
        self.running = False
        self.finished = True
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def _record_metrics(self) -> None:
        assert self.sim is not None
        sw = self.sim.swarm
        self.hist_t.append(self.sim.t)
        self.hist_ferr.append(sw.formation_error())
        md = sw.min_distance()
        self.hist_mind.append(md if np.isfinite(md) else np.nan)

    # ------------------------------------------------------------------
    # Отрисовка
    #
    # Сцена строится целиком (_redraw) только при загрузке, сбросе, правке
    # карты, смене масштаба и т.п. Статичные элементы (сетка, препятствия,
    # цель, старты, легенда) попадают в кэшированный фон. Каждый кадр (_refresh)
    # обновляет данные движущихся элементов (animated=True), рисует их поверх
    # фона и копирует результат в окно (blitting). Границы осей меняются редко
    # (вид — при вылете дрона за край, графики — удвоением шкалы), и только
    # тогда кадр перерисовывается полностью.
    # ------------------------------------------------------------------
    def _redraw(self) -> None:
        """Полная перерисовка: новая сцена, фон для blitting."""
        if not self.loaded:
            return
        if self.game is not None:
            self._build_scene_game()
        else:
            self._build_scene_swarm()
        self._apply_limits()
        self.canvas.draw()
        if self._wanted_view() != self._shown_view:
            # constrained layout сдвинул оси — пересчёт равного масштаба
            self._apply_limits()
            self.canvas.draw()
        self._background = self.canvas.copy_from_bbox(self.fig.bbox)
        self._blit_dynamic()
        self._update_text()

    def _refresh(self) -> None:
        """Быстрый кадр: обновить движущиеся элементы поверх готового фона."""
        if not self.loaded:
            return
        if self._background is None or self._scene_outdated():
            self._redraw()
            return
        self._update_dynamic()
        if self._limits_outdated():
            self._redraw()
            return
        self.canvas.restore_region(self._background)
        self._blit_dynamic()
        self._update_text()

    def _blit_dynamic(self) -> None:
        for artist in self._animated:
            self.fig.draw_artist(artist)
        self.canvas.blit(self.fig.bbox)

    def _update_text(self) -> None:
        if self.game is not None:
            self._update_game_metrics_text(self.game.state())
        else:
            self._update_metrics_text()

    def _scene_outdated(self) -> bool:
        """Сцена зависит от исхода игры (метка «Перехват» в легенде)."""
        return self.game is not None and self.game.outcome is not self._scene_outcome

    # --- границы осей ------------------------------------------------------
    def _wanted_view(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Границы карты; в авто-режиме расширяются, если дроны вылетели за них."""
        if self.auto_view and self._agent_xy:
            xs = [p[0] for p in self._agent_xy]
            ys = [p[1] for p in self._agent_xy]
            self.xlim = (min(self.xlim[0], min(xs) - 2), max(self.xlim[1], max(xs) + 2))
            self.ylim = (min(self.ylim[0], min(ys) - 2), max(self.ylim[1], max(ys) + 2))
        return self._equal_scale_limits()

    def _wanted_series_limits(self, ax, line, floor: float) -> Tuple[float, float]:
        """Шкала графика: время растёт удвоением, ось Y — с запасом 30%."""
        xmax, ymax = self._series_lim.get(ax, (min(10.0, self._time_cap), 0.0))
        xs = np.asarray(line.get_xdata(), dtype=float)
        ys = np.asarray(line.get_ydata(), dtype=float)
        t = float(xs[-1]) if xs.size else 0.0
        while xmax < t - 1e-9 and xmax < self._time_cap:
            xmax = min(xmax * 2, self._time_cap)
        xmax = max(xmax, t)
        finite = ys[np.isfinite(ys)]
        peak = max(float(finite.max()) if finite.size else 0.0, floor)
        if peak > ymax or ymax <= 0:
            ymax = peak * 1.3 if peak > 0 else 1.0
        return xmax, ymax

    def _apply_limits(self) -> None:
        xlim, ylim = self._wanted_view()
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self._shown_view = (xlim, ylim)
        for ax, line, floor in self._series:
            xmax, ymax = self._wanted_series_limits(ax, line, floor)
            self._series_lim[ax] = (xmax, ymax)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, ymax)

    def _limits_outdated(self) -> bool:
        if self._wanted_view() != self._shown_view:
            return True
        return any(self._wanted_series_limits(ax, line, floor) != self._series_lim[ax]
                   for ax, line, floor in self._series)

    # --- общие элементы сцены ------------------------------------------------
    def _begin_scene(self, title: str) -> None:
        ax = self.ax
        ax.clear()
        self._title = ax.set_title(title, animated=True)
        ax.set_xlabel("X, м")
        ax.set_ylabel("Y, м")
        ax.grid(True, alpha=0.3)
        self._animated = [self._title]
        self._series = []

    def _draw_obstacles(self, obstacles) -> None:
        ax = self.ax
        for o in obstacles:
            c = o.center[:2]
            ax.add_patch(Circle(c, o.influence_radius, fill=False, ls="--",
                                ec="#d08a2b", alpha=0.7))
            ax.add_patch(Circle(c, o.radius, color="#7a7a7a", alpha=0.6))

    def _add_previews(self) -> None:
        """Превью нового препятствия и перетаскиваемого дрона (скрыты до протяжки)."""
        ax = self.ax
        grey = "#444444"
        circle = Circle((0, 0), 1.0, fill=False, ec=grey, lw=1.5, ls="--", animated=True)
        ax.add_patch(circle)
        plus, = ax.plot([], [], marker="+", color=grey, ms=10, ls="none", animated=True)
        obs_text = ax.annotate("", (0, 0), xytext=(8, -14), textcoords="offset points",
                               fontsize=8, color=grey, animated=True)
        link, = ax.plot([], [], color=grey, lw=1, ls=":", animated=True)
        ghost, = ax.plot([], [], marker="^", mfc="none", mec=grey, ms=12, ls="none",
                         animated=True)
        agent_text = ax.annotate("", (0, 0), xytext=(8, -14), textcoords="offset points",
                                 fontsize=8, color=grey, animated=True)
        self._preview_artists = (circle, plus, obs_text, link, ghost, agent_text)
        self._animated += list(self._preview_artists)

    def _update_previews(self, agent_positions: Dict[int, Tuple[float, float]]) -> None:
        circle, plus, obs_text, link, ghost, agent_text = self._preview_artists
        obs = self._obstacle_preview
        for artist in (circle, plus, obs_text):
            artist.set_visible(obs is not None)
        if obs is not None:
            c, r = obs
            circle.set_center(c)
            circle.set_radius(max(r, 1e-6))
            plus.set_data([c[0]], [c[1]])
            obs_text.xy = (c[0], c[1])
            obs_text.set_text(f"R = {r:.2f}")
        drag = self._agent_preview
        visible = drag is not None and drag[0] in agent_positions
        for artist in (link, ghost, agent_text):
            artist.set_visible(visible)
        if visible:
            assert drag is not None
            agent_id, xy = drag
            x0, y0 = agent_positions[agent_id]
            link.set_data([x0, xy[0]], [y0, xy[1]])
            is_intruder = self.game is not None and agent_id == self.game.intruder_spec.id
            ghost.set_marker("D" if is_intruder else "^")
            ghost.set_data([xy[0]], [xy[1]])
            agent_text.xy = (xy[0], xy[1])
            agent_text.set_text(f"({xy[0]:.1f}, {xy[1]:.1f})")

    def _add_agent(self, x: float, y: float, label_id: int, color: str, marker: str,
                   ms: float, label: str) -> Dict:
        """Движущиеся элементы дрона: след, маркер, подпись, вектор скорости."""
        ax = self.ax
        ax.plot(x, y, marker="o", mfc="none", mec=color, ms=7)  # старт — в фоне
        trail, = ax.plot([], [], color=color, lw=1.3, alpha=0.7, animated=True)
        mark, = ax.plot([], [], marker=marker, color=color, ms=ms, ls="none",
                        label=label, animated=True)
        text = ax.annotate(str(label_id), (x, y), xytext=(6, 6),
                           textcoords="offset points", fontsize=8, animated=True)
        arrow = FancyArrow(x, y, 1e-9, 0.0, width=0.001, head_width=0.25, color=color,
                           alpha=0.8, length_includes_head=True, animated=True)
        ax.add_patch(arrow)
        self._animated += [trail, arrow, mark, text]
        return {"trail": trail, "mark": mark, "text": text, "arrow": arrow}

    @staticmethod
    def _move_agent_artists(art: Dict, trail: np.ndarray, x: float, y: float,
                            velocity: np.ndarray) -> None:
        art["trail"].set_data(trail[:, 0], trail[:, 1])
        art["mark"].set_data([x], [y])
        art["text"].xy = (x, y)
        vx, vy = float(velocity[0]) * 0.5, float(velocity[1]) * 0.5
        moving = vx * vx + vy * vy > 1e-12
        art["arrow"].set_visible(moving)
        if moving:
            art["arrow"].set_data(x=x, y=y, dx=vx, dy=vy)

    def _add_series(self, ax, color: str, title: str, floor: float = 0.0,
                    floor_color: str = "", floor_label: Optional[str] = None):
        """График метрики во времени; порог floor_label (если задан) — линия в фоне."""
        ax.clear()
        line, = ax.plot([], [], color=color, animated=True)
        if floor_label:
            ax.axhline(floor, color=floor_color, ls="--", lw=1, label=floor_label)
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(title, fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)
        self._animated.append(line)
        self._series.append((ax, line, floor))
        return line

    def _update_dynamic(self) -> None:
        if self._update_scene is not None:
            self._update_scene()

    # --- режим роя ------------------------------------------------------------
    def _build_scene_swarm(self) -> None:
        assert self.sim is not None
        sw = self.sim.swarm
        ax = self.ax
        name = self.config.get("name", "")
        self._scene_outcome = None
        self._time_cap = self.sim.duration
        self._begin_scene(name)

        self._draw_obstacles(sw.obstacles)
        g = sw.goal_position
        ax.plot(g[0], g[1], marker="*", color=GOAL_COLOR, ms=18, ls="none", label="Цель")

        show_safe = self.show_safe.get()
        show_targets = self.show_targets.get()
        safe = sw.collision_avoidance.safe_distance
        drones = []
        for i, (d, trail) in enumerate(zip(sw.drones, self.trails)):
            col = LEADER_COLOR if d.is_leader else FOLLOWER_COLORS[i % len(FOLLOWER_COLORS)]
            art = self._add_agent(
                trail[0][0], trail[0][1], d.id, col, "^" if d.is_leader else "o",
                12 if d.is_leader else 9, f"{'Лидер' if d.is_leader else 'Дрон'} {d.id}",
            )
            if show_safe:
                art["safe"] = Circle((d.x, d.y), safe / 2, fill=False, ec=col, alpha=0.4,
                                     animated=True)
                ax.add_patch(art["safe"])
                self._animated.append(art["safe"])
            if show_targets and not d.is_leader:
                art["tgt"], = ax.plot([], [], marker="x", color=col, ms=7, alpha=0.6,
                                      ls="none", animated=True)
                art["tgt_link"], = ax.plot([], [], color=col, lw=0.6, ls=":", alpha=0.6,
                                           animated=True)
                self._animated += [art["tgt"], art["tgt_link"]]
            drones.append((d, trail, art))
        self._add_previews()
        ax.legend(loc="best", fontsize=8, framealpha=0.8)

        ferr = self._add_series(self.ax_ferr, "#1f77b4", "Ошибка формации, м")
        mind = self._add_series(self.ax_mind, "#9467bd", "Мин. дистанция между дронами, м",
                                safe, "#d62728", "safe_distance")

        def update() -> None:
            assert self.sim is not None
            self._title.set_text(f"{name}   t = {self.sim.t:5.1f} с")
            for d, trail, art in drones:
                self._move_agent_artists(art, np.asarray(trail), d.x, d.y, d.velocity)
                if "safe" in art:
                    art["safe"].set_center((d.x, d.y))
                if "tgt" in art:
                    tgt = sw.formation_target(d)
                    art["tgt"].set_data([tgt[0]], [tgt[1]])
                    art["tgt_link"].set_data([d.x, tgt[0]], [d.y, tgt[1]])
            self._agent_xy = [(d.x, d.y) for d in sw.drones]
            self._update_previews({d.id: (d.x, d.y) for d in sw.drones})
            ferr.set_data(self.hist_t, self.hist_ferr)
            mind.set_data(self.hist_t, self.hist_mind)

        self._update_scene = update
        update()

    # --- режим игры -----------------------------------------------------------
    def _build_scene_game(self) -> None:
        assert self.game is not None
        game = self.game
        st = game.state()
        cache = self._episode
        cache.sync(game.recorder)
        ax = self.ax
        self._scene_outcome = st.outcome
        self._time_cap = game.rules.time_limit
        self._begin_scene(game.name)

        self._draw_obstacles(game.obstacles)
        g = st.goal
        ax.add_patch(Circle(g[:2], st.goal_radius, color=GOAL_COLOR, alpha=0.25))
        ax.add_patch(Circle(g[:2], st.goal_radius, fill=False, ec=GOAL_COLOR, lw=1.2))
        ax.plot(g[0], g[1], marker="*", color=GOAL_COLOR, ms=18, ls="none", label="Цель")

        # зона перехвата вокруг нарушителя
        capture_zone = Circle((0, 0), st.capture_radius, fill=False, ec=INTRUDER_COLOR,
                              ls="--", lw=1.2, alpha=0.8, animated=True)
        ax.add_patch(capture_zone)
        self._animated.append(capture_zone)

        agents = []
        for i, a in enumerate(st.agents):
            start = cache.trails[a.id][0]
            if i == 0:
                art = self._add_agent(start[0], start[1], a.id, INTRUDER_COLOR, "D", 10,
                                      f"Нарушитель {a.id}")
            else:
                art = self._add_agent(
                    start[0], start[1], a.id,
                    INTERCEPTOR_COLORS[(i - 1) % len(INTERCEPTOR_COLORS)], "^", 11,
                    f"Перехватчик {a.id}",
                )
            agents.append((a.id, art))

        captured = st.outcome is Outcome.CAPTURE and game.captor_id is not None
        capture_link, = ax.plot([], [], color="k", lw=1.5, animated=True)
        capture_mark, = ax.plot([], [], marker="X", color="k", ms=14, ls="none",
                                label="Перехват" if captured else None, animated=True)
        self._animated += [capture_link, capture_mark]
        self._add_previews()
        ax.legend(loc="best", fontsize=8, framealpha=0.8)

        goal_line = self._add_series(self.ax_ferr, INTRUDER_COLOR, "Нарушитель → цель, м",
                                     st.goal_radius, GOAL_COLOR, "goal_radius")
        near_line = self._add_series(
            self.ax_mind, "#1f77b4", "Мин. дистанция нарушитель — перехватчики, м",
            st.capture_radius, INTRUDER_COLOR, "capture_radius",
        )

        def update() -> None:
            st = game.state()
            cache.sync(game.recorder)
            self._title.set_text(
                f"{game.name}   t = {st.t:5.1f} с   [{OUTCOME_LABELS[st.outcome]}]"
            )
            positions = {}
            for agent_id, art in agents:
                a = st.agent(agent_id)
                positions[agent_id] = (a.x, a.y)
                self._move_agent_artists(art, cache.trail(agent_id), a.x, a.y, a.velocity)
            intruder = st.intruder
            capture_zone.set_center((intruder.x, intruder.y))
            if captured:
                c = st.agent(game.captor_id)  # type: ignore[arg-type]
                capture_link.set_data([c.x, intruder.x], [c.y, intruder.y])
                capture_mark.set_data([intruder.x], [intruder.y])
            self._agent_xy = list(positions.values())
            self._update_previews(positions)
            goal_line.set_data(cache.t, cache.goal)
            near_line.set_data(cache.t, cache.near)

        self._update_scene = update
        update()

    def _update_game_metrics_text(self, st) -> None:
        assert self.game is not None
        game = self.game
        r = game.result
        nearest_id, nearest = st.nearest_interceptor()
        lines = [
            f"Время:                 {st.t:5.1f} / {game.rules.time_limit:g} с",
            f"Состояние:             {OUTCOME_LABELS[st.outcome]}",
            f"До цели:               {st.intruder_goal_distance():6.2f} м",
            f"Ближайший перехватчик: {nearest:6.2f} м (id {nearest_id})",
            f"Минимум до цели:       {r.min_intruder_goal_distance:6.2f} м",
            f"Мин. до перехватчика:  {r.min_interceptor_intruder_distance:6.2f} м",
        ]
        if st.outcome.is_terminal:
            lines.append("")
            lines.append(f"Исход:                 {OUTCOME_LABELS[st.outcome]}")
            if st.outcome is Outcome.CAPTURE:
                lines.append(f"Время перехвата:       {r.capture_time:.2f} с")
                lines.append(f"Перехватчик:           {r.captor_id}")
            elif st.outcome is Outcome.BREAKTHROUGH:
                lines.append(f"Время прорыва:         {r.end_time:.2f} с")
        self.metrics_var.set("\n".join(lines))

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
