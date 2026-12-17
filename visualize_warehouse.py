"""Launch the interactive AI Forklift warehouse viewer."""

from direct.gui.DirectGui import DirectButton, DirectEntry, DirectFrame, DirectOptionMenu
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import ClockObject, TextNode, loadPrcFileData

from forklift_env import SCENARIOS, TIME_STEP
from warehouse_scene import WarehouseScene
from warehouse_session import ACTIONS, CONTROLLERS, WarehouseSession


PANEL = (0.071, 0.105, 0.14, 1)
FIELD = (0.13, 0.18, 0.23, 1)
TEXT = (0.92, 0.96, 0.97, 1)
MUTED = (0.65, 0.75, 0.81, 1)
ACCENT = (0.29, 0.91, 0.76, 1)
ALERT = (1, 0.45, 0.38, 1)
PANEL_WIDTH = 0.67


class Dashboard:
    def __init__(self, app):
        self.app = app
        self.panel = DirectFrame(parent=app.a2dTopRight, frameSize=(-PANEL_WIDTH, 0, -2, 0),
                                 frameColor=PANEL)
        self._text("AI FORKLIFT", -0.615, -0.105, 0.062)
        self._text("Warehouse simulation", -0.615, -0.165, 0.032, MUTED)
        self._text("CONTROLLER", -0.615, -0.255, 0.024, ACCENT)
        self.controller = self._menu(CONTROLLERS, 2, -0.604, -0.316, 0.50)
        self._text("SCENARIO", -0.615, -0.419, 0.024, ACCENT)
        self._text("EPISODE SEED", -0.306, -0.419, 0.024, ACCENT)
        self.scenario = self._menu(tuple(SCENARIOS), 0, -0.604, -0.480, 0.24)
        self.seed = DirectEntry(parent=self.panel, initialText="42", scale=0.041,
                                width=5.5, numLines=1, pos=(-0.293, 0, -0.480),
                                frameColor=FIELD, text_fg=TEXT, relief=1,
                                command=lambda _: app.reset(), overflow=True)

        self.play = self._button("Start", -0.535, -0.600, app.toggle, accent=True)
        self._button("Reset", -0.335, -0.600, app.reset)
        self._button("Step", -0.135, -0.600, app.single_step)
        self._text("CAMERA", -0.615, -0.698, 0.024, ACCENT)
        self._text("SPEED", -0.245, -0.698, 0.024, ACCENT)
        self.camera = self._menu(("Isometric", "Top-down", "Follow forklift"), 0,
                                 -0.604, -0.760, 0.31, app.set_camera)
        self.speed = self._menu(("0.5x", "1x", "2x", "4x", "8x"), 1,
                                -0.234, -0.760, 0.15, app.set_speed)

        self._text("LIVE EPISODE", -0.615, -0.886, 0.024, ACCENT)
        self.context = self._text("", -0.615, -0.940, 0.031, MUTED)
        self.status = self._text("", -0.615, -1.036, 0.060)
        self._text("Action\nStep\nReward\nTotal reward\nCarrying\nPicked up\nWorker",
                   -0.615, -1.134, 0.035, MUTED)
        self.details = self._text("", -0.371, -1.134, 0.035)
        self.message = self._text("", -0.615, -1.557, 0.030, ALERT)
        self._text("Space  Play / pause    N  Step", -0.615, -1.708, 0.025, MUTED)
        self._text("Right-drag  Rotate    Wheel  Zoom", -0.615, -1.756, 0.025, MUTED)
        self._text("Reset applies controller, scenario, and seed.", -0.615, -1.835, 0.023, MUTED)

        self._text("12 x 10 WAREHOUSE", 0.075, -0.10, 0.035, TEXT, app.a2dTopLeft)
        self._text("Yellow  Forklift    Orange  Worker    Teal  Dock",
                   0.075, -0.154, 0.026, MUTED, app.a2dTopLeft)

    def _text(self, text, x, z, scale, color=TEXT, parent=None):
        return OnscreenText(parent=self.panel if parent is None else parent, text=text,
                            pos=(x, z), align=TextNode.ALeft, scale=scale, fg=color,
                            mayChange=True)

    def _menu(self, items, selected, x, z, width, command=None):
        return DirectOptionMenu(parent=self.panel, items=list(items), initialitem=selected,
                                pos=(x, 0, z), scale=0.041, frameColor=FIELD,
                                frameSize=(-0.32, width / 0.041, -0.51, 1.02),
                                text_fg=TEXT, item_frameColor=FIELD, item_text_fg=TEXT,
                                highlightColor=(0.2, 0.31, 0.37, 1), command=command,
                                popupMarker_frameColor=MUTED, relief=1)

    def _button(self, text, x, z, command, accent=False):
        return DirectButton(parent=self.panel, text=text, pos=(x, 0, z), scale=0.038,
                            frameSize=(-2.38, 2.38, -0.58, 1.10), relief=1,
                            frameColor=ACCENT if accent else FIELD,
                            text_fg=PANEL if accent else TEXT, command=command)

    def selection(self):
        return self.controller.get(), self.scenario.get(), int(self.seed.get().strip())

    def sync(self, session, state):
        self.context.setText(f"{session.controller}   /   {session.scenario}   /   Seed {session.seed}")
        if session.finished:
            status = state.status
        elif session.running:
            status = "Running"
        else:
            status = "Paused" if state.steps else "Ready"
        self.status.setText(status)
        self.status.setFg(ALERT if status in ("Collision", "Timeout") else ACCENT)
        self.play["text"] = "Pause" if session.running else "Resume" if status == "Paused" else "Start"
        action = ACTIONS[session.action] if session.action is not None else "-"
        worker_x, worker_y = state.worker
        self.details.setText(
            f"{action}\n{state.steps}\n{session.reward:+.2f}\n{session.total_reward:+.2f}\n"
            f"{'Yes' if state.carrying else 'No'}\n{'Yes' if state.picked_up else 'No'}\n"
            f"({worker_x:.2f}, {worker_y:.2f})"
        )
        messages = {
            "Delivered": "Pallet delivered to the dock.",
            "Collision": f"Impact with {state.collision_kind}.",
            "Timeout": "Episode step limit reached.",
        }
        self.message.setText(self.app.error or messages.get(status, ""))
        self.message.setFg(ALERT if self.app.error or status != "Delivered" else ACCENT)


class WarehouseApp(ShowBase):
    def __init__(self, window_type=None):
        loadPrcFileData("", "\n".join((
            "window-title AI Forklift | Warehouse Simulator", "win-size 1440 900",
            "audio-library-name null", "sync-video true",
            "model-cache-dir", "model-cache-models false",
            "multisamples 0" if window_type == "offscreen" else "multisamples 4",
        )))
        super().__init__(windowType=window_type)
        self.disableMouse()
        self.setBackgroundColor(0.053, 0.078, 0.105, 1)
        self.camLens.setFov(48)
        self.camLens.setNearFar(0.1, 100)
        self.session = WarehouseSession()
        self.scene = WarehouseScene(self)
        self.clock = ClockObject.getGlobalClock()
        self.elapsed = 0.0
        self.speed = 1.0
        self.error = ""
        self.dragging = False
        self.last_mouse_x = None
        self.dashboard = Dashboard(self)
        self.accept("space", self._shortcut, [self.toggle])
        self.accept("n", self._shortcut, [self.single_step])
        self.accept("mouse3", self._drag, [True])
        self.accept("mouse3-up", self._drag, [False])
        self.accept("wheel_up", self._zoom, [0.90])
        self.accept("wheel_down", self._zoom, [1.11])
        self._resize()
        self._refresh()
        self.scene.update_camera(self.session.state, 1)
        self.taskMgr.add(self._update, "warehouse simulation")

    def _resize(self):
        width, height = self.win.getXSize(), self.win.getYSize()
        if width > 0 and height > 0:
            right = max(0.45, 1 - PANEL_WIDTH * height / (2 * width))
            self.camNode.getDisplayRegion(0).setDimensions(0, right, 0, 1)
            self.camLens.setAspectRatio(width * right / height)

    def windowEvent(self, window):
        super().windowEvent(window)
        if window == self.win and hasattr(self, "dashboard"):
            self._resize()

    def _shortcut(self, action):
        if not self.dashboard.seed["focus"]:
            action()

    def _drag(self, enabled):
        self.dragging = enabled
        self.last_mouse_x = None

    def _zoom(self, factor):
        self.scene.zoom = min(1.7, max(0.50, self.scene.zoom * factor))

    def set_speed(self, speed):
        self.speed = float(speed.removesuffix("x"))

    def set_camera(self, mode):
        self.scene.mode = mode
        self.scene.zoom = 1.0

    def reset(self):
        self.dashboard.seed["focus"] = False
        try:
            self.session.reset(*self.dashboard.selection())
        except ValueError:
            self.error = "Enter a nonnegative integer seed."
            self._refresh()
            return False
        self.error = ""
        self.elapsed = 0.0
        self._refresh()
        return True

    def toggle(self):
        if self.session.running:
            self.session.pause()
        else:
            current = (self.session.controller, self.session.scenario, self.session.seed)
            try:
                changed = self.dashboard.selection() != current
            except ValueError:
                self.reset()
                return
            if (changed or self.session.finished) and not self.reset():
                return
            self._run(self.session.start)
        self.elapsed = 0.0
        self._refresh()

    def _run(self, operation):
        try:
            operation()
            self.error = ""
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            self.session.pause()
            self.error = "Simulation could not advance. See terminal."
            print(f"Warehouse viewer: {error}", flush=True)

    def single_step(self):
        self.session.pause()
        self.elapsed = 0.0
        self._run(self.session.step)
        self._refresh()

    def _refresh(self):
        state = self.session.state
        self.scene.sync(state)
        self.dashboard.sync(self.session, state)

    def _update(self, task):
        dt = min(self.clock.getDt(), 0.2)
        if self.session.running:
            self.elapsed += dt * self.speed
            while self.elapsed >= TIME_STEP and self.session.running:
                self.elapsed -= TIME_STEP
                self._run(self.session.step)
                self._refresh()
        if self.dragging and self.mouseWatcherNode and self.mouseWatcherNode.hasMouse():
            x = self.mouseWatcherNode.getMouseX()
            if self.last_mouse_x is not None:
                self.scene.orbit -= (x - self.last_mouse_x) * 110
            self.last_mouse_x = x
        self.scene.update_camera(self.session.state, dt)
        return task.cont

    def destroy(self):
        if hasattr(self, "session"):
            self.session.close()
        super().destroy()


if __name__ == "__main__":
    WarehouseApp().run()
