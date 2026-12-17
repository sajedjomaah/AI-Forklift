"""Panda3D scene built from the warehouse's real coordinates."""

from math import cos, degrees, exp, radians, sin, tau

from panda3d.core import (
    AmbientLight, DirectionalLight, Geom, GeomNode, GeomTriangles,
    GeomVertexData, GeomVertexFormat, GeomVertexWriter, LineSegs, NodePath, Vec3,
)

from forklift_env import DELIVERY_RADIUS, FORKLIFT_RADIUS, HEIGHT, SHELVES, WIDTH, WORKER_RADIUS


YELLOW = (1.0, 0.69, 0.12, 1)
DARK = (0.12, 0.17, 0.22, 1)
METAL = (0.48, 0.57, 0.64, 1)
TEAL = (0.18, 0.88, 0.70, 1)
RED = (1.0, 0.2, 0.22, 1)


def unit_cube():
    """Make a centered cube with flat normals for lighting."""
    vertices = GeomVertexData("cube", GeomVertexFormat.getV3n3(), Geom.UHStatic)
    position = GeomVertexWriter(vertices, "vertex")
    normal = GeomVertexWriter(vertices, "normal")
    triangles = GeomTriangles(Geom.UHStatic)
    for axis in range(3):
        for sign in (-1, 1):
            n = Vec3()
            n[axis] = sign
            u = Vec3()
            u[(axis + 1) % 3] = 1
            v = n.cross(u)
            start = position.getWriteRow()
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                position.addData3((n + u * a + v * b) * 0.5)
                normal.addData3(n)
            triangles.addVertices(start, start + 1, start + 2)
            triangles.addVertices(start, start + 2, start + 3)
    geometry = Geom(vertices)
    geometry.addPrimitive(triangles)
    node = GeomNode("cube")
    node.addGeom(geometry)
    return NodePath(node)


class WarehouseScene:
    def __init__(self, app):
        self.app = app
        self.root = app.render.attachNewNode("warehouse")
        self.cube = unit_cube()

        self._warehouse()
        self.forklift = self._forklift()
        self.worker = self._worker()
        self.pallet = self._pallet()
        self.dock = self._dock()
        self.patrol = self.root.attachNewNode("worker patrol")
        self.patrol_key = None
        self.impact = self._ring(self.root, FORKLIFT_RADIUS + 0.2, RED, 5)
        self.camera_target = Vec3(WIDTH / 2, HEIGHT / 2, 0)
        self.camera_position = Vec3(14, -15, 19)
        self.orbit = -64
        self.zoom = 1.0
        self.mode = "Isometric"

    def _box(self, parent, center, size, color):
        box = self.cube.copyTo(parent)
        box.setPos(*center)
        box.setScale(*size)
        box.setColor(*color)
        return box

    def _ring(self, parent, radius, color, thickness=2):
        line = LineSegs()
        line.setThickness(thickness)
        line.setColor(*color)
        for i in range(49):
            angle = tau * i / 48
            point = (radius * cos(angle), radius * sin(angle), 0.04)
            if i == 0:
                line.moveTo(*point)
            else:
                line.drawTo(*point)
        node = parent.attachNewNode(line.create())
        node.setLightOff()
        return node

    def _warehouse(self):
        box = self._box
        root = self.root
        box(root, (WIDTH / 2, HEIGHT / 2, -0.19), (WIDTH + 0.45, HEIGHT + 0.45, 0.32), DARK)
        for x in range(int(WIDTH)):
            for y in range(int(HEIGHT)):
                tone = 0.36 + 0.023 * ((x + y) % 2)
                box(root, (x + 0.5, y + 0.5, -0.055), (0.992, 0.992, 0.11),
                    (tone, tone + 0.055, tone + 0.085, 1))
        for y in (0, HEIGHT):
            box(root, (WIDTH / 2, y, 0.12), (WIDTH, 0.075, 0.24), METAL)
        for x in (0, WIDTH):
            box(root, (x, HEIGHT / 2, 0.12), (0.075, HEIGHT, 0.24), METAL)
        for x in (0, WIDTH):
            for y in (0, HEIGHT):
                box(root, (x, y, 0.26), (0.16, 0.16, 0.52), YELLOW)
        for left, bottom, right, top in SHELVES:
            w, d = right - left, top - bottom
            x, y = (left + right) / 2, (bottom + top) / 2
            box(root, (x, y, 0.02), (w, d, 0.04), DARK)
            for post_x in (left + 0.065, right - 0.065):
                for post_y in (bottom + 0.065, top - 0.065):
                    box(root, (post_x, post_y, 0.83), (0.13, 0.13, 1.66), (0.21, 0.43, 0.59, 1))
            for level in (0.18, 0.77, 1.36):
                box(root, (x, y, level), (w, d, 0.095), (0.85, 0.32, 0.15, 1))
                for i in range(3):
                    box(root, (x, bottom + (i + 0.5) * d / 3, level + 0.21),
                        (w * 0.77, d * 0.24, 0.31), (0.62, 0.46 + 0.05 * i, 0.29, 1))

        ambient = AmbientLight("fill")
        ambient.setColor((0.55, 0.60, 0.68, 1))
        root.setLight(root.attachNewNode(ambient))
        sun = DirectionalLight("warehouse lighting")
        sun.setColor((0.71, 0.68, 0.60, 1))
        sun_node = root.attachNewNode(sun)
        sun_node.setHpr(-34, -53, 0)
        root.setLight(sun_node)

    def _forklift(self):
        lift = self.root.attachNewNode("forklift")
        box = self._box
        box(lift, (-0.045, 0, 0.015), (0.64, 0.49, 0.018), DARK)
        box(lift, (-0.055, 0, 0.20), (0.55, 0.39, 0.25), YELLOW)
        box(lift, (-0.11, 0, 0.39), (0.20, 0.24, 0.12), DARK)
        for x in (-0.21, 0.14):
            for y in (-0.21, 0.21):
                box(lift, (x, y, 0.10), (0.15, 0.09, 0.18), DARK)
                box(lift, (x, y * 1.22, 0.10), (0.06, 0.018, 0.06), METAL)
        for y in (-0.16, 0.16):
            box(lift, (0.22, y, 0.46), (0.055, 0.045, 0.79), DARK)
            box(lift, (0.39, y, 0.08), (0.36, 0.048, 0.055), METAL)
            box(lift, (-0.22, y, 0.59), (0.045, 0.045, 0.55), DARK)
        box(lift, (-0.005, 0, 0.89), (0.52, 0.42, 0.065), YELLOW)
        box(lift, (-0.13, 0, 0.945), (0.10, 0.10, 0.055), (1, 0.42, 0.08, 1))
        for angle in (-28, 28):
            arrow = box(lift, (0.75, 0.066 if angle < 0 else -0.066, 0.045),
                        (0.23, 0.042, 0.032), YELLOW)
            arrow.setH(angle)
        box(lift, (0.65, 0, 0.045), (0.32, 0.045, 0.032), YELLOW)
        return lift

    def _worker(self):
        worker = self.root.attachNewNode("worker")
        self._ring(worker, WORKER_RADIUS, (1, 0.48, 0.36, 1))
        box = self._box
        box(worker, (0, 0, 0.015), (0.32, 0.29, 0.02), DARK)
        for side in (-1, 1):
            box(worker, (0, side * 0.072, 0.19), (0.095, 0.086, 0.34), DARK)
            box(worker, (0, side * 0.16, 0.48), (0.085, 0.06, 0.25), (0.91, 0.36, 0.16, 1))
        box(worker, (0, 0, 0.51), (0.16, 0.26, 0.30), (1, 0.48, 0.19, 1))
        box(worker, (0, 0, 0.52), (0.166, 0.263, 0.045), (1, 0.93, 0.68, 1))
        box(worker, (0, 0, 0.735), (0.14, 0.15, 0.16), (0.81, 0.58, 0.39, 1))
        box(worker, (0.012, 0, 0.82), (0.20, 0.20, 0.074), (1, 0.86, 0.28, 1))
        return worker

    def _pallet(self):
        pallet = self.root.attachNewNode("pallet")
        for y in (-0.13, 0, 0.13):
            self._box(pallet, (0, y, 0.085), (0.4, 0.075, 0.045), (0.68, 0.41, 0.20, 1))
        for x in (-0.15, 0.15):
            self._box(pallet, (x, 0, 0.032), (0.065, 0.33, 0.06), (0.47, 0.27, 0.13, 1))
        return pallet

    def _dock(self):
        dock = self.root.attachNewNode("delivery dock")
        self._box(dock, (0, 0, 0.008), (1.2, 1.2, 0.017), (0.10, 0.39, 0.34, 1))
        self._ring(dock, DELIVERY_RADIUS, TEAL, 3)
        for side in (-0.59, 0.59):
            self._box(dock, (side, 0, 0.028), (0.035, 1.2, 0.035), TEAL)
            self._box(dock, (0, side, 0.028), (1.2, 0.035, 0.035), TEAL)
        return dock

    def sync(self, state):
        self.forklift.setPos(*state.position, 0)
        self.forklift.setH(degrees(state.heading))
        self.worker.setPos(*state.worker, 0)
        self.worker.setH(0 if state.worker_vx > 0 else 180)
        self.dock.setPos(*state.delivery, 0)
        key = (*state.patrol, state.worker[1])
        if key != self.patrol_key:
            self.patrol.node().removeAllChildren()
            left, right, y = key
            count = max(1, round((right - left) / 0.24))
            for i in range(count):
                x = left + (i + 0.5) * (right - left) / count
                self._box(self.patrol, (x, y, 0.013), (0.13, 0.03, 0.015), (0.93, 0.48, 0.32, 1))
            self.patrol_key = key
        if state.carrying:
            self.pallet.reparentTo(self.forklift)
            self.pallet.setPos(0.46, 0, 0.105)
        else:
            self.pallet.reparentTo(self.root)
            self.pallet.setPos(*(state.delivery if state.status == "Delivered" else state.pallet), 0.02)
        self.impact.setPos(*state.position, 0)
        self.impact.show() if state.status == "Collision" else self.impact.hide()

    def update_camera(self, state, dt):
        center = Vec3(WIDTH / 2, HEIGHT / 2, 0)
        angle = radians(self.orbit)
        horizontal = Vec3(cos(angle), sin(angle), 0)
        if self.mode == "Top-down":
            target = center
            position = center + horizontal * 0.001 + Vec3(0, 0, 20 * self.zoom)
        elif self.mode == "Follow forklift":
            direction = Vec3(cos(state.heading), sin(state.heading), 0)
            target = Vec3(*state.position, 0.38) + direction * 1.55
            position = target + horizontal * (5.4 * self.zoom) + Vec3(0, 0, 4.5 * self.zoom)
        else:
            target = center
            position = target + horizontal * (14.7 * self.zoom) + Vec3(0, 0, 17.3 * self.zoom)
        weight = 1 - exp(-8 * dt)
        self.camera_target += (target - self.camera_target) * weight
        self.camera_position += (position - self.camera_position) * weight
        self.app.camera.setPos(self.camera_position)
        self.app.camera.lookAt(self.camera_target)
