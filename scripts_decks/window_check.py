"""Open the viewer of pycanha in a real window for some seconds, use the heat flows and leave pictures of it."""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import pycanha as pc
import pycanha.tmm as pm
from pycanha import gmm
from pycanha.plot import window as w
from pycanha.plot.results import RESULT_KEY

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def plate(name, corners, node, cells=(4, 4), side2=0):
    mesh = gmm.ThermalMesh(list(np.linspace(0, 1, cells[0] + 1)), list(np.linspace(0, 1, cells[1] + 1)))
    mesh.node1_start = node
    mesh.node1_step = 1
    mesh.node2_start = side2 or node
    mesh.node2_step = 1
    return gmm.GeometryItem(name, gmm.Rectangle(*corners), mesh)


def model():
    tm = pc.ThermalModel("box")
    tm.gmm.add(plate("Panel", ((0, 0, 0), (2, 0, 0), (0, 2, 0)), 100))
    tm.gmm.add(plate("Radiator", ((0, 0, 1.5), (2, 0, 1.5), (0, 2, 1.5)), 200))
    tm.gmm.add(plate("Side", ((0, 0, 0), (0, 2, 0), (0, 0, 1.5)), 300))
    tmm = tm.tmm
    numbers = [*range(100, 116), *range(200, 216), *range(300, 316)]
    tmm.nodes.add_nodes(np.array(numbers), T=np.full(48, 290.0), C=np.full(48, 400.0))
    tmm.nodes.add_nodes(np.array([999]), pm.NodeType.BOUNDARY, T=np.array([3.0]))
    for i in range(16):
        tmm.nodes.set_qi(100 + i, 6.0)
        tmm.add_conductive_coupling(100 + i, 300 + i, 0.15)
        tmm.add_conductive_coupling(200 + i, 300 + i, 0.25)
        tmm.add_radiative_coupling(100 + i, 200 + i, 0.05)
        tmm.add_radiative_coupling(200 + i, 999, 0.09)
        tmm.add_radiative_coupling(300 + i, 999, 0.02)
    solver = tm.solvers.transient.crank_nicolson
    solver.output_name = "run"
    solver.set_simulation_time(0.0, 6000.0, 20.0, 300.0)
    solver.initialize()
    solver.solve()
    return tm


app = QApplication([])
print("platform", app.platformName())
tm = model()
shown = []


def pictures(window, name):
    QTest.qWait(400)
    app.primaryScreen().grabWindow(0).save(str(OUT / f"{name}_screen.png"))
    window.plotter.screenshot(str(OUT / f"{name}_view.png"))
    drawn = [(a.first, a.second, round(a.watts, 2)) for a in window.flow_arrows()]
    actors = [n for n in (w.FLOW_ARROWS, f"{w.FLOW_LABELS}-labels", f"{w.FLOW_GROUPS}-labels")
              if n in window.plotter.renderer.actors]
    print(name, "| arrows", drawn, "| actors", actors, "| table", window.flow_dock.isVisible())


def use():
    window = next(one for one in app.topLevelWidgets() if isinstance(one, w.ViewerWindow))
    try:
        pictures(window, "1_open")
        action = window.toolbar.flows_action
        print("Heat flows enabled", action.isEnabled(), "| groups", window.network.names)
        start = time.perf_counter()
        action.trigger()
        app.processEvents()
        print("time to draw the flows", round(time.perf_counter() - start, 3), "s")
        pictures(window, "2_flows")
        window.state.color_by = RESULT_KEY
        pictures(window, "3_result")
        for index in (0, 10, 20):
            window.state.result = replace(window.state.result, case="run", time_index=index)
            app.processEvents()
        pictures(window, "4_last_instant")
        table = window.flow_panel.findChildren(w.QTableWidget)[0] if hasattr(w, "QTableWidget") else None
        if table is None:
            from PySide6.QtWidgets import QTableWidget
            table = window.flow_panel.findChildren(QTableWidget)[0]
        rect = table.visualItemRect(table.item(0, 0))
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        pictures(window, "5_one_row")
        window.resize(900, 700)
        window.plotter.view_xz()
        pictures(window, "6_resized")
        action.trigger()
        pictures(window, "7_off")
    finally:
        window.close()
        QTimer.singleShot(500, app.quit)


QTimer.singleShot(2500, use)
QTimer.singleShot(60000, app.quit)
tm.explore()
print("closed")
