"""Launch the PyQt6 grasp-planner application."""

import sys

from PyQt6.QtWidgets import QApplication

from controller.app_controller import AppController
from view.app import GraspPlannerWindow


def main():
    app = QApplication(sys.argv)
    controller = AppController()
    window = GraspPlannerWindow(controller)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
