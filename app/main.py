from __future__ import annotations

import sys
from pathlib import Path

import yaml
from PyQt5.QtWidgets import QApplication

from app.ui.main_window import MainWindow


def load_config() -> dict:
    config_path = Path(__file__).resolve().parent / "config" / "default.yaml"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow(config=load_config())
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
