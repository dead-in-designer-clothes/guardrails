import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


class LauncherTest(unittest.TestCase):
    def test_cross_platform_launcher_calls_gui_main(self):
        launcher = Path(__file__).resolve().parent.parent / "run_guardrail.py"
        self.assertTrue(launcher.exists(), "Универсальный запускатель отсутствует")
        with patch("guardrail.gui.main") as gui_main:
            runpy.run_path(launcher, run_name="__main__")
        gui_main.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
