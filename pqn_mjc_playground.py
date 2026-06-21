"""Compatibility entrypoint for the integrated MuJoCo Playground PQN script."""

from pathlib import Path
import runpy

PROJECT_ROOT = Path(__file__).resolve().parent
ENTRYPOINT = (
    PROJECT_ROOT
    / "rl_starters"
    / "algorithms"
    / "mujoco_playground"
    / "pqn_mujoco_playground.py"
)


if __name__ == "__main__":
    runpy.run_path(str(ENTRYPOINT), run_name="__main__")
