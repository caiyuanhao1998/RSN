"""Launch the RSN Gradio demo from the repository root."""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parent / "RTMPose-X"
    sys.path.insert(0, str(demo_dir))
    runpy.run_path(str(demo_dir / "app.py"), run_name="__main__")
