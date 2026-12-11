import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    def install(*items):
        subprocess.run([sys.executable, "-m", "pip", "install", *items], cwd=folder, check=True)
    if not all((folder / p).is_file() for p in ("upstream/nnUNet/pyproject.toml", "upstream/MedNeXt/setup.py")):
        subprocess.run(["git", "submodule", "update", "--init", "--recursive"], cwd=folder, check=True)
    install("setuptools==72.1.0", "wheel==0.44.0", "numpy==1.26.4", "packaging")
    install("--no-build-isolation", "-r", "environment/requirements.txt")
    install("-r", "environment/requirements-net.txt")
    install("--no-deps", "./upstream/MedNeXt")
