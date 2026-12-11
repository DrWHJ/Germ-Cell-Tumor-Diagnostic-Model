import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def environment(neural=False):
    paths = [str(ROOT)]
    if neural:
        paths.extend(str(ROOT / "upstream" / project) for project in ("MedNeXt", "nnUNet"))
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
