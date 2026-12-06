"""The 5-object set of ViserDex [2], which GoalDex trains a single policy on ([G] Sec. 3.4).

Assets come from the HuggingFace dataset ``leggedrobotics/ViserDexSplats`` (CC BY-NC 4.0).
Set ``GOALDEX_DATA_DIR`` to override the location of the ``assets_data`` folder.
"""

import os

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
GOALDEX_DATA_DIR = os.environ.get(
    "GOALDEX_DATA_DIR", os.path.join(_REPO_ROOT, "data", "ViserDexSplats", "assets_data")
)

# Order defines the object class id (one-hot index O_class). Names follow the paper.
# USD choice per object follows ViserDex repo `assets/objects.py` ([R]).
_OBJECTS = {
    "Cube": "usd/RSLCube/RSLCube_0p9.usd",
    "Globe": "usd/Globe/Globe.usd",
    "TabletBottle": "usd/TabletBottle/TabletBottle.usd",
    "3DPrintedToy": "usd/3DPrintedToy/3DPrintedToy.usd",
    "RubberDuck": "usd/Duck/Duck.usd",
}

OBJECT_NAMES: list[str] = list(_OBJECTS.keys())
OBJECT_USD_PATHS: list[str] = [os.path.join(GOALDEX_DATA_DIR, p) for p in _OBJECTS.values()]

# 3DGS assets (student stage), in class order. Each dir holds exports/splat.ply and exports/clusters/indices/*.pt.
_SPLAT_DIRS = {
    "Cube": "splats/RSLCube/icosphere",
    "Globe": "splats/Globe/icosphere",
    "TabletBottle": "splats/TabletBottle/icosphere",
    "3DPrintedToy": "splats/3DPrintedToy/icosphere",
    "RubberDuck": "splats/Duck/icosphere",
}
OBJECT_SPLAT_DIRS: list[str] = [os.path.join(GOALDEX_DATA_DIR, _SPLAT_DIRS[n]) for n in OBJECT_NAMES]

# Pre-computed hand-occlusion table of [R] (calibrated camera, Allegro-Biotac hand).
HAND_MASKING_DATA_PATH = os.path.join(GOALDEX_DATA_DIR, "masking_data", "masking_data.pt")
