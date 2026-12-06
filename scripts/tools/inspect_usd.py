"""Print the prim tree (with rigid-body / collision / mass API markers) of USD files.

    python scripts/tools/inspect_usd.py --headless <file.usd> [<file.usd> ...]
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("--depth", type=int, default=6)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

for f in args.files:
    stage = Usd.Stage.Open(f)
    print(f"\n===== {f}\n default prim: {stage.GetDefaultPrim().GetPath()}  metersPerUnit={UsdGeom.GetStageMetersPerUnit(stage)}")
    for prim in stage.Traverse():
        depth = str(prim.GetPath()).count("/")
        if depth > args.depth:
            continue
        tags = []
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            tags.append("RIGID")
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            tags.append("COLL")
        if prim.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(prim)
            tags.append(f"MASS(m={m.GetMassAttr().Get()}, rho={m.GetDensityAttr().Get()})")
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            tags.append("ART_ROOT")
        if prim.IsA(UsdPhysics.Joint):
            tags.append("JOINT")
        if UsdGeom.Xformable(prim):
            s = prim.GetAttribute("xformOp:scale").Get()
            if s is not None and tuple(s) != (1, 1, 1):
                tags.append(f"scale={tuple(s)}")
        print("  " * depth + f"{prim.GetName()} <{prim.GetTypeName()}> {' '.join(tags)}")

import sys  # noqa: E402

sys.stdout.flush()
app.close()
