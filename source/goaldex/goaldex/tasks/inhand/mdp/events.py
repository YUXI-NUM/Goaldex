"""Domain-randomization events that also *record* the sampled values, because GoalDex exposes them as privileged
observations ([G] Table 8) and as reconstruction targets for the student ([G] Sec. 3.3)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

import carb
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
try:  # Isaac Lab >= 2.3.1
    from isaaclab.sim.utils.stage import get_current_stage
except ImportError:  # Isaac Lab 2.3.0 (isaaclab ext 0.47.x, the server's regrind env)
    from isaacsim.core.utils.stage import get_current_stage
from pxr import Gf, Sdf, UsdGeom, Vt

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

OBJECT_CLASS_ATTR = "goaldex:object_class"


def _env_index(prim_path: str) -> int:
    return int(re.search(r"env_(\d+)", prim_path).group(1))


class randomize_object_scale(ManagerTermBase):
    """Per-axis independent object scale, applied on the USD before the simulation starts (mode "prestartup").

    [G] Sec. 3.4: "We sample the object scale factor from U(0.5, 1.5) independently for each axis."
    Same USD mechanics as :func:`isaaclab.envs.mdp.randomize_rigid_body_scale`, but the samples are stored in
    ``self.scales`` (num_envs, 3) so they can be observed. Requires ``replicate_physics=False``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.scales = torch.ones(env.num_envs, 3, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        scale_range: tuple[float, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ):
        if env.sim.is_playing():
            raise RuntimeError("Object scale must be randomized before the simulation starts (mode 'prestartup').")
        asset = env.scene[asset_cfg.name]
        stage = get_current_stage()
        prim_paths = sim_utils.find_matching_prim_paths(asset.cfg.prim_path)
        samples = torch.empty(len(prim_paths), 3).uniform_(*scale_range)
        # some asset USDs carry their own root scale (e.g. RSLCube_0p9.usd: 0.9) -> multiply, don't overwrite.
        # `self.scales` stores the randomization *factor* (relative to the nominal asset).
        composed = [_composed_scale_info(stage, prim_path) for prim_path in prim_paths]  # read before any Sdf edit
        with Sdf.ChangeBlock():
            for i, prim_path in enumerate(prim_paths):
                base, type_name, op_order = composed[i]
                _author_scale(stage, prim_path, [b * f for b, f in zip(base, samples[i].tolist())], type_name, op_order)
                self.scales[_env_index(prim_path)] = samples[i].to(self.scales.device)


def _composed_scale_info(stage, prim_path: str):
    """(base scale, value type, xformOpOrder) of a prim as composed from all layers."""
    prim = stage.GetPrimAtPath(prim_path)
    attr = prim.GetAttribute("xformOp:scale")
    value = attr.Get() if attr and attr.IsValid() else None
    base = tuple(value) if value is not None else (1.0, 1.0, 1.0)
    type_name = attr.GetTypeName() if value is not None else Sdf.ValueTypeNames.Double3
    op_order = list(UsdGeom.Xformable(prim).GetXformOpOrderAttr().Get() or [])
    return base, type_name, op_order


def _author_scale(stage, prim_path: str, scale, type_name, op_order) -> None:
    """Write ``xformOp:scale`` on the root layer, like :func:`isaaclab.envs.mdp.randomize_rigid_body_scale`, except:

    * a new attribute spec gets the attribute NAME ``xformOp:scale`` (Isaac Lab passes the full property path, which
      USD rejects; that branch only runs when the root layer has no scale spec yet, i.e. objects spawned by Isaac Lab
      2.3.0, whereas 2.3.2 authors the spec at spawn time),
    * the value type follows the composed attribute (float3 vs double3), and
    * ``xformOp:scale`` is appended to the prim's composed op order instead of overwriting it (RSLCube_0p9.usd uses
      ``rotateZYX``, not ``orient``).
    """
    prim_spec = Sdf.CreatePrimInLayer(stage.GetRootLayer(), prim_path)
    scale_spec = prim_spec.GetAttributeAtPath(prim_path + ".xformOp:scale")
    if scale_spec is None:
        scale_spec = Sdf.AttributeSpec(prim_spec, "xformOp:scale", type_name)
    vec = Gf.Vec3f if scale_spec.typeName == Sdf.ValueTypeNames.Float3 else Gf.Vec3d
    scale_spec.default = vec(*[float(v) for v in scale])
    if "xformOp:scale" not in op_order:
        op_order_spec = prim_spec.GetAttributeAtPath(prim_path + ".xformOpOrder")
        if op_order_spec is None:
            op_order_spec = Sdf.AttributeSpec(prim_spec, UsdGeom.Tokens.xformOpOrder, Sdf.ValueTypeNames.TokenArray)
        op_order_spec.default = Vt.TokenArray(op_order + ["xformOp:scale"])


def get_object_class_ids(env: ManagerBasedEnv, asset_name: str = "object") -> torch.Tensor:
    """Object class id per env, read once from the tag written by :func:`spawners.spawn_tagged_multi_asset`."""
    cache_name = f"_goaldex_class_ids_{asset_name}"
    if not hasattr(env, cache_name):
        stage = get_current_stage()
        prim_paths = sim_utils.find_matching_prim_paths(env.scene[asset_name].cfg.prim_path)
        ids = torch.full((env.num_envs,), -1, dtype=torch.long)
        for p in prim_paths:
            attr = stage.GetPrimAtPath(p).GetAttribute(OBJECT_CLASS_ATTR)
            ids[_env_index(p)] = int(attr.Get())
        if (ids < 0).any():
            raise RuntimeError("Some envs have no object class tag.")
        setattr(env, cache_name, ids.to(env.device))
    return getattr(env, cache_name)


class random_object_impulses(ManagerTermBase):
    """Random external forces on the object ([V] Table XI: "External Forces, Additive, Impulse,
    Magnitude 2.0x, Prob. 0.1").

    ASSUMPTION (parameterization not given in [V]; follows DeXtreme/IsaacGymEnvs `forceScale`/`forceProb`
    without the extra `g = 9.81` factor that previously produced ~3.2G sustained forces):
      * called every policy step (mode "interval" with interval = step_dt),
      * existing wrench decays quickly (``decay=0.5`` per ``decay_interval_s=1/30 s``, half-life 1 step) so
        perturbations act as short impulses rather than multi-second constant forces,
      * with probability ``prob`` per step a new force ~ N(0, 1)^3 * mass * ``force_scale`` is applied
        (std = 2.0 m/s^2 ~= 0.2G per axis at ``force_scale=2.0``),
      * torques analogously with ``torque_scale`` (default 0 -> torque dims of the observation stay zero).
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset: RigidObject = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("object")).name]
        self.forces = torch.zeros(env.num_envs, 3, device=env.device)
        self.torques = torch.zeros(env.num_envs, 3, device=env.device)
        self._masses = None

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.forces[env_ids] = 0.0
        self.torques[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        force_scale: float = 2.0,
        torque_scale: float = 0.0,
        prob: float = 0.1,
        decay: float = 0.5,
        decay_interval_s: float = 1.0 / 30.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ):
        if self._masses is None:
            self._masses = self.asset.root_physx_view.get_masses().to(env.device).view(env.num_envs, -1)[:, :1]
        factor = decay ** (env.step_dt / decay_interval_s)
        self.forces *= factor
        self.torques *= factor
        new = torch.rand(env.num_envs, device=env.device) < prob
        if new.any():
            n = int(new.sum())
            # ASSUMPTION: "2.0x" interpreted as DeXtreme-style `mass * force_scale` (std 2.0 m/s^2 ~= 0.2G)
            self.forces[new] = torch.randn(n, 3, device=env.device) * self._masses[new] * force_scale
            self.torques[new] = torch.randn(n, 3, device=env.device) * self._masses[new] * torque_scale
        # world-frame random pushes (DeXtreme convention); the buffers are applied at every physics step until changed
        wrench = dict(
            forces=self.forces.unsqueeze(1).contiguous(),
            torques=self.torques.unsqueeze(1).contiguous(),
            body_ids=None,
            env_ids=None,
            is_global=True,
        )
        composer = getattr(self.asset, "permanent_wrench_composer", None)
        if composer is not None:  # Isaac Lab >= 2.3.1
            composer.set_forces_and_torques(**wrench)
        else:  # Isaac Lab 2.3.0: same persistent world-frame buffers through the older setter
            self.asset.set_external_force_and_torque(**wrench)


class randomize_gravity_tracked(ManagerTermBase):
    """Additive gravity perturbation ([V] Table XI: "Gravity Vector, Additive, Uniform, ±0.5 m/s² every 0–15 s").

    NOTE: PhysX gravity is a scene-wide setting, so all envs share the same perturbation (same as
    :func:`isaaclab.envs.mdp.randomize_physics_scene_gravity`). The current value is stored for observation.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.nominal = torch.tensor(env.sim.cfg.gravity, device=env.device, dtype=torch.float)
        self.gravity = self.nominal.clone()

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, delta: float = 0.5):
        self.gravity = self.nominal + (torch.rand(3, device=env.device) * 2.0 - 1.0) * delta
        physics_sim_view = sim_utils.SimulationContext.instance().physics_sim_view
        physics_sim_view.set_gravity(carb.Float3(*self.gravity.tolist()))
