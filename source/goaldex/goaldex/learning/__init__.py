"""Learning modules (policies, algorithms, runners)."""

from .teacher_actor_critic import GoalDexTeacherActorCritic  # noqa: F401


def register_rsl_rl_classes():
    """Expose our classes to rsl_rl's runner, which resolves ``class_name`` with ``eval`` in its module scope."""
    import rsl_rl.runners.on_policy_runner as opr

    opr.GoalDexTeacherActorCritic = GoalDexTeacherActorCritic
