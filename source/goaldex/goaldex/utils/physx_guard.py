"""Abort on PhysX errors instead of silently training on a frozen simulation.

When the PhysX GPU pipeline fails (e.g. ``PxgCudaDeviceMemoryAllocator failed to allocate memory``)
it only logs an error; Isaac Lab keeps stepping and returns stale state buffers forever. On an 8 GB GPU
this happened ~19 min into a 4096-env teacher run and corrupted every later iteration. This guard
subscribes to Kit's log stream and raises at the next ``check()`` once any PhysX error was logged.
"""

from __future__ import annotations


class PhysXError(RuntimeError):
    pass


class PhysXErrorGuard:
    """Usage (after the AppLauncher has started)::

    guard = PhysXErrorGuard().install()
    ...
    guard.check()  # raises PhysXError if PhysX logged an error since install()
    """

    def __init__(self, channel_prefix: str = "omni.physx"):
        self.channel_prefix = channel_prefix
        self.first_message: str | None = None
        self.count = 0
        self._handle = None

    def _consume(self, channel, level, module, filename, func, line, msg, *_):
        # Called from arbitrary threads: only record, never raise here.
        import omni.log

        if level in (omni.log.Level.ERROR, omni.log.Level.FATAL) and str(channel).startswith(self.channel_prefix):
            self.count += 1
            if self.first_message is None:
                self.first_message = f"[{channel}] {msg}"

    def install(self) -> PhysXErrorGuard:
        import omni.log

        self._handle = omni.log.get_log().add_message_consumer(self._consume)
        return self

    def uninstall(self):
        if self._handle is not None:
            import omni.log

            omni.log.get_log().remove_message_consumer(self._handle)
            self._handle = None

    @property
    def tripped(self) -> bool:
        return self.first_message is not None

    def check(self):
        if self.tripped:
            raise PhysXError(f"PhysX logged {self.count} error(s); first: {self.first_message}")

    def wrap_step(self, env):
        """Monkey-patch ``env.step`` so every step is followed by ``check()``."""
        step = env.step

        def guarded_step(*args, **kwargs):
            out = step(*args, **kwargs)
            self.check()
            return out

        env.step = guarded_step
        return env
