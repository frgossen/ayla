"""Compare compiled launch-bound multicast schedules in whole clusters."""

from collections.abc import Callable
from dataclasses import dataclass

from .ptx_runtime import PtxLauncher


@dataclass(frozen=True)
class MulticastWaves:
    jobs: int
    capacity: int
    local_bytes_per_thread: int

    @classmethod
    def measure(cls, launcher: PtxLauncher) -> "MulticastWaves":
        resources = launcher.resources()
        return cls(resources["cluster_jobs"], resources["resident_clusters"],
                   resources["local_bytes_per_thread"])

    @property
    def waves(self) -> int | None:
        return -(-self.jobs // self.capacity) if self.capacity > 0 else None


def choose_multicast_launcher(
    wide: PtxLauncher,
    build_narrow: Callable[[], PtxLauncher],
) -> PtxLauncher:
    preferred = MulticastWaves.measure(wide)
    if preferred.waves == 1:
        return wide
    try:
        narrow = build_narrow()
        alternate = MulticastWaves.measure(narrow)
    except (RuntimeError, ValueError, NotImplementedError):
        # A transferred route may support its measured geometry only.
        return wide
    if (alternate.waves is not None and alternate.local_bytes_per_thread == 0
            and (preferred.waves is None or alternate.waves < preferred.waves)):
        return narrow
    return wide
