from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Callable, TypeAlias

from quadrants.types.enums import AutodiffMode

if TYPE_CHECKING:
    from quadrants._lib.core.quadrants_python import CompiledKernelData


class KernelBatchedArgType(IntEnum):
    FLOAT = 0
    INT = 1
    UINT = 2
    QD_ARRAY = 3
    QD_ARRAY_WITH_GRAD = 4


@dataclass
class SrcKeyedCacheObservations:
    cache_key_generated: bool = False
    cache_validated: bool = False
    cache_loaded: bool = False
    cache_stored: bool = False


@dataclass
class FeLlCacheObservations:
    cache_hit: bool = False


@dataclass
class LaunchObservations:
    found_kernel_in_materialize_cache: bool = False


@dataclass
class LaunchStats:
    kernel_args_count_by_type: dict[KernelBatchedArgType, int]


CompiledKernelKeyType = tuple[Callable, int, AutodiffMode]
ArgsHash: TypeAlias = tuple[int, ...]


@dataclass(slots=True)
class KernelLaunchContext:
    """Hold one call's state through specialization selection, compilation, and launch.

    Kernel._current_launch retains this object for inspection until the next call or runtime reset.
    """

    raise_on_templated_floats: bool = False
    l1_key: str | None = None
    pruning_paths_from_l1: set[str] | None = None
    fast_checksum: str | None = None
    compiled_kernel_key: CompiledKernelKeyType | None = None
    compiled_kernel_data: "CompiledKernelData | None" = None
    launch_observations: LaunchObservations = field(default_factory=LaunchObservations)
