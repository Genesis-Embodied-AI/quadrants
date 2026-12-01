from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Callable, TypeAlias

from quadrants.types.enums import AutodiffMode

if TYPE_CHECKING:
    from quadrants._lib.core.quadrants_python import CompiledKernelData
    from quadrants.lang._fast_caching.args_hasher import LaunchArgSchemas
    from quadrants.lang.kernel_arguments import ArgMetadata


class KernelBatchedArgType(IntEnum):
    FLOAT = 0
    INT = 1
    UINT = 2
    QD_ARRAY = 3
    QD_ARRAY_WITH_GRAD = 4


@dataclass
class SrcLlCacheObservations:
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
class KernelSpecializationLaunchContext:
    """Supply the argument metadata and cache policy for one launch."""

    arg_metas: list["ArgMetadata"]
    runtime_template_slot_locations: list[int]
    mapping_cache_disabled: bool | None = None


@dataclass(slots=True)
class KernelLaunchContext:
    """Hold one launch's state through specialization selection, compilation, and launch.

    Kernel.current_launch retains this object for inspection until the next launch or runtime reset.
    """

    arg_metas: list["ArgMetadata"] = field(default_factory=list)
    runtime_template_slot_locations: list[int] = field(default_factory=list)
    raise_on_templated_floats: bool = False
    launch_arg_schemas: "LaunchArgSchemas" = ()
    has_deferred_errors: bool = False
    l1_key: str | None = None
    pruning_paths_from_l1: set[str] | None = None
    fast_checksum: str | None = None
    compiled_kernel_key: CompiledKernelKeyType | None = None
    compiled_kernel_data: "CompiledKernelData | None" = None
    launch_observations: LaunchObservations = field(default_factory=LaunchObservations)
