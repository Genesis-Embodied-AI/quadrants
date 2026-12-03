"""Preserve the deprecated TemplateMapper import for existing callers."""

import warnings

from quadrants.lang._kernel_specialization_mapper import KernelSpecializationMapper
from quadrants.lang.kernel_arguments import ArgMetadata

warnings.warn(
    "quadrants.lang._template_mapper.TemplateMapper is deprecated. "
    "Use quadrants.lang._kernel_specialization_mapper.KernelSpecializationMapper instead.",
    DeprecationWarning,
    stacklevel=2,
)


# FIXME: Remove this compatibility shim once Genesis has been updated to stop monkey patching TemplateMapper.
class TemplateMapper(KernelSpecializationMapper):
    """Create a kernel mapper for Genesis's legacy reset hook."""

    def __init__(self, arguments: list[ArgMetadata], template_slot_locations: list[int]) -> None:
        super().__init__(arguments, template_slot_locations, is_kernel=True)


__all__ = ["TemplateMapper"]
