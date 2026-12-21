"""Record native argument destinations independently of compilation and launch traversal order."""

# pyright: reportPrivateImportUsage=false
# Reason: torch.zeros_like is public torch API, but pyright 1.1.409+ flags
# it as private because torch's stubs don't re-export it via __all__.
import math
import sys
import warnings
from dataclasses import dataclass
from dataclasses import field as dataclass_field

# Must import 'partial' directly instead of the entire module to avoid attribute lookup overhead.
from functools import partial
from typing import Any, Callable, DefaultDict, Mapping, Type, cast

import numpy as np

from quadrants import _tensor_wrapper
from quadrants._lib import core as _qd_core
from quadrants._lib.core.quadrants_python import KernelLaunchContext
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang import impl
from quadrants.lang._kernel_specialization_mapper_hotpath import _is_external_array
from quadrants.lang._kernel_types import KernelBatchedArgType
from quadrants.lang._ndarray import Ndarray
from quadrants.lang._runtime_typing.types import (
    DataclassMember,
    DataclassSchema,
    is_runtime_dataclass_schema,
)
from quadrants.lang.exception import QuadrantsRuntimeError, QuadrantsRuntimeTypeError
from quadrants.lang.matrix import MatrixType
from quadrants.lang.struct import StructType
from quadrants.lang.util import cook_dtype, has_pytorch
from quadrants.types import (
    ndarray_type,
    primitive_types,
    sparse_matrix_builder,
    template,
)
from quadrants.types.enums import Layout
from quadrants.types.utils import is_signed

# Default ndarray annotation used when qd.Tensor resolves to the ndarray branch at launch time. Defined at module
# scope to avoid per-call alloc.
_TENSOR_T_NDARRAY_LAUNCH_ANNOTATION = ndarray_type.NdarrayType()
MAX_ARG_NUM = 512

# Define proxies for fast lookup
_FLOAT, _INT, _UINT, _QD_ARRAY, _QD_ARRAY_WITH_GRAD = KernelBatchedArgType
_arch_cuda = _qd_core.Arch.cuda
_is_cpython = sys.implementation.name == "cpython"


@dataclass(frozen=True, slots=True)
class LeafLaunchPlan:
    """Describe one runtime value and its allocated native argument slot."""

    annotation: Any
    slot: int


@dataclass(slots=True)
class ContainerLaunchPlan:
    """Describe named child plans for one container, with no native slot of its own.

    Compilation builds this tree for one specialization. Launch reads it without changing its structure.
    """

    annotation: Any = None
    members: list[tuple[str, "ArgumentLaunchPlan"]] = dataclass_field(default_factory=list)

    def get_container_member(self, name: str) -> "ContainerLaunchPlan":
        """Get or create a child container plan during compilation."""
        for member_name, member_plan in self.members:
            if member_name == name:
                assert isinstance(member_plan, ContainerLaunchPlan)
                return member_plan

        member_plan = ContainerLaunchPlan()
        self.members.append((name, member_plan))
        return member_plan

    def remove_empty_containers(self) -> bool:
        """Remove empty container members, and return whether any members remain."""
        self.members[:] = [
            (name, member_plan)
            for name, member_plan in self.members
            if isinstance(member_plan, LeafLaunchPlan) or member_plan.remove_empty_containers()
        ]
        return bool(self.members)


ArgumentLaunchPlan = LeafLaunchPlan | ContainerLaunchPlan
KernelLaunchPlan = tuple[tuple[int, ArgumentLaunchPlan], ...]


def create_kernel_launch_plan(argument_launch_plans: list[ArgumentLaunchPlan | None]) -> KernelLaunchPlan:
    """Take the list of plans built during compilation and produce the plan used at launch.

    It:

    - Removes empty containers.
    - Skips entries with no plan.
    - Pairs each remaining plan with its original Python argument index.

    For example, if the container has retained members:

    ```python
    [LeafLaunchPlan(...), None, ContainerLaunchPlan(...)]
    ```

    becomes:

    ```python
    ((0, LeafLaunchPlan(...)), (2, ContainerLaunchPlan(...)))
    ```

    At launch, those indices select `py_args[0]` and `py_args[2]`. The slots inside each plan identify where their values
    go in the native argument buffer.
    """
    return tuple(
        (index, argument_launch_plan)
        for index, argument_launch_plan in enumerate(argument_launch_plans)
        if argument_launch_plan is not None
        and (isinstance(argument_launch_plan, LeafLaunchPlan) or argument_launch_plan.remove_empty_containers())
    )


# Frozen instances cache unwrapped member values; launch structure and native slots belong to each specialization.


def _compute_frozen_dc_unwrapped(v: Any, fields_dict: Mapping[str, DataclassMember]) -> dict[str, Any]:
    """field_name -> unwrapped value for a frozen dataclass (no caching)."""
    unwrapped: dict[str, Any] = {}
    for field in fields_dict.values():
        val = getattr(v, field.name)
        if _tensor_wrapper._any_tensor_constructed and type(val) in _TENSOR_WRAPPER_TYPES:
            val = val._unwrap()
        unwrapped[field.name] = val
    return unwrapped


def _get_frozen_dc_unwrapped(
    v: Any, struct_cls: DataclassSchema, fields_dict: Mapping[str, DataclassMember]
) -> dict[str, Any]:
    """field_name -> unwrapped value for a frozen dataclass, cached on the instance.

    Keyed by `id(struct_cls)` so a subclass instance reused under several ancestor annotations keeps a distinct entry
    per view. The stored `(struct_cls, ...)` tuple is identity-checked on read, so a recycled `id` or a metaclass
    that makes two ancestors compare/hash equal cannot serve the wrong view.

    """
    cache = getattr(v, "_qd_dc_unwrapped", None)
    if cache is not None:
        hit = cache.get(id(struct_cls))
        if hit is not None and hit[0] is struct_cls:  # identity guard against a recycled id
            return hit[1]
    unwrapped = _compute_frozen_dc_unwrapped(v, fields_dict)
    if cache is None:
        try:
            object.__setattr__(v, "_qd_dc_unwrapped", {id(struct_cls): (struct_cls, unwrapped)})
        except AttributeError:
            pass
    else:
        cache[id(struct_cls)] = (struct_cls, unwrapped)
    # Cache whether ALL unwrapped values are Fields (zero launch-context slots); this depends on the active field
    # subset, so it is keyed per annotated type like the unwrapped values above.
    all_field_cache = getattr(v, "_qd_all_field", None)
    _af_hit = None if all_field_cache is None else all_field_cache.get(id(struct_cls))
    if _af_hit is None or _af_hit[0] is not struct_cls:
        from quadrants.lang.field import Field as _Field  # pylint: disable=C0415

        _all_field = all(isinstance(fv, _Field) for fv in unwrapped.values())
        if all_field_cache is None:
            try:
                object.__setattr__(v, "_qd_all_field", {id(struct_cls): (struct_cls, _all_field)})
            except (AttributeError, TypeError):
                pass
        else:
            all_field_cache[id(struct_cls)] = (struct_cls, _all_field)
    return unwrapped


def cast_float(x: float | np.floating | np.integer | int) -> float:
    if not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"Invalid argument type '{type(x)}")
    return float(x)


def cast_int(x: int | np.integer) -> int:
    if not isinstance(x, (int, np.integer)):
        raise ValueError(f"Invalid argument type '{type(x)}")
    return int(x)


def set_args_from_launch_plan(
    argument_launch_plan: ArgumentLaunchPlan,
    launch_ctx: KernelLaunchContext,
    launch_ctx_buffer: DefaultDict[KernelBatchedArgType, list[tuple]],
    v: Any,
    callbacks: list[Callable[[], Any]],
) -> bool:
    """Supply current values to recorded native slots and return whether the launch buffer is reusable."""
    needed_arg_type = argument_launch_plan.annotation
    if isinstance(argument_launch_plan, ContainerLaunchPlan):
        cacheable = True
        if is_runtime_dataclass_schema(needed_arg_type):
            values = _get_frozen_dc_unwrapped(v, needed_arg_type, needed_arg_type.fields)
            for name, member_launch_plan in argument_launch_plan.members:
                member_cacheable = set_args_from_launch_plan(
                    member_launch_plan, launch_ctx, launch_ctx_buffer, values[name], callbacks
                )
                cacheable &= member_cacheable or id(member_launch_plan.annotation) in primitive_types.type_ids
        else:
            for name, member_launch_plan in argument_launch_plan.members:
                cacheable &= set_args_from_launch_plan(
                    member_launch_plan, launch_ctx, launch_ctx_buffer, getattr(v, name), callbacks
                )
        return cacheable

    index = argument_launch_plan.slot
    if index >= MAX_ARG_NUM:
        raise QuadrantsRuntimeError(
            f"The number of elements in kernel arguments is too big! Do not exceed {MAX_ARG_NUM} on "
            f"{_qd_core.arch_name(impl.current_cfg().arch)} backend."
        )

    # `qd.Tensor` wrappers passed as struct fields. The top-level kernel-arg unwrap hook in `Kernel.__call__`
    # strips wrappers off positional / keyword args before they reach the template-mapper or this dispatch path, but
    # it does **not** walk into struct args. When the recursion below descends into a `@qd.data_oriented` (or
    # plain dataclass) struct field whose value is a wrapper, we land here with `needed_arg_type` set to whatever
    # annotation the struct declared on the field (e.g. `NdarrayType`) and `v` set to a `Tensor` instance.
    # Unwrap defensively so the rest of the function sees the bare impl, matching what callers expect.
    # Idempotent for top-level args (already unwrapped).
    #
    # PERF-CRITICAL: The _any_tensor_constructed guard makes this check zero-cost when no qd.Tensor has been
    # created. `type(v) in _TENSOR_WRAPPER_TYPES` is used instead of `isinstance` because it is a pointer
    # comparison (~10 ns) vs an MRO walk (~100-200 ns). Do not replace with isinstance or remove the guard.
    if (
        _tensor_wrapper._any_tensor_constructed and type(v) in _TENSOR_WRAPPER_TYPES
    ):  # pyright: ignore[reportOptionalMemberAccess]
        v = v._unwrap()

    needed_arg_type_id = id(needed_arg_type)
    needed_arg_basetype = type(needed_arg_type)
    # qd.Tensor value-dispatch at launch time. Re-target the annotation to the concrete branch resolved from the
    # runtime value, then fall through to the existing dispatch logic. Wrapper instances are unwrapped earlier (in
    # `Kernel.__call__`, plus the defensive in-struct unwrap immediately above); by the time we get here `v`
    # is always the bare impl.
    if needed_arg_type is _TensorClass:
        if type(v) in _TENSOR_WRAPPER_TYPES:
            v = v._unwrap()
        if isinstance(v, Ndarray) or _is_external_array(v):
            needed_arg_type = cast(Type, _TENSOR_T_NDARRAY_LAUNCH_ANNOTATION)
            needed_arg_type_id = id(needed_arg_type)
            needed_arg_basetype = type(needed_arg_type)
            # Re-widen v to avoid pyright narrowing it to Ndarray for the remainder of the function (the dispatch
            # logic below treats v as Any and inspects attributes that don't exist on Ndarray).
            v = cast(Any, v)
        else:
            # Field/SNode/scalar template: launch path is a no-op (templates don't set kernel args).
            return True

    # Note: do not use sth like "needed == f32". That would be slow.
    if needed_arg_type_id in primitive_types.real_type_ids:
        if not isinstance(v, (float, int, np.floating, np.integer)):
            raise QuadrantsRuntimeTypeError.get((index,), needed_arg_type.to_string(), type(v))
        launch_ctx_buffer[_FLOAT].append((index, float(v)))
        return False
    if needed_arg_type_id in primitive_types.integer_type_ids:
        if not isinstance(v, (int, np.integer, np.bool_)):
            raise QuadrantsRuntimeTypeError.get((index,), needed_arg_type.to_string(), type(v))
        v = int(v)
        if is_signed(cook_dtype(needed_arg_type)):
            launch_ctx_buffer[_INT].append((index, v))
        else:
            launch_ctx_buffer[_UINT].append((index, v))
        # See for reference: https://docs.python.org/3/c-api/long.html#c.PyLong_FromLong
        return _is_cpython and -5 <= v <= 256
    if needed_arg_basetype is ndarray_type.NdarrayType and isinstance(v, Ndarray):
        v_primal = v.arr
        v_grad = v.grad.arr if v.grad else None
        if v_grad is None:
            launch_ctx_buffer[_QD_ARRAY].append((index, v_primal))
        else:
            launch_ctx_buffer[_QD_ARRAY_WITH_GRAD].append((index, v_primal, v_grad))
        return True
    if needed_arg_basetype is ndarray_type.NdarrayType:
        # v is things like torch Tensor and numpy array
        # Not adding type for this, since adds additional dependencies
        #
        # Element shapes are already specialized in Quadrants codegen. The shape information for element dims are no
        # longer needed. Therefore we strip the element shapes from the shape vector, so that it only holds "real"
        # array shapes.
        is_soa = needed_arg_type.layout == Layout.SOA
        array_shape = v.shape
        if math.prod(array_shape) > np.iinfo(np.int32).max:
            warnings.warn("Ndarray index might be out of int32 boundary but int64 indexing is not supported yet.")
        needed_arg_dtype = needed_arg_type.dtype
        if needed_arg_dtype is None or id(needed_arg_dtype) in primitive_types.type_ids:
            element_dim = 0
        else:
            element_dim = needed_arg_dtype.ndim
            array_shape = v.shape[element_dim:] if is_soa else v.shape[:-element_dim]
        if isinstance(v, np.ndarray):
            # Check ndarray flags is expensive (~250ns), so it is important to order branches according to hit stats
            if v.flags.c_contiguous:
                pass
            elif v.flags.f_contiguous:
                # TODO: A better way that avoids copying is saving strides info.
                v_contiguous = np.ascontiguousarray(v)
                v, v_orig_np = v_contiguous, v
                callbacks.append(partial(np.copyto, v_orig_np, v))
            else:
                raise ValueError(
                    "Non contiguous numpy arrays are not supported, please call np.ascontiguousarray(arr) "
                    "before passing it into quadrants kernel."
                )
            launch_ctx.set_arg_external_array_with_shape(index, int(v.ctypes.data), v.nbytes, array_shape, 0)
        elif has_pytorch():
            import torch  # pylint: disable=C0415

            if isinstance(v, torch.Tensor):
                if not v.is_contiguous():
                    raise ValueError(
                        "Non contiguous tensors are not supported, please call tensor.contiguous() before "
                        "passing it into quadrants kernel."
                    )
                quadrants_arch = impl.current_cfg().arch
                # PyTorch uses the "cuda" device spelling for both CUDA and HIP tensors. Both GPU contexts use
                # device 0; tensors from other GPU devices must retain the CPU staging/copy-back path.
                torch_gpu_arch = _qd_core.Arch.amdgpu if torch.version.hip else _arch_cuda
                direct_gpu = v.device.type == "cuda" and quadrants_arch == torch_gpu_arch and v.device.index == 0

                # FIXME: only allocate when launching grad kernel
                if v.requires_grad and v.grad is None:
                    v.grad = torch.zeros_like(v)
                    if direct_gpu and quadrants_arch == _qd_core.Arch.amdgpu:
                        # This producer is internal: callers cannot synchronize it before launching on a custom
                        # Quadrants stream. Complete the first-time initialization before handing off.
                        torch.cuda.current_stream(v.device).synchronize()

                if v.requires_grad:
                    if not isinstance(v.grad, torch.Tensor):
                        raise ValueError(
                            f"Expecting torch.Tensor for gradient tensor, but getting {v.grad.__class__.__name__} instead"
                        )
                    if not v.grad.is_contiguous():
                        raise ValueError(
                            "Non contiguous gradient tensors are not supported, please call tensor.grad.contiguous() "
                            "before passing it into quadrants kernel."
                        )

                grad = v.grad
                if grad is not None and grad.device != v.device:
                    raise ValueError("The gradient tensor must be on the same device as its tensor.")
                if v.device.type != "cpu" and not direct_gpu:
                    # For a torch tensor to be passed as as input argument (in and/or out) of a quadrants kernel, its
                    # memory must be hosted either on CPU, or on a GPU with a matching runtime and backend.
                    # We just replace it with a CPU tensor and by the end of kernel execution we'll use the callback
                    # to copy the values back to the original tensor.
                    v_cpu = v.to(device="cpu")
                    v, v_orig_tc = v_cpu, v
                    callbacks.append(partial(v_orig_tc.data.copy_, v))
                    if grad is not None:
                        grad_cpu = grad.to(device="cpu")
                        grad, grad_orig = grad_cpu, grad
                        callbacks.append(partial(grad_orig.data.copy_, grad))

                launch_ctx.set_arg_external_array_with_shape(
                    index,
                    int(v.data_ptr()),
                    v.element_size() * v.nelement(),
                    array_shape,
                    int(grad.data_ptr()) if grad is not None else 0,
                )
            else:
                raise QuadrantsRuntimeTypeError(
                    f"Argument of type {type(v)} cannot be converted into required type {needed_arg_type}"
                )
        else:
            raise QuadrantsRuntimeTypeError(f"Argument {needed_arg_type} cannot be converted into required type {v}")
        return False
    if issubclass(needed_arg_basetype, MatrixType):
        cast_func: Callable[[Any], int | float] | None = None
        if needed_arg_type.dtype in primitive_types.real_types:
            cast_func = cast_float
        elif needed_arg_type.dtype in primitive_types.integer_types:
            cast_func = cast_int
        else:
            raise ValueError(f"Matrix dtype {needed_arg_type.dtype} is not integer type or real type.")

        try:
            if needed_arg_type.ndim == 2:
                v = [cast_func(v[i, j]) for i in range(needed_arg_type.n) for j in range(needed_arg_type.m)]
            else:
                v = [cast_func(v[i]) for i in range(needed_arg_type.n)]
        except ValueError as e:
            raise QuadrantsRuntimeTypeError(
                f"Argument cannot be converted into required type {needed_arg_type.dtype}"
            ) from e

        v = needed_arg_type(*v)
        needed_arg_type.set_kernel_struct_args(v, launch_ctx, (index,))
        return False
    if needed_arg_basetype is StructType:
        # Unclear how to make the following pass typing checks StructType implements __instancecheck__,
        # which should be a classmethod, but is currently an instance method.
        # TODO: look into this more deeply at some point
        if not isinstance(v, needed_arg_type):  # type: ignore
            raise QuadrantsRuntimeTypeError(
                f"Argument {type(v)} cannot be converted into required type {needed_arg_type}"
            )
        needed_arg_type.set_kernel_struct_args(v, launch_ctx, (index,))
        return False
    if needed_arg_type is template or needed_arg_basetype is template:
        return True
    if needed_arg_basetype is sparse_matrix_builder:
        # Pass only the base pointer of the qd.types.sparse_matrix_builder() argument
        launch_ctx_buffer[_UINT].append((index, v._get_ndarray_addr()))
        return True
    raise ValueError(f"Argument type mismatch. Expecting {needed_arg_type}, got {type(v)}.")
