import functools
import os
import traceback
import types
import warnings
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeGuard

import numpy as np
from colorama import Fore, Style

from quadrants._lib import core as _qd_core
from quadrants._logging import is_logging_effective
from quadrants.lang import impl
from quadrants.lang._qd_tuple import QdTuple
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.types import Template
from quadrants.types.primitive_types import (
    all_types,
    f16,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    u1,
    u8,
    u16,
    u32,
    u64,
)

if TYPE_CHECKING:
    from quadrants.lang._runtime_typing.types import DataclassInstance

MAP_TYPE_IDS = {id(dtype): dtype for dtype in all_types}


def cast_float(x: float | np.floating | np.integer | int) -> float:
    if not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"Invalid argument type '{type(x)}")
    return float(x)


def cast_int(x: int | np.integer) -> int:
    if not isinstance(x, (int, np.integer)):
        raise ValueError(f"Invalid argument type '{type(x)}")
    return int(x)


def get_member_at_path(py_obj: Any, path: tuple[str | int, ...]) -> Any:
    """Follow attribute names and tuple indices in path and return the resulting object."""
    for path_component in path:
        py_obj = py_obj[path_component] if isinstance(path_component, int) else getattr(py_obj, path_component)
    return py_obj


def has_pytorch():
    """Whether has pytorch in the current Python environment.

    Returns:
        bool: True if has pytorch else False.

    """
    _has_pytorch = False
    _env_torch = os.environ.get("QD_ENABLE_TORCH", "1")
    if not _env_torch or int(_env_torch):
        try:
            import torch  # noqa: F401 pylint: disable=C0415

            _has_pytorch = True
        except ImportError:
            pass
    return _has_pytorch


def is_matrix_class(rhs):
    matrix_class = False
    try:
        if rhs._is_matrix_class:
            matrix_class = True
    except:
        pass
    return matrix_class


def is_quadrants_class(rhs):
    quadrants_class = False
    try:
        if rhs._is_quadrants_class:
            quadrants_class = True
    except:
        pass
    return quadrants_class


def to_numpy_type(dt):
    """Convert quadrants data type to its counterpart in numpy.

    Args:
        dt (DataType): The desired data type to convert.

    Returns:
        DataType: The counterpart data type in numpy.

    """
    if dt == f32:
        return np.float32
    if dt == f64:
        return np.float64
    if dt == i32:
        return np.int32
    if dt == i64:
        return np.int64
    if dt == i8:
        return np.int8
    if dt == i16:
        return np.int16
    if dt == u1:
        return np.bool_
    if dt == u8:
        return np.uint8
    if dt == u16:
        return np.uint16
    if dt == u32:
        return np.uint32
    if dt == u64:
        return np.uint64
    if dt == f16:
        return np.half
    assert False


def to_pytorch_type(dt):
    """Convert quadrants data type to its counterpart in torch.

    Args:
        dt (DataType): The desired data type to convert.

    Returns:
        DataType: The counterpart data type in torch.

    """
    import torch  # pylint: disable=C0415

    # pylint: disable=E1101
    if dt == f32:
        return torch.float32
    if dt == f64:
        return torch.float64
    if dt == i32:
        return torch.int32
    if dt == i64:
        return torch.int64
    if dt == i8:
        return torch.int8
    if dt == i16:
        return torch.int16
    if dt == u1:
        return torch.bool
    if dt == u8:
        return torch.uint8
    if dt == f16:
        return torch.float16

    if dt in (u16, u32, u64):
        if hasattr(torch, "uint16"):
            if dt == u16:
                return torch.uint16
            if dt == u32:
                return torch.uint32
            if dt == u64:
                return torch.uint64
        raise RuntimeError(f"PyTorch doesn't support {dt.to_string()} data type before version 2.3.0.")

    if dt in {torch.float32, torch.int32, torch.bool}:
        return dt
    raise RuntimeError(f"PyTorch doesn't support {dt.to_string()} data type.")


def to_quadrants_type(dt):
    """Convert primitive type id, numpy or torch data type to its counterpart in quadrants.

    Args:
        dt (DataType): The desired data type to convert.

    Returns:
        DataType: The counterpart data type in quadrants.

    """
    _type = type(dt)
    if _type is int:
        return MAP_TYPE_IDS[dt]

    if issubclass(_type, _qd_core.DataTypeCxx):
        return dt

    if dt == np.float32:
        return f32
    if dt == np.float64:
        return f64
    if dt == np.int32:
        return i32
    if dt == np.int64:
        return i64
    if dt == np.int8:
        return i8
    if dt == np.int16:
        return i16
    if dt == np.bool_:
        return u1
    if dt == np.uint8:
        return u8
    if dt == np.uint16:
        return u16
    if dt == np.uint32:
        return u32
    if dt == np.uint64:
        return u64
    if dt == np.half:
        return f16

    if has_pytorch():
        import torch  # pylint: disable=C0415

        # pylint: disable=E1101
        if dt == torch.float32:
            return f32
        if dt == torch.float64:
            return f64
        if dt == torch.int32:
            return i32
        if dt == torch.int64:
            return i64
        if dt == torch.int8:
            return i8
        if dt == torch.int16:
            return i16
        if dt == torch.bool:
            return u1
        if dt == torch.uint8:
            return u8
        if dt == torch.float16:
            return f16

        if hasattr(torch, "uint16"):
            if dt == torch.uint16:
                return u16
            if dt == torch.uint32:
                return u32
            if dt == torch.uint64:
                return u64

        raise RuntimeError(f"PyTorch doesn't support {dt.to_string()} data type before version 2.3.0.")

    raise AssertionError(f"Unknown type {dt}")


class DataTypeCxxWrapper(_qd_core.DataTypeCxx):
    __slots__ = ("_hash",)

    def __init__(self, dtype: _qd_core.Type):
        super().__init__(dtype)
        try:
            self._hash = super().__hash__()
        except RuntimeError:
            # Hash may not be supported
            pass

    def __hash__(self):
        return self._hash


def cook_dtype(dtype: Any) -> _qd_core.DataTypeCxx:
    # Convert Python dtype to CPP dtype
    _type = type(dtype)
    if issubclass(_type, _qd_core.DataTypeCxx):
        return dtype
    if issubclass(_type, _qd_core.Type):
        return DataTypeCxxWrapper(dtype)
    if dtype is float:
        return impl.get_runtime().default_fp
    if dtype is int:
        return impl.get_runtime().default_ip
    if dtype is bool:
        return u1
    raise ValueError(f"Invalid data type {dtype}")


def dtype_to_torch_dtype(dtype: Any):
    import torch  # pylint: disable=C0415

    return {
        float: torch.float32,
        int: torch.int32,
        i32: torch.int32,
        f32: torch.float32,
        i64: torch.int64,
        f64: torch.float64,
        bool: torch.bool,
        u1: torch.bool,
    }[dtype]


def in_quadrants_scope():
    return impl.inside_kernel()


def in_python_scope():
    return not in_quadrants_scope()


def quadrants_scope(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        assert in_quadrants_scope(), f"{func.__name__} cannot be called in Python-scope"
        return func(*args, **kwargs)

    return wrapped


def python_scope(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        assert in_python_scope(), f"{func.__name__} cannot be called in Quadrants-scope"
        return func(*args, **kwargs)

    return wrapped


def warning(msg, warning_type=UserWarning, stacklevel=1, print_stack=True):
    """Print a warning message. Note that the builtin `warnings` module is
    unreliable since it may be suppressed by other packages such as IPython.

    Args:
        msg (str): message to print.
        warning_type (Type[Warning]): type of warning.
        stacklevel (int): warning stack level from the caller.
        print_stack (bool): whether to print the stack
    """
    if not is_logging_effective("warn"):
        return
    if print_stack:
        msg += f"\n{get_traceback(stacklevel)}"
    warnings.warn(Fore.YELLOW + Style.BRIGHT + msg + Style.RESET_ALL, warning_type)


def get_traceback(stacklevel=1):
    s = traceback.extract_stack()[: -1 - stacklevel]
    return "".join(traceback.format_list(s))


class DataOriented(Protocol):
    """An instance whose class carries the data-oriented marker."""

    _data_oriented: ClassVar[bool]


# Class layouts do not depend on qd.init settings; weak keys release entries when classes are collected.
_has_slots_by_data_oriented_class: WeakIdentityCache[bool] = WeakIdentityCache()


def cached_reject_slotted_data_oriented_class(data_oriented_class: type) -> None:
    """Reject slotted data-oriented kernel containers, caching the check by class identity."""
    has_slots = _has_slots_by_data_oriented_class.get(data_oriented_class)
    if has_slots is None:
        # Empty-slot bases such as ABC are safe when the instance still has a dictionary.
        # Member descriptors identify actual slot storage, rather than the __slots__ declaration.
        # Named-tuple subclasses can have a dictionary, but their named values still live in tuple storage.
        # Their field descriptors are not MemberDescriptorType, so the MRO check below does not catch them.
        has_slots = issubclass(data_oriented_class, tuple) or (
            # CPython uses __dictoffset__ to locate the instance dictionary pointer in the object's memory layout.
            # Zero means no instance dictionary; positive and negative values both indicate dictionary support.
            data_oriented_class.__dictoffset__ == 0
            or any(
                isinstance(member, types.MemberDescriptorType)
                for base in data_oriented_class.__mro__
                for member in base.__dict__.values()
            )
        )
        _has_slots_by_data_oriented_class[data_oriented_class] = has_slots
    if has_slots:
        raise QuadrantsRuntimeTypeError(
            f"Data-oriented class {data_oriented_class.__name__!r} cannot be passed to a kernel "
            "because it lacks an instance dictionary or stores members in slots. "
            "Use an ordinary data-oriented class with members stored in __dict__, not a slotted class or named tuple."
        )


def is_data_oriented(obj: object) -> TypeGuard[DataOriented]:
    """Check whether the object's class inherits the data-oriented marker.

    Class dictionaries bypass metaclass attribute hooks, which can recurse indefinitely on Genesis's Pydantic objects.
    """
    for klass in type(obj).__mro__:
        flag = klass.__dict__.get("_data_oriented")
        if flag is not None:
            return flag
    return False


def is_dataclass_instance(obj: Any) -> TypeGuard["DataclassInstance"]:
    """Recognize a dataclass instance, excluding class objects.

    Direct class-dictionary lookup avoids the metaclass recursion that dataclasses.is_dataclass can trigger.
    """
    if isinstance(obj, type):
        return False
    for klass in type(obj).__mro__:
        if "__dataclass_fields__" in klass.__dict__:
            return True
    return False


def is_container(obj: object) -> bool:
    return isinstance(obj, QdTuple) or is_dataclass_instance(obj) or is_data_oriented(obj)


def is_qd_template(annotation: Any) -> bool:
    return annotation is Template or type(annotation) is Template


@functools.lru_cache(maxsize=1)
def _quadrants_package_dir() -> str:
    """Return the absolute path to the installed quadrants package directory."""
    import quadrants as _qd_pkg  # pylint: disable=C0415

    return os.path.realpath(os.path.dirname(_qd_pkg.__file__))


def is_quadrants_internal_file(filepath: str) -> bool:
    """Return True if filepath is inside the quadrants package (suppresses purity violations)."""
    return os.path.realpath(filepath).startswith(_quadrants_package_dir() + os.sep)


def is_from_quadrants_module(obj: object) -> bool:
    """Return True if obj is a quadrants module or class (not an instance).

    This is intentionally restricted to modules and classes so that mutable
    instance attributes are still flagged as purity violations.
    """

    if isinstance(obj, types.ModuleType):
        name = getattr(obj, "__name__", "")
        return name == "quadrants" or name.startswith("quadrants.")
    if isinstance(obj, type):
        mod = getattr(obj, "__module__", None)
        return mod is not None and (mod == "quadrants" or mod.startswith("quadrants."))
    return False


__all__ = []
