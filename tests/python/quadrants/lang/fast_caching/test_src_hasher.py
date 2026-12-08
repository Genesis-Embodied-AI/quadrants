import importlib
import os
import pathlib
import shutil
import subprocess
import sys
from enum import IntEnum
from typing import Callable

import pydantic
import pytest

import quadrants as qd
from quadrants.lang import _wrap_inspect
from quadrants.lang._fast_caching import function_hasher, src_hasher
from quadrants.lang._wrap_inspect import get_source_info_and_src

from tests.helpers import test_utils
from tests.helpers.runtime import qd_init_same_arch

TEST_RAN = "test ran"
RET_SUCCESS = 42


@pytest.mark.parametrize(
    "key,value",
    [
        ("random_seed", 123),
        ("cpu_per_worker_min_block_dim", 1),
        ("cpu_fixed_block_dim", 16),
        ("cpu_work_scheduling", qd.CPUWorkScheduling.FIXED_SIZE),
    ],
)
@test_utils.test()
def test_src_hasher_create_cache_key_vary_config(key, value) -> None:
    """Source+config key (L1) is stable across re-init with identical config, changes when the config changes.

    L1 is the level to test: config feeds only into it, and L2 just adds the args-narrow hash on top.
    """

    @qd.kernel
    def f1() -> None:
        pass

    # for some reason, print_ir_dbg_info is being set to True after a bit
    # so we are forcing it to false each initialization for now
    qd_init_same_arch(print_ir_dbg_info=False)
    kernel_info, _src = get_source_info_and_src(f1.fn)
    cache_key_base = src_hasher.make_source_config_key(kernel_info)

    qd_init_same_arch(print_ir_dbg_info=False)
    kernel_info, _src = get_source_info_and_src(f1.fn)
    cache_key_same = src_hasher.make_source_config_key(kernel_info)

    qd_init_same_arch(print_ir_dbg_info=False, **{key: value})
    kernel_info, _src = get_source_info_and_src(f1.fn)
    cache_key_diff = src_hasher.make_source_config_key(kernel_info)

    assert cache_key_base == cache_key_same
    assert cache_key_same != cache_key_diff

    # Restoring the original configuration must restore its cache key, with no stale state from the changed setting.
    qd_init_same_arch(print_ir_dbg_info=False)
    assert src_hasher.make_source_config_key(kernel_info) == cache_key_base


@test_utils.test()
def test_src_hasher_create_cache_key_varies_with_device_caps(monkeypatch) -> None:
    # The device-caps fingerprint is plumbed in from config_hasher; stub it so we can exercise the keying without a
    # second physical device. Same source / args / config but different caps must yield a different cache key, so a
    # cache dir shared across devices (or machines) cannot serve an artifact compiled for the wrong capabilities.
    #
    # Caps belong to L1, not the args-narrow L2 key: they change codegen without changing argument identity.
    from quadrants.lang._fast_caching import config_hasher

    @qd.kernel
    def f1() -> None:
        pass

    qd_init_same_arch(print_ir_dbg_info=False)
    kernel_info, _src = get_source_info_and_src(f1.fn)

    monkeypatch.setattr(config_hasher, "hash_device_caps", lambda: "caps-A")
    key_caps_a = src_hasher.make_source_config_key(kernel_info)
    key_caps_a_again = src_hasher.make_source_config_key(kernel_info)

    monkeypatch.setattr(config_hasher, "hash_device_caps", lambda: "caps-B")
    key_caps_b = src_hasher.make_source_config_key(kernel_info)

    assert key_caps_a == key_caps_a_again
    assert key_caps_a != key_caps_b


@test_utils.test()
def test_src_hasher_validate_hashed_function_infos(monkeypatch, tmp_path: pathlib.Path, temporary_module) -> None:
    test_files_path = pathlib.Path("tests/python/quadrants/lang/fast_caching/test_files")
    monkeypatch.syspath_prepend(tmp_path)

    def setup_folder(filename: str) -> None:
        shutil.copy2(test_files_path / filename, tmp_path / "child_diff.py")

    setup_folder("child_diff_base.py")
    mod = temporary_module("child_diff")

    def get_fileinfos(functions: list[Callable]) -> list[_wrap_inspect.FunctionSourceInfo]:
        fileinfos = []
        for f in functions:
            file_info, _src = _wrap_inspect.get_source_info_and_src(f)
            fileinfos.append(file_info)
        return fileinfos

    fileinfos = get_fileinfos([mod.f1.fn, mod.f2.fn])
    hashed_fileinfos = function_hasher.hash_functions(fileinfos)
    assert function_hasher.validate_hashed_function_infos(hashed_fileinfos)

    setup_folder("child_diff_same.py")
    assert function_hasher.validate_hashed_function_infos(hashed_fileinfos)

    setup_folder("child_diff_diff.py")
    assert not function_hasher.validate_hashed_function_infos(hashed_fileinfos)

    setup_folder("child_diff_same.py")
    assert function_hasher.validate_hashed_function_infos(hashed_fileinfos)


@test_utils.test()
def test_src_hasher_store_validate(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, temporary_module) -> None:
    test_files_path = pathlib.Path("tests/python/quadrants/lang/fast_caching/test_files")

    ir_keyed_cache_path = tmp_path / "cache"
    temp_import_path = tmp_path / "temp_import"
    temp_import_path.mkdir(exist_ok=True)

    qd_init_same_arch(ir_keyed_disk_cache_file_path=str(ir_keyed_cache_path))

    monkeypatch.syspath_prepend(temp_import_path)

    def setup_folder(filename: str) -> None:
        shutil.copy2(test_files_path / filename, temp_import_path / "child_diff_test_src_hasher_store_validate.py")

    def get_fileinfos(functions: list[Callable]) -> list[_wrap_inspect.FunctionSourceInfo]:
        fileinfos = []
        for f in functions:
            file_info, _src = _wrap_inspect.get_source_info_and_src(f)
            fileinfos.append(file_info)
        return fileinfos

    setup_folder("child_diff_base.py")
    mod = temporary_module("child_diff_test_src_hasher_store_validate")
    kernel_info = get_fileinfos([mod.f1.fn])[0]
    fileinfos = get_fileinfos([mod.f1.fn, mod.f2.fn])
    # L2 key: source+config (L1) + narrow-args-hash. Use an empty narrow-args-hash since the test isn't exercising args
    # at all - it tests the helper-source-change invalidation logic, which lives in L2.
    fast_cache_key = src_hasher.make_full_cache_key(
        src_hasher.make_source_config_key(kernel_info), pruned_args_disk_spec_sig=""
    )

    assert fast_cache_key is not None

    kernel_cache_key = "I'm a kernel cache key"

    assert src_hasher.load(fast_cache_key) is None

    some_used_vars = {"fee", "fi", "fo"}
    src_hasher.store(kernel_cache_key, fast_cache_key, fileinfos, some_used_vars)

    def assert_loaded(cache_key: str) -> None:
        res = src_hasher.load(cache_key)
        assert res is not None and res.frontend_cache_key == kernel_cache_key

    def assert_not_loaded(cache_key: str) -> None:
        assert src_hasher.load(cache_key) is None

    assert_loaded(fast_cache_key)

    setup_folder("child_diff_same.py")
    assert_loaded(fast_cache_key)

    setup_folder("child_diff_diff.py")
    assert_not_loaded(fast_cache_key)

    setup_folder("child_diff_same.py")
    assert_loaded(fast_cache_key)

    assert_not_loaded("abcdefg")

    loaded = src_hasher.load(fast_cache_key)
    assert loaded is not None
    assert loaded.used_py_dataclass_parameters == some_used_vars
    # The new schema-v3+v4 AST-resolved fields default to empty for kernels with no graph_do_while / checkpoint
    # metadata, exercising the BaseModel default path on round-trip.
    assert loaded.graph_do_while_levels is None
    assert loaded.checkpoint_yield_on_args == []
    assert loaded.checkpoint_yield_on_cpp_arg_ids == []
    assert loaded.checkpoint_user_labels_by_cp_id == []
    assert loaded.checkpoint_user_label_enum_qualnames == []


@test_utils.test()
def test_src_hasher_store_validate_round_trips_schema_v3_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, temporary_module
) -> None:
    """Schema v3 (`cachevalue-v3-ast-resolved-ids`) added AST-resolved arg-id fields to the persisted ``CacheValue`` so
    the launch path can forward them after a fast-cache restore (which skips AST transformation). This test pins the
    round-trip for the new fields -- ``graph_do_while_levels`` as 3-tuples carrying ``cond_cpp_arg_id``, plus
    ``checkpoint_yield_on_args`` / ``checkpoint_yield_on_cpp_arg_ids`` / ``checkpoint_user_labels_by_cp_id``. Without
    this, a schema bug (wrong tuple arity, dropped field, mis-typed BaseModel default) would only surface via a hard-to-
    debug functional regression in a fast-cached checkpoint / graph_do_while kernel."""
    test_files_path = pathlib.Path("tests/python/quadrants/lang/fast_caching/test_files")

    ir_keyed_cache_path = tmp_path / "cache"
    temp_import_path = tmp_path / "temp_import"
    temp_import_path.mkdir(exist_ok=True)

    qd_init_same_arch(ir_keyed_disk_cache_file_path=str(ir_keyed_cache_path))

    monkeypatch.syspath_prepend(temp_import_path)
    shutil.copy2(test_files_path / "child_diff_base.py", temp_import_path / "child_diff_schema_v3.py")
    mod = temporary_module("child_diff_schema_v3")
    info, _src = _wrap_inspect.get_source_info_and_src(mod.f1.fn)
    fileinfos = [info]
    # L2 key (source+config, then the args-narrow tail) - the layer ``store`` / ``load`` operate on.
    l1_key = src_hasher.make_source_config_key(info)
    pruned_args_disk_spec_sig = src_hasher.build_pruned_args_disk_spec_sig(False, info, [], [], None)
    assert pruned_args_disk_spec_sig is not None
    fast_cache_key = src_hasher.make_full_cache_key(l1_key, pruned_args_disk_spec_sig)
    assert fast_cache_key is not None

    gdw_levels = [("self.outer", -1, 4), ("self.inner", 0, 5)]
    cp_yield_args = ["self.flag", None, "params.flag"]
    cp_yield_cpp_ids = [3, -1, 7]
    cp_user_labels = [10, None, 20]

    src_hasher.store(
        "kernel_cache_key_v3",
        fast_cache_key,
        fileinfos,
        {"used_var"},
        graph_do_while_levels=gdw_levels,
        checkpoint_yield_on_args=cp_yield_args,
        checkpoint_yield_on_cpp_arg_ids=cp_yield_cpp_ids,
        checkpoint_user_labels_by_cp_id=cp_user_labels,
    )

    loaded = src_hasher.load(fast_cache_key)
    assert loaded is not None
    assert loaded.frontend_cache_key == "kernel_cache_key_v3"
    assert loaded.graph_do_while_levels == [("self.outer", -1, 4), ("self.inner", 0, 5)]
    assert loaded.checkpoint_yield_on_args == cp_yield_args
    assert loaded.checkpoint_yield_on_cpp_arg_ids == cp_yield_cpp_ids
    assert loaded.checkpoint_user_labels_by_cp_id == cp_user_labels
    # Plain-int labels record `None` in the parallel qualname column (no IntEnum identity to preserve).
    assert loaded.checkpoint_user_label_enum_qualnames == [None, None, None]


@test_utils.test()
def test_src_hasher_intenum_qualname_round_trip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, temporary_module
) -> None:
    """Schema v4 (`cachevalue-v4-intenum-qualnames`) added a parallel `checkpoint_user_label_enum_qualnames` column so
    an ``IntEnum`` cp_id round-trips through fast-cache restore as the original enum member rather than the underlying
    int. ``src_hasher.store`` derives the qualname column from the live label list (which still holds the original
    ``IntEnum`` instances) before pydantic int-coerces them; ``_resolve_intenum_member`` re-imports the enum class on
    load. This test covers both the store-side derivation (mixed IntEnum / plain int / None) and the load-side
    resolution (verifies identity is preserved, not just int equality)."""
    test_files_path = pathlib.Path("tests/python/quadrants/lang/fast_caching/test_files")
    ir_keyed_cache_path = tmp_path / "cache"
    temp_import_path = tmp_path / "temp_import"
    temp_import_path.mkdir(exist_ok=True)
    qd_init_same_arch(ir_keyed_disk_cache_file_path=str(ir_keyed_cache_path))
    monkeypatch.syspath_prepend(temp_import_path)
    shutil.copy2(test_files_path / "child_diff_base.py", temp_import_path / "child_diff_v4_intenum.py")
    mod = temporary_module("child_diff_v4_intenum")
    info, _src = _wrap_inspect.get_source_info_and_src(mod.f1.fn)
    # L2 key (source+config, then the args-narrow tail) - the layer ``store`` / ``load`` operate on.
    l1_key = src_hasher.make_source_config_key(info)
    pruned_args_disk_spec_sig = src_hasher.build_pruned_args_disk_spec_sig(False, info, [], [], None)
    assert pruned_args_disk_spec_sig is not None
    fast_cache_key = src_hasher.make_full_cache_key(l1_key, pruned_args_disk_spec_sig)
    assert fast_cache_key is not None

    # Reference the module-level enum below so it has a real importable qualname.
    src_hasher.store(
        "kernel_cache_key_v4",
        fast_cache_key,
        [info],
        {"used_var"},
        checkpoint_yield_on_args=["flag", None, "flag"],
        checkpoint_yield_on_cpp_arg_ids=[1, -1, 1],
        checkpoint_user_labels_by_cp_id=[_HasherTestStage.LOAD, None, _HasherTestStage.REDUCE],
    )

    loaded = src_hasher.load(fast_cache_key)
    assert loaded is not None
    # Persisted raw labels are plain ints (pydantic coerced them); the qualname column is what carries identity.
    assert loaded.checkpoint_user_labels_by_cp_id == [5, None, 9]
    assert loaded.checkpoint_user_label_enum_qualnames == [
        f"{_HasherTestStage.__module__}.{_HasherTestStage.__qualname__}.LOAD",
        None,
        f"{_HasherTestStage.__module__}.{_HasherTestStage.__qualname__}.REDUCE",
    ]

    # Resolver round-trip: rebuild each slot through `_resolve_intenum_member` and confirm enum identity (not just int-
    # equality) is preserved.
    resolved = [
        src_hasher._resolve_intenum_member(qn, lbl)
        for qn, lbl in zip(loaded.checkpoint_user_label_enum_qualnames, loaded.checkpoint_user_labels_by_cp_id)
    ]
    assert resolved == [_HasherTestStage.LOAD, None, _HasherTestStage.REDUCE]
    assert isinstance(resolved[0], _HasherTestStage)
    assert isinstance(resolved[2], _HasherTestStage)

    # Resolver fallback: an unresolvable qualname (e.g. enum class moved/renamed since cache write) must drop back to
    # the persisted int rather than raising, so a stale cache entry degrades gracefully.
    assert src_hasher._resolve_intenum_member("nonexistent.Module.Stage.LOAD", 5) == 5


# Top-level IntEnum used by `test_src_hasher_intenum_qualname_round_trip` so the resolver can re-import it via
# `importlib.import_module("tests.python.quadrants.lang.fast_caching.test_src_hasher")`. Lives at module scope (not
# inside the test) for the same reason `_FastcacheStage` / `_Stage` do in `test_checkpoint.py`.
class _HasherTestStage(IntEnum):
    LOAD = 5
    REDUCE = 9


# Should be enough to run these on cpu I think, and anything involving
# stdout/stderr capture is fairly flaky on other arch
@test_utils.test(arch=qd.cpu)
@pytest.mark.parametrize(
    "print_non_pure",
    [
        None,
        False,
        True,
    ],
)
def test_src_hasher_print_non_pure(tmp_path: pathlib.Path, print_non_pure: bool | None, capfd) -> None:
    """
    Test qd.init parameter print_non_pure, which should print non pure functions when enabled
    """
    if print_non_pure:
        qd_init_same_arch(
            ir_keyed_disk_cache_file_path=str(tmp_path), ir_keyed_disk_cache=True, print_non_pure=print_non_pure
        )
    else:
        qd_init_same_arch(ir_keyed_disk_cache_file_path=str(tmp_path), ir_keyed_disk_cache=True)

    @qd.pure
    @qd.kernel
    def k1_pure() -> None:
        pass

    k1_pure()
    out, _err = capfd.readouterr()
    output_contains_not_pure = "[NOT_PURE]" in out
    assert not output_contains_not_pure

    @qd.kernel
    def not_pure_k1() -> None:
        pass

    not_pure_k1()
    out, _err = capfd.readouterr()
    output_contains_not_pure = "[NOT_PURE]" in out
    if output_contains_not_pure:
        assert not_pure_k1.__name__ in out
    if print_non_pure is None:
        assert not output_contains_not_pure
    else:
        assert output_contains_not_pure == print_non_pure


class VaryKernelFuncKernelArgs(pydantic.BaseModel):
    arch: str
    ir_keyed_disk_cache_file_path: str
    module_file_path: str
    module_name: str


def src_hasher_vary_kernel_func_child(args: list[str]) -> None:
    args_obj: VaryKernelFuncKernelArgs = VaryKernelFuncKernelArgs.model_validate_json(args[0])
    qd.init(
        arch=getattr(qd, args_obj.arch),
        ir_keyed_disk_cache=True,
        ir_keyed_disk_cache_file_path=args_obj.ir_keyed_disk_cache_file_path,
        src_ll_cache=True,
    )
    sys.path.append(args_obj.module_file_path)
    mod = importlib.import_module(args_obj.module_name)
    info, _src = _wrap_inspect.get_source_info_and_src(mod.f1.fn)
    cache_key = src_hasher.make_source_config_key(info)
    print(f"CACHE_KEY={cache_key}")

    print(TEST_RAN)
    sys.exit(RET_SUCCESS)


# Should be enough to run these on cpu I think, and anything involving
# stdout/stderr capture is fairly flaky on other arch
@test_utils.test(arch=qd.cpu)
@pytest.mark.skipif(sys.platform.startswith("win"), reason="Windows stderr not working with capfd")
def test_src_hasher_vary_kernel_func(tmp_path: pathlib.Path) -> None:
    test_files_path = pathlib.Path("tests/python/quadrants/lang/fast_caching/test_files")

    assert qd.lang is not None
    arch = qd.lang.impl.current_cfg().arch.name
    env = dict(os.environ)
    env["PYTHONPATH"] = "."

    module_file_path = tmp_path / "module"
    module_file_path.mkdir()

    def get_cache_key(name: str) -> str | None:
        target_mod = "target"
        shutil.copy(test_files_path / f"{name}.py", module_file_path / f"{target_mod}.py")
        args_obj = VaryKernelFuncKernelArgs(
            arch=arch,
            ir_keyed_disk_cache_file_path=str(tmp_path / "cache"),
            module_file_path=str(module_file_path),
            module_name=target_mod,
        )
        args_json = VaryKernelFuncKernelArgs.model_dump_json(args_obj)
        cmd_line = [sys.executable, __file__, src_hasher_vary_kernel_func_child.__name__, args_json]
        print("cmd_line", " ".join(cmd_line))
        proc = subprocess.run(
            cmd_line,
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != RET_SUCCESS:
            print(" ".join(cmd_line))
            print(proc.stdout)  # needs to do this to see error messages
            print("-" * 100)
            print(proc.stderr)
        assert TEST_RAN in proc.stdout
        assert proc.returncode == RET_SUCCESS
        cache_key = None
        for line in proc.stdout.split("\n"):
            print("line", line)
            if line.startswith("CACHE_KEY="):
                cache_key = line.strip().partition("=")[2]
        assert cache_key
        return cache_key

    key_base = get_cache_key("f1_base")
    key_same = get_cache_key("f1_same")
    key_diff = get_cache_key("f1_diff")

    assert key_base is not None
    assert key_base != ""
    assert key_base == key_same
    assert key_base != key_diff


# The following lines are critical for subprocess-using tests to work.
if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2:])
