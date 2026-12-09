import os
import pathlib
import platform
from contextlib import contextmanager

import pytest

import quadrants as qd

from tests.helpers import test_utils


@contextmanager
def patch_os_environ_helper(custom_environ: dict, excludes: dict):
    """
    Temporarily patch os.environ for testing.
    Originally created by @rexwangcc in test_cli.py
    @archibate tweaked this method to be an os.environ patcher.

    The patched environ will be:
        custom_environ + (os.environ - excludes - custom_environ).

    I.e.:

    1. custom_environ could override os.environ.
    2. os.environ keys match excludes will not be included.

    :parameter custom_environ:
        Specify the base environment of patch, these values must
        be included.

    :parameter excludes:
        When copying from os.environ, specify keys to be excluded.
    """
    environ = {}
    for key in os.environ.keys():
        if key not in excludes:
            environ[key] = os.environ[key]
    for key in custom_environ.keys():
        environ[key] = custom_environ[key]
    try:
        cached_environ = os.environ
        os.environ = environ
        yield os.environ
    finally:
        os.environ = cached_environ


@pytest.mark.skipif(
    platform.system() == "Windows",
    reason="XDG Base Directory Specification is only supported on *nix.",
)
@test_utils.test()
def test_xdg_basedir(tmpdir):
    orig_cache = os.environ.get("XDG_CACHE_HOME", None)
    try:
        # Note: This test intentionally calls os.putenv instead of using the
        # patch_os_environ_helper because we need to propagate the change in
        # environment to the native C++ code.
        os.putenv("XDG_CACHE_HOME", str(tmpdir))

        qd_python_core = qd._lib.utils.import_qd_python_core()
        repo_dir = qd_python_core.get_repo_dir()

        repo_path = pathlib.Path(repo_dir).resolve()
        expected_path = pathlib.Path(tmpdir / "quadrants").resolve()

        assert repo_path == expected_path

    finally:
        if orig_cache is None:
            os.unsetenv("XDG_CACHE_HOME")
        else:
            os.environ["XDG_CACHE_HOME"] = orig_cache


init_args = {
    # 'key': [default, choices],
    "log_level": ["info", ["error", "warn", "info", "debug", "trace"]],
    "gdb_trigger": [False, [True, False]],
    "advanced_optimization": [True, [True, False]],
    "debug": [False, [True, False]],
    "cpu_fixed_block_dim": [32, [1, 17, 64]],
    "cpu_per_worker_min_block_dim": [512, [1, 16, 512]],
    "print_ir": [False, [True, False]],
    "fast_math": [True, [True, False]],
    "flatten_if": [False, [True, False]],
    "kernel_profiler": [False, [True, False]],
    "check_out_of_bound": [False, [True, False]],
    "print_accessor_ir": [False, [True, False]],
    "print_struct_llvm_ir": [False, [True, False]],
    "print_kernel_llvm_ir": [False, [True, False]],
    "print_kernel_llvm_ir_optimized": [False, [True, False]],
    # FIXME: figure out why these two failed test:
    #'device_memory_fraction': [0.0, [0.5, 1, 0]],
    #'device_memory_GB': [1.0, [0.5, 1, 1.5, 2]],
}

env_configs = ["QD_" + key.upper() for key in init_args.keys()]

special_init_cfgs = [
    "log_level",
    "gdb_trigger",
]


@pytest.mark.parametrize("key,values", init_args.items())
@test_utils.test()
def test_init_arg(key, values):
    # For each option, check that:
    # 1. Omitting it gives the expected default.
    # 2. Passing each listed value as a qd.init() keyword argument sets that value.
    # 3. Setting its QD_... environment variable sets that value.
    default, values = values

    # helper function:
    def test_arg(key, value, kwargs={}):
        if key in special_init_cfgs:
            spec_cfg = qd.init(_test_mode=True, **kwargs)
            cfg = spec_cfg
        else:
            qd.init(**kwargs)
            cfg = qd.lang.impl.current_cfg()
        assert getattr(cfg, key) == value

    with patch_os_environ_helper({}, excludes=env_configs):
        # test if default value is correct:
        test_arg(key, default)

        # test if specified in argument:
        for value in values:
            kwargs = {key: value}
            test_arg(key, value, kwargs)

    # test if specified in environment:
    env_key = "QD_" + key.upper()
    for value in values:
        env_value = str(int(value) if isinstance(value, bool) else value)
        environ = {env_key: env_value}
        with patch_os_environ_helper(environ, excludes=env_configs):
            test_arg(key, value)


@pytest.mark.parametrize("arch", test_utils.expected_archs())
def test_init_arch(arch):
    with patch_os_environ_helper({}, excludes=["QD_ARCH"]):
        qd.init(arch=arch)
        assert qd.lang.impl.current_cfg().arch == arch


def test_init_arch_optional_defaults_to_cpu():
    with patch_os_environ_helper({}, excludes=["QD_ARCH"]):
        qd.init()
        assert qd.lang.impl.current_cfg().arch == qd.cpu


@pytest.mark.parametrize("arch", test_utils.expected_archs())
def test_init_arch_arg_overrides_env(arch):
    # QD_ARCH is an unsupported backend, so if it still overrode the argument, adaptive_arch_select would fall back to
    # cpu and the assert would fail.
    with patch_os_environ_helper({"QD_ARCH": "opencl"}, excludes=["QD_ARCH"]):
        qd.init(arch=arch)
        assert qd.lang.impl.current_cfg().arch == arch


@test_utils.test(arch=qd.cpu)
def test_init_bad_arg():
    with pytest.raises(KeyError):
        qd.init(_test_mode=True, debug=True, foo_bar=233)


@test_utils.test(arch=qd.cpu)
def test_init_require_version():
    qd_python_core = qd._lib.utils.import_qd_python_core()
    require_version = "{}.{}.{}".format(
        qd_python_core.get_version_major(),
        qd_python_core.get_version_minor(),
        qd_python_core.get_version_patch(),
    )
    qd.init(_test_mode=True, debug=True, require_version=require_version)


@test_utils.test(arch=qd.cpu)
def test_init_bad_require_version():
    with pytest.raises(Exception):
        qd_python_core = qd._lib.utils.import_qd_python_core()
        bad_require_version = "{}.{}.{}".format(
            qd_python_core.get_version_major(),
            qd_python_core.get_version_minor(),
            qd_python_core.get_version_patch() + 1,
        )
        qd.init(_test_mode=True, debug=True, require_version=bad_require_version)


@pytest.mark.parametrize("level", [qd.DEBUG, qd.TRACE, qd.INFO, qd.WARN, qd.ERROR, qd.CRITICAL])
@test_utils.test(arch=qd.cpu)
def test_supported_log_levels(level):
    spec_cfg = qd.init(_test_mode=True, log_level=level)
    assert spec_cfg.log_level == level


@pytest.mark.parametrize("level", [qd.DEBUG, qd.TRACE, qd.INFO, qd.WARN, qd.ERROR, qd.CRITICAL])
@test_utils.test(arch=qd.cpu)
def test_supported_log_levels(level):
    spec_cfg = qd.init(_test_mode=True)
    qd.set_logging_level(level)
    assert qd._logging.is_logging_effective(level)


@pytest.mark.parametrize("option_name", ["src_keyed_cache", "src_ll_cache"])
@pytest.mark.parametrize("from_environment", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_source_cache_option_aliases(
    option_name: str, from_environment: bool, enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that both source-cache option names enable and disable caching through keywords or the environment."""
    monkeypatch.delenv("QD_SRC_KEYED_CACHE", raising=False)
    monkeypatch.delenv("QD_SRC_LL_CACHE", raising=False)
    options = {} if from_environment else {option_name: enabled}
    if from_environment:
        monkeypatch.setenv("QD_" + option_name.upper(), str(int(enabled)))
    config = qd.init(arch=qd.cpu, _test_mode=True, **options)
    assert config.src_keyed_cache is enabled


@pytest.mark.parametrize("option_name", ["src_keyed_cache", "src_ll_cache"])
def test_source_cache_keyword_overrides_environment(option_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that source caching defaults to enabled and an explicit keyword overrides its environment variable."""
    monkeypatch.delenv("QD_SRC_KEYED_CACHE", raising=False)
    monkeypatch.delenv("QD_SRC_LL_CACHE", raising=False)
    assert qd.init(arch=qd.cpu, _test_mode=True).src_keyed_cache is True
    monkeypatch.setenv("QD_" + option_name.upper(), "1")
    assert qd.init(arch=qd.cpu, _test_mode=True, **{option_name: False}).src_keyed_cache is False


@pytest.mark.parametrize(
    "old_from_environment,new_from_environment", [(False, False), (False, True), (True, False), (True, True)]
)
def test_source_cache_rejects_both_option_names(
    old_from_environment: bool, new_from_environment: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that supplying both source-cache names is rejected, including combinations of keywords and environment."""
    monkeypatch.delenv("QD_SRC_KEYED_CACHE", raising=False)
    monkeypatch.delenv("QD_SRC_LL_CACHE", raising=False)
    options = {}
    for name, from_environment in (("src_ll_cache", old_from_environment), ("src_keyed_cache", new_from_environment)):
        if from_environment:
            monkeypatch.setenv("QD_" + name.upper(), "1")
        else:
            options[name] = True
    with pytest.raises(ValueError, match="Cannot specify both src_ll_cache and src_keyed_cache"):
        qd.init(arch=qd.cpu, _test_mode=True, **options)


@pytest.mark.parametrize("debug", [False, True])
@test_utils.test(arch=qd.cpu)
def test_debug_requires_reinitialization(debug: bool) -> None:
    """Check that debug cannot change after init and a new init can select either debug mode."""
    qd.init(arch=qd.cpu, debug=debug)
    for config in (qd.lang.impl.current_cfg(), qd.lang.impl.default_cfg()):
        with pytest.raises(AttributeError):
            config.debug = not debug
        assert config.debug is debug

    qd.init(arch=qd.cpu, debug=not debug)
    assert qd.lang.impl.current_cfg().debug is not debug
