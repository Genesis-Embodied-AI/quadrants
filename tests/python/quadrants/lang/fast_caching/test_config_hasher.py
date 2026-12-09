import quadrants as qd
from quadrants._lib.core.quadrants_python import CompileConfig
from quadrants.lang import impl
from quadrants.lang._fast_caching import config_hasher

from tests.helpers import test_utils
from tests.helpers.runtime import qd_init_same_arch


@test_utils.test()
def test_config_hasher():
    assert qd.cfg is not None

    qd_init_same_arch()
    h_base = config_hasher.hash_compile_config(impl.current_cfg())

    qd_init_same_arch()
    h_same = config_hasher.hash_compile_config(impl.current_cfg())

    qd_init_same_arch(random_seed=123)
    h_diff = config_hasher.hash_compile_config(impl.current_cfg())

    assert h_base == h_same
    assert h_base != h_diff


def test_config_hasher_ignores_debug_and_runtime_only_keys() -> None:
    """Check that diagnostic destinations and runtime handles leave the compiler config hash unchanged."""
    baseline = CompileConfig()
    h_base = config_hasher.hash_compile_config(baseline)
    for options in (
        {"debug_dump_path": "/tmp/some-other-ir-dump-dir/"},
        {"cuda_stack_limit": 32768},
        {"external_metal_command_queue": 0x1234},
        {"external_metal_command_queue": 0x5678},
        {"external_metal_command_queue": 0},
    ):
        assert config_hasher.hash_compile_config(CompileConfig(**options)) == h_base

    assert config_hasher.hash_compile_config(CompileConfig(fast_math=not baseline.fast_math)) != h_base


@test_utils.test()
def test_hash_device_caps_is_stable_and_tagged():
    assert qd.cfg is not None

    qd_init_same_arch()
    h1 = config_hasher.hash_device_caps()
    h2 = config_hasher.hash_device_caps()

    # Deterministic for a fixed device, and non-empty.
    assert h1 == h2
    assert h1

    # Mixes in exactly the fingerprint the native IR-keyed cache path folds into its own key, so the two caches agree
    # on device identity. The leading 'T' mirrors get_ir_keyed_cache_key (key must start with a letter).
    assert h1 == impl.get_runtime().prog.get_device_caps().hashed_key()
    assert h1.startswith("T")
