import quadrants as qd
from quadrants.lang import impl
from quadrants.lang._fast_caching import config_hasher

from tests.helpers import test_utils
from tests.helpers.runtime import qd_init_same_arch


@test_utils.test()
def test_config_hasher():
    assert qd.cfg is not None

    qd_init_same_arch()
    h_base = config_hasher.hash_compile_config()

    qd_init_same_arch()
    h_same = config_hasher.hash_compile_config()

    qd_init_same_arch(random_seed=123)
    h_diff = config_hasher.hash_compile_config()

    assert h_base == h_same
    assert h_base != h_diff


@test_utils.test()
def test_config_hasher_ignores_debug_and_runtime_only_keys():
    assert qd.cfg is not None

    qd_init_same_arch()
    h_base = config_hasher.hash_compile_config()

    # Only selects where IR dumps are written, and only when QD_DUMP_IR is set.
    qd.cfg.debug_dump_path = "/tmp/some-other-ir-dump-dir/"
    assert config_hasher.hash_compile_config() == h_base

    # Only sets a CUDA context limit at runtime.
    qd.cfg.cuda_stack_limit = 32768
    assert config_hasher.hash_compile_config() == h_base

    # A process-local queue handle, read live by the runtime. Two addresses, and no queue at all, all hash the same.
    qd.cfg.external_metal_command_queue = 0x1234
    assert config_hasher.hash_compile_config() == h_base
    qd.cfg.external_metal_command_queue = 0x5678
    assert config_hasher.hash_compile_config() == h_base
    qd.cfg.external_metal_command_queue = 0
    assert config_hasher.hash_compile_config() == h_base

    # A genuine compiler input still changes the hash, so the exclusions above are not masking everything.
    qd.cfg.fast_math = not qd.cfg.fast_math
    assert config_hasher.hash_compile_config() != h_base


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
    # on device identity. The leading 'T' mirrors get_hashed_ir_keyed_cache_key (key must start with a letter).
    assert h1 == impl.get_runtime().prog.get_device_caps().hashed_key()
    assert h1.startswith("T")


@test_utils.test(arch=qd.cpu)
def test_disk_cache_options_do_not_change_source_cache_signature() -> None:
    """Check that disk-persistence options and their deprecated aliases do not change the source-cache signature."""
    config = impl.get_runtime().prog.config()
    initial_signature = config_hasher.hash_compile_config()
    config.ir_keyed_disk_cache = not config.ir_keyed_disk_cache
    config.ir_keyed_disk_cache_file_path = "/tmp/other-qd-cache"
    config.ir_keyed_disk_cache_cleaning_policy = "fifo"
    config.ir_keyed_disk_cache_max_size_of_files = 123456
    config.ir_keyed_disk_cache_cleaning_factor = 0.5
    assert config_hasher.hash_compile_config() == initial_signature
    config.offline_cache = not config.offline_cache
    assert config.offline_cache == config.ir_keyed_disk_cache
    assert config_hasher.hash_compile_config() == initial_signature
