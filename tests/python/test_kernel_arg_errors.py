import platform

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(exclude=[qd.metal])
def test_pass_u64():
    if qd.lang.impl.current_cfg().arch == qd.vulkan and platform.system() == "Darwin":
        return

    @qd.kernel
    def foo(a: qd.u64):
        pass

    foo(2**64 - 1)
