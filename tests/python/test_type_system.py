import quadrants as qd
from quadrants.lang import impl

from tests.helpers import test_utils


@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], debug=True)
def test_proper_typecheck():
    @qd.kernel
    def test():
        impl.call_internal("test_internal_func_args", 1.0, 2.0, 3)

    test()
