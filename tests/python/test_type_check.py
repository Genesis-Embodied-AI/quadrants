import numpy as np

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test()
def test_0d_ndarray():
    @qd.kernel
    def foo() -> qd.i32:
        a = np.array(3, dtype=np.int32)
        return a

    assert foo() == 3
