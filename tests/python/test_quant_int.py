import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(require=qd.extension.quant_basic)
def test_quant_int_implicit_cast():
    qi13 = qd.types.quant.int(13, True)
    x = qd.field(dtype=qi13)

    bitpack = qd.BitpackedFields(max_num_bits=32)
    bitpack.place(x)
    qd.root.place(bitpack)

    @qd.kernel
    def foo():
        x[()] = 10.3

    foo()
    assert x[()] == 10
