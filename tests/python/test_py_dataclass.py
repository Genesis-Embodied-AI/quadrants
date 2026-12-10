import dataclasses
import gc
import os
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import pytest

import quadrants as qd
from quadrants.lang._kernel_types import KernelBatchedArgType
from quadrants.lang.impl import Kernel

from tests.helpers import test_utils


@pytest.fixture
def qd_type(use_ndarray: bool) -> Any:
    if use_ndarray:
        return qd.ndarray
    return qd.field


@pytest.fixture
def qd_annotation(use_ndarray: bool) -> Any:
    class QdTemplateBuilder:
        """
        Allows qd_annotation[qd.i32, 2] to be legal
        """

        def __getitem__(self, _):
            return qd.Template

    if use_ndarray:
        return qd.types.ndarray
    return QdTemplateBuilder()


@test_utils.test()
def test_ndarray_struct_kwargs():
    gc.collect()
    gc.collect()

    a = qd.ndarray(qd.i32, shape=(55,))
    b = qd.ndarray(qd.i32, shape=(57,))
    c = qd.ndarray(qd.i32, shape=(211,))
    d = qd.ndarray(qd.i32, shape=(223,))
    e = qd.ndarray(qd.i32, shape=(227,))

    @dataclass
    class MyStruct:
        a: qd.types.NDArray[qd.i32, 1]
        b: qd.types.NDArray[qd.i32, 1]
        c: qd.types.NDArray[qd.i32, 1]

    @qd.func
    def s4(a: qd.types.NDArray[qd.i32, 1], b: qd.types.NDArray[qd.i32, 1]) -> None:
        # note: no used py dataclass parameters
        a[1] += 888
        b[2] += 999

    @qd.func
    def s3(z3: qd.types.NDArray[qd.i32, 1], my_struct3: MyStruct, bar3: qd.types.NDArray[qd.i32, 1]) -> None:
        # used py dataclass variables:
        # __qd_my_struct3__qd_a
        # __qd_my_struct3__qd_b
        # __qd_my_struct3__qd_c
        z3[25] += 90
        my_struct3.a[47] += 42
        my_struct3.b[49] += 43
        my_struct3.c[43] += 44
        bar3[113] += 125
        s4(my_struct3.a, my_struct3.b)

    @qd.func
    def s2(z3: qd.types.NDArray[qd.i32, 1], my_struct3: MyStruct, bar3: qd.types.NDArray[qd.i32, 1]) -> None:
        # used py dataclass variables:
        # __qd_my_struct3__qd_a
        # __qd_my_struct3__qd_b
        # __qd_my_struct3__qd_c
        z3[24] += 89
        my_struct3.a[46] += 32
        my_struct3.b[48] += 33
        my_struct3.c[42] += 34
        bar3[112] += 125
        s3(z3=z3, my_struct3=my_struct3, bar3=bar3)

    @qd.func
    def s1(z2: qd.types.NDArray[qd.i32, 1], my_struct2: MyStruct, bar2: qd.types.NDArray[qd.i32, 1]) -> None:
        # used py dataclass variables:
        # __qd_my_struct2__qd_a
        # __qd_my_struct2__qd_b
        # __qd_my_struct2__qd_c
        z2[22] += 88
        my_struct2.a[45] += 22
        my_struct2.b[47] += 23
        my_struct2.c[41] += 24
        bar2[111] += 123
        s2(z3=z2, my_struct3=my_struct2, bar3=bar2)

    @qd.kernel
    def k1(z: qd.types.NDArray[qd.i32, 1], my_struct: MyStruct, bar: qd.types.NDArray[qd.i32, 1]) -> None:
        # used py dataclass variables:
        # __qd_my_struct__qd_a
        # __qd_my_struct__qd_b
        # __qd_my_struct__qd_c
        z[33] += 2
        my_struct.a[35] += 3
        my_struct.b[37] += 5
        my_struct.c[51] += 17
        bar[222] = 41
        s1(z2=z, my_struct2=my_struct, bar2=bar)

    my_struct = MyStruct(a=a, b=b, c=c)
    k1(z=d, my_struct=my_struct, bar=e)
    assert d[33] == 2
    assert a[35] == 3
    assert b[37] == 5
    assert c[51] == 17

    assert d[22] == 88
    assert a[45] == 22
    assert b[47] == 23
    assert c[41] == 24
    assert e[111] == 123

    assert d[24] == 89
    assert a[46] == 32
    assert b[48] == 33
    assert c[42] == 34
    assert e[112] == 125

    assert d[25] == 90
    assert a[47] == 42
    assert b[49] == 43
    assert c[43] == 44
    assert e[113] == 125

    assert a[1] == 888
    assert b[2] == 999


@test_utils.test()
@pytest.mark.parametrize("use_ndarray", [False, True])
def test_ndarray_struct(qd_type: Any, qd_annotation: Any) -> None:
    gc.collect()
    gc.collect()
    a = qd_type(qd.i32, shape=(55,))
    b = qd_type(qd.i32, shape=(57, 23))
    c = qd_type(qd.i32, shape=(211, 34, 25))
    d = qd_type(qd.i32, shape=(223,))
    e = qd_type(qd.i32, shape=(227,))

    @dataclass
    class MyStruct:
        a: qd_annotation[qd.i32, 1]
        b: qd_annotation[qd.i32, 2]
        c: qd_annotation[qd.i32, 3]

    @qd.func
    def s3(z3: qd_annotation[qd.i32, 1], my_struct3: MyStruct, bar3: qd_annotation[qd.i32, 1]) -> None:
        # stores
        z3[25] += 90
        my_struct3.a[47] += 42
        my_struct3.b[49, 0] += 43
        my_struct3.c[43, 0, 0] += 44
        bar3[113] += 125

        # loads
        bar3[16] = z3[1]
        my_struct3.a[17] = z3[1]
        my_struct3.b[18, 0] = my_struct3.a[3]
        my_struct3.c[19, 0, 0] = my_struct3.b[18, 0]
        z3[20] = my_struct3.c[5, 0, 0]

    @qd.func
    def s2(z3: qd_annotation[qd.i32, 1], my_struct3: MyStruct, bar3: qd_annotation[qd.i32, 1]) -> None:
        # stores
        z3[24] += 89
        my_struct3.a[46] += 32
        my_struct3.b[48, 0] += 33
        my_struct3.c[42, 0, 0] += 34
        bar3[112] += 125
        s3(z3, my_struct3, bar3)

    @qd.func
    def s1(z2: qd_annotation[qd.i32, 1], my_struct2: MyStruct, bar2: qd_annotation[qd.i32, 1]) -> None:
        # stores
        z2[22] += 88
        my_struct2.a[45] += 22
        my_struct2.b[47, 0] += 23
        my_struct2.c[41, 0, 0] += 24
        bar2[111] += 123
        s2(z2, my_struct2, bar2)

    @qd.kernel
    def k1(z: qd_annotation[qd.i32, 1], my_struct: MyStruct, bar: qd_annotation[qd.i32, 1]) -> None:
        # stores
        z[33] += 2
        my_struct.a[35] += 3
        my_struct.b[37, 0] += 5
        my_struct.c[51, 0, 0] += 17
        bar[222] = 41

        # loads
        bar[6] = z[1]
        my_struct.a[7] = z[1]
        my_struct.b[8, 0] = my_struct.a[3]
        my_struct.c[9, 0, 0] = my_struct.b[8, 0]
        z[10] = my_struct.c[5, 0, 0]
        s1(z, my_struct, bar)

    d[1] = 11
    a[3] = 12
    b[2, 0] = 13
    c[5, 0, 0] = 14
    e[4] = 15

    my_struct = MyStruct(a=a, b=b, c=c)
    k1(d, my_struct, e)
    # store tests k1
    assert d[33] == 2
    assert a[35] == 3
    assert b[37, 0] == 5
    assert c[51, 0, 0] == 17

    # from load tests, k1
    assert e[6] == 11
    assert a[7] == 11
    assert b[8, 0] == 12
    assert c[9, 0, 0] == 12
    assert d[10] == 14

    assert d[22] == 88
    assert a[45] == 22
    assert b[47, 0] == 23
    assert c[41, 0, 0] == 24
    assert e[111] == 123

    assert d[24] == 89
    assert a[46] == 32
    assert b[48, 0] == 33
    assert c[42, 0, 0] == 34
    assert e[112] == 125

    # s3 stores
    assert d[25] == 90
    assert a[47] == 42
    assert b[49, 0] == 43
    assert c[43, 0, 0] == 44
    assert e[113] == 125

    # s3 loads
    assert e[16] == 11
    assert a[17] == 11
    assert b[18, 0] == 12
    assert c[19, 0, 0] == 12
    assert d[20] == 14


@test_utils.test()
def test_ndarray_struct_diverse_params():
    gc.collect()
    gc.collect()

    a = qd.ndarray(qd.i32, shape=(55,))
    b = qd.ndarray(qd.i32, shape=(57,))
    c = qd.ndarray(qd.i32, shape=(211,))
    z_param = qd.ndarray(qd.i32, shape=(223,))
    bar_param = qd.ndarray(qd.i32, shape=(227,))

    field1 = qd.field(qd.i32, shape=(300,))

    @dataclass
    class MyStructAB:
        a: qd.types.NDArray[qd.i32, 1]
        b: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class MyStructC:
        c: qd.types.NDArray[qd.i32, 1]

    @qd.func
    def s2(
        my_struct_ab3: MyStructAB,
        z3: qd.types.NDArray[qd.i32, 1],
        fieldparam1_3: qd.Template,
        my_struct_c3: MyStructC,
        bar3: qd.types.NDArray[qd.i32, 1],
    ) -> None:
        # stores
        z3[24] += 89
        my_struct_ab3.a[46] += 32
        my_struct_ab3.b[48] += 33
        my_struct_c3.c[42] += 34
        bar3[112] += 125
        fieldparam1_3[4] = 69

    @qd.func
    def s1(
        z2: qd.types.NDArray[qd.i32, 1],
        my_struct_c2: MyStructC,
        my_struct_ab2: MyStructAB,
        fieldparam1_2: qd.Template,
        bar2: qd.types.NDArray[qd.i32, 1],
    ) -> None:
        # stores
        z2[22] += 88
        my_struct_ab2.a[45] += 22
        my_struct_ab2.b[47] += 23
        my_struct_c2.c[41] += 24
        bar2[111] += 123
        fieldparam1_2[3] = 68

        s2(my_struct_ab2, z2, fieldparam1_2, my_struct_c2, bar2)

    @qd.kernel
    def k1(
        z: qd.types.NDArray[qd.i32, 1],
        my_struct_ab: MyStructAB,
        bar: qd.types.NDArray[qd.i32, 1],
        my_struct_c: MyStructC,
        fieldparam1: qd.Template,
    ) -> None:
        # stores
        z[33] += 2
        my_struct_ab.a[35] += 3
        my_struct_ab.b[37] += 5
        my_struct_c.c[51] += 17
        bar[222] = 41
        fieldparam1[2] = 67

        # loads
        bar[6] = z[1]
        my_struct_ab.a[7] = z[1]
        my_struct_ab.b[8] = my_struct_ab.a[3]
        my_struct_c.c[9] = my_struct_ab.b[8]
        z[10] = my_struct_c.c[5]
        bar[7] = fieldparam1[3]

        s1(z, my_struct_c, my_struct_ab, fieldparam1, bar)

    z_param[1] = 11
    a[3] = 12
    b[2] = 13
    c[5] = 14
    bar_param[4] = 15
    field1[3] = 16

    my_struct_ab_param = MyStructAB(a=a, b=b)
    my_struct_c_param = MyStructC(c=c)
    k1(z_param, my_struct_ab_param, bar_param, my_struct_c_param, field1)
    # store tests k1
    assert z_param[33] == 2
    assert a[35] == 3
    assert b[37] == 5
    assert c[51] == 17
    assert bar_param[222] == 41
    assert field1[2] == 67

    # from load tests, k1
    assert bar_param[6] == 11
    assert a[7] == 11
    assert b[8] == 12
    assert c[9] == 12
    assert z_param[10] == 14
    assert bar_param[7] == 16

    # s1
    assert z_param[22] == 88
    assert a[45] == 22
    assert b[47] == 23
    assert c[41] == 24
    assert bar_param[111] == 123
    assert field1[3] == 68

    # s2
    assert z_param[24] == 89
    assert a[46] == 32
    assert b[48] == 33
    assert c[42] == 34
    assert bar_param[112] == 125
    assert field1[4] == 69


@test_utils.test()
@pytest.mark.parametrize("use_ndarray", [False, True])
def test_ndarray_struct_primitives(qd_type: Any, qd_annotation: Any) -> None:
    gc.collect()
    gc.collect()

    a = qd_type(qd.i32, shape=(55,))
    b = qd_type(qd.i32, shape=(57,))
    c = qd_type(qd.i32, shape=(211,))
    z_param = qd_type(qd.i32, shape=(223,))
    bar_param = qd_type(qd.i32, shape=(227,))

    @dataclass
    class MyStructAB:
        p3: qd.i32
        a: qd_annotation[qd.i32, 1]
        p1: qd.i32
        p2: qd.i32

    @dataclass
    class MyStructC:
        c: qd_annotation[qd.i32, 1]

    @qd.kernel
    def k1(
        z: qd_annotation[qd.i32, 1], my_struct_ab: MyStructAB, bar: qd_annotation[qd.i32, 1], my_struct_c: MyStructC
    ) -> None:
        my_struct_ab.a[36] += my_struct_ab.p1
        my_struct_ab.a[37] += my_struct_ab.p2
        my_struct_ab.a[38] += my_struct_ab.p3

    my_struct_ab_param = MyStructAB(a=a, p1=119, p2=123, p3=345)
    my_struct_c_param = MyStructC(c=c)
    k1(z_param, my_struct_ab_param, bar_param, my_struct_c_param)
    assert a[36] == 119
    assert a[37] == 123
    assert a[38] == 345


@test_utils.test()
def test_ndarray_struct_nested_ndarray():
    a = qd.ndarray(qd.i32, shape=(101,))
    b = qd.ndarray(qd.i32, shape=(57,))
    c = qd.ndarray(qd.i32, shape=(211,))
    d = qd.ndarray(qd.i32, shape=(211,))
    e = qd.ndarray(qd.i32, shape=(251,))
    f = qd.ndarray(qd.i32, shape=(251,))

    @dataclass
    class MyStructEF:
        e: qd.types.NDArray[qd.i32, 1]
        f: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class MyStructCD:
        c: qd.types.NDArray[qd.i32, 1]
        d: qd.types.NDArray[qd.i32, 1]
        struct_ef: MyStructEF

    @dataclass
    class MyStructAB:
        a: qd.types.NDArray[qd.i32, 1]
        b: qd.types.NDArray[qd.i32, 1]
        struct_cd: MyStructCD

    @qd.func
    def f3(my_struct_ab3: MyStructAB) -> None:
        my_struct_ab3.a[47] += 23
        my_struct_ab3.b[42] += 25
        my_struct_ab3.struct_cd.c[51] += 33
        my_struct_ab3.struct_cd.d[57] += 43
        my_struct_ab3.struct_cd.struct_ef.e[52] += 34
        my_struct_ab3.struct_cd.struct_ef.f[58] += 44

        my_struct_ab3.a[50] = my_struct_ab3.a.shape[0]
        my_struct_ab3.a[51] = my_struct_ab3.struct_cd.c.shape[0]
        my_struct_ab3.a[52] = my_struct_ab3.struct_cd.struct_ef.e.shape[0]

    @qd.func
    def f2(my_struct_ab2: MyStructAB) -> None:
        my_struct_ab2.a[27] += 13
        my_struct_ab2.b[22] += 15
        my_struct_ab2.struct_cd.c[31] += 23
        my_struct_ab2.struct_cd.d[37] += 33
        my_struct_ab2.struct_cd.struct_ef.e[32] += 24
        my_struct_ab2.struct_cd.struct_ef.f[38] += 34
        f3(my_struct_ab2)
        my_struct_ab2.a[60] = my_struct_ab2.a.shape[0]
        my_struct_ab2.a[61] = my_struct_ab2.struct_cd.c.shape[0]
        my_struct_ab2.a[62] = my_struct_ab2.struct_cd.struct_ef.e.shape[0]

    @qd.kernel
    def k1(my_struct_ab: MyStructAB) -> None:
        my_struct_ab.a[7] += 3
        my_struct_ab.b[2] += 5
        my_struct_ab.struct_cd.c[11] += 13
        my_struct_ab.struct_cd.d[17] += 23
        my_struct_ab.struct_cd.struct_ef.e[12] += 14
        my_struct_ab.struct_cd.struct_ef.f[18] += 24
        f2(my_struct_ab)
        my_struct_ab.a[70] = my_struct_ab.a.shape[0]
        my_struct_ab.a[71] = my_struct_ab.struct_cd.c.shape[0]
        my_struct_ab.a[72] = my_struct_ab.struct_cd.struct_ef.e.shape[0]

    my_struct_ef_param = MyStructEF(e=e, f=f)
    my_struct_cd_param = MyStructCD(c=c, d=d, struct_ef=my_struct_ef_param)
    my_struct_ab_param = MyStructAB(a=a, b=b, struct_cd=my_struct_cd_param)
    k1(my_struct_ab_param)

    assert a[7] == 3
    assert b[2] == 5
    assert c[11] == 13
    assert d[17] == 23
    assert e[12] == 14
    assert f[18] == 24

    assert a[27] == 13
    assert b[22] == 15
    assert c[31] == 23
    assert d[37] == 33
    assert e[32] == 24
    assert f[38] == 34

    assert a[47] == 23
    assert b[42] == 25
    assert c[51] == 33
    assert d[57] == 43
    assert e[52] == 34
    assert f[58] == 44

    # shapes
    assert a[50] == 101
    assert a[51] == 211
    assert a[52] == 251

    assert a[60] == 101
    assert a[61] == 211
    assert a[62] == 251

    assert a[70] == 101
    assert a[71] == 211
    assert a[72] == 251


@test_utils.test()
def test_field_struct_nested_field() -> None:
    a = qd.field(qd.i32, shape=(55,))
    b = qd.field(qd.i32, shape=(57,))
    c = qd.field(qd.i32, shape=(211,))
    d = qd.field(qd.i32, shape=(211,))
    e = qd.field(qd.i32, shape=(251,))
    f = qd.field(qd.i32, shape=(251,))

    @dataclass
    class MyStructEF:
        e: qd.Template
        f: qd.Template

    @dataclass
    class MyStructCD:
        c: qd.Template
        d: qd.Template
        struct_ef: MyStructEF

    @dataclass
    class MyStructAB:
        a: qd.Template
        b: qd.Template
        struct_cd: MyStructCD

    @qd.func
    def f3(my_struct_ab3: MyStructAB) -> None:
        my_struct_ab3.a[47] += 23
        my_struct_ab3.b[42] += 25
        my_struct_ab3.struct_cd.c[51] += 33
        my_struct_ab3.struct_cd.d[57] += 43
        my_struct_ab3.struct_cd.struct_ef.e[52] += 34
        my_struct_ab3.struct_cd.struct_ef.f[58] += 44
        my_struct_ab3.a[50] = my_struct_ab3.a.shape[0]
        my_struct_ab3.a[51] = my_struct_ab3.struct_cd.c.shape[0]
        my_struct_ab3.a[52] = my_struct_ab3.struct_cd.struct_ef.e.shape[0]

    @qd.func
    def f2(my_struct_ab2: MyStructAB) -> None:
        my_struct_ab2.a[27] += 13
        my_struct_ab2.b[22] += 15
        my_struct_ab2.struct_cd.c[31] += 23
        my_struct_ab2.struct_cd.d[37] += 33
        my_struct_ab2.struct_cd.struct_ef.e[32] += 24
        my_struct_ab2.struct_cd.struct_ef.f[38] += 34
        f3(my_struct_ab2)
        my_struct_ab2.a[60] = my_struct_ab2.a.shape[0]
        my_struct_ab2.a[61] = my_struct_ab2.struct_cd.c.shape[0]
        my_struct_ab2.a[62] = my_struct_ab2.struct_cd.struct_ef.e.shape[0]

    @qd.kernel
    def k1(my_struct_ab: MyStructAB) -> None:
        my_struct_ab.a[7] += 3
        my_struct_ab.b[2] += 5
        my_struct_ab.struct_cd.c[11] += 13
        my_struct_ab.struct_cd.d[17] += 23
        my_struct_ab.struct_cd.struct_ef.e[12] += 14
        my_struct_ab.struct_cd.struct_ef.f[18] += 24
        f2(my_struct_ab)
        my_struct_ab.a[70] = my_struct_ab.a.shape[0]
        my_struct_ab.a[71] = my_struct_ab.struct_cd.c.shape[0]
        my_struct_ab.a[72] = my_struct_ab.struct_cd.struct_ef.e.shape[0]

    my_struct_ef_param = MyStructEF(e=e, f=f)
    my_struct_cd_param = MyStructCD(c=c, d=d, struct_ef=my_struct_ef_param)
    my_struct_ab_param = MyStructAB(a=a, b=b, struct_cd=my_struct_cd_param)
    k1(my_struct_ab_param)

    assert a[7] == 3
    assert b[2] == 5
    assert c[11] == 13
    assert d[17] == 23
    assert e[12] == 14
    assert f[18] == 24

    assert a[27] == 13
    assert b[22] == 15
    assert c[31] == 23
    assert d[37] == 33
    assert e[32] == 24
    assert f[38] == 34

    assert a[47] == 23
    assert b[42] == 25
    assert c[51] == 33
    assert d[57] == 43
    assert e[52] == 34
    assert f[58] == 44

    # shapes
    assert a[50] == 55
    assert a[51] == 211
    assert a[52] == 251

    assert a[60] == 55
    assert a[61] == 211
    assert a[62] == 251

    assert a[70] == 55
    assert a[71] == 211
    assert a[72] == 251


@test_utils.test()
def test_field_struct_nested_field_kwargs() -> None:
    a = qd.field(qd.i32, shape=(55,))
    b = qd.field(qd.i32, shape=(57,))
    c = qd.field(qd.i32, shape=(211,))
    d = qd.field(qd.i32, shape=(211,))
    e = qd.field(qd.i32, shape=(251,))
    f = qd.field(qd.i32, shape=(251,))

    @dataclass
    class MyStructEF:
        e: qd.Template
        f: qd.Template

    @dataclass
    class MyStructCD:
        c: qd.Template
        d: qd.Template
        struct_ef: MyStructEF

    @dataclass
    class MyStructAB:
        a: qd.Template
        b: qd.Template
        struct_cd: MyStructCD

    @qd.func
    def f3(my_struct_ab3: MyStructAB) -> None:
        my_struct_ab3.a[47] += 23
        my_struct_ab3.b[42] += 25
        my_struct_ab3.struct_cd.c[51] += 33
        my_struct_ab3.struct_cd.d[57] += 43
        my_struct_ab3.struct_cd.struct_ef.e[52] += 34
        my_struct_ab3.struct_cd.struct_ef.f[58] += 44
        my_struct_ab3.a[50] = my_struct_ab3.a.shape[0]
        my_struct_ab3.a[51] = my_struct_ab3.struct_cd.c.shape[0]
        my_struct_ab3.a[52] = my_struct_ab3.struct_cd.struct_ef.e.shape[0]

    @qd.func
    def f2(my_struct_ab2: MyStructAB) -> None:
        my_struct_ab2.a[27] += 13
        my_struct_ab2.b[22] += 15
        my_struct_ab2.struct_cd.c[31] += 23
        my_struct_ab2.struct_cd.d[37] += 33
        my_struct_ab2.struct_cd.struct_ef.e[32] += 24
        my_struct_ab2.struct_cd.struct_ef.f[38] += 34
        f3(my_struct_ab3=my_struct_ab2)
        my_struct_ab2.a[60] = my_struct_ab2.a.shape[0]
        my_struct_ab2.a[61] = my_struct_ab2.struct_cd.c.shape[0]
        my_struct_ab2.a[62] = my_struct_ab2.struct_cd.struct_ef.e.shape[0]

    @qd.kernel
    def k1(my_struct_ab: MyStructAB) -> None:
        my_struct_ab.a[7] += 3
        my_struct_ab.b[2] += 5
        my_struct_ab.struct_cd.c[11] += 13
        my_struct_ab.struct_cd.d[17] += 23
        my_struct_ab.struct_cd.struct_ef.e[12] += 14
        my_struct_ab.struct_cd.struct_ef.f[18] += 24
        f2(my_struct_ab2=my_struct_ab)
        my_struct_ab.a[70] = my_struct_ab.a.shape[0]
        my_struct_ab.a[71] = my_struct_ab.struct_cd.c.shape[0]
        my_struct_ab.a[72] = my_struct_ab.struct_cd.struct_ef.e.shape[0]

    my_struct_ef_param = MyStructEF(e=e, f=f)
    my_struct_cd_param = MyStructCD(c=c, d=d, struct_ef=my_struct_ef_param)
    my_struct_ab_param = MyStructAB(a=a, b=b, struct_cd=my_struct_cd_param)
    k1(my_struct_ab=my_struct_ab_param)

    assert a[7] == 3
    assert b[2] == 5
    assert c[11] == 13
    assert d[17] == 23
    assert e[12] == 14
    assert f[18] == 24

    assert a[27] == 13
    assert b[22] == 15
    assert c[31] == 23
    assert d[37] == 33
    assert e[32] == 24
    assert f[38] == 34

    assert a[47] == 23
    assert b[42] == 25
    assert c[51] == 33
    assert d[57] == 43
    assert e[52] == 34
    assert f[58] == 44

    # shapes
    assert a[50] == 55
    assert a[51] == 211
    assert a[52] == 251

    assert a[60] == 55
    assert a[61] == 211
    assert a[62] == 251

    assert a[70] == 55
    assert a[71] == 211
    assert a[72] == 251


@test_utils.test()
def test_ndarray_struct_multiple_child_structs_ndarray():
    a = qd.ndarray(qd.i32, shape=(55,))
    b = qd.ndarray(qd.i32, shape=(57,))
    c = qd.ndarray(qd.i32, shape=(211,))
    d = qd.ndarray(qd.i32, shape=(211,))
    e = qd.ndarray(qd.i32, shape=(251,))
    f = qd.ndarray(qd.i32, shape=(251,))

    d11 = qd.ndarray(qd.i32, shape=(251,))
    d12 = qd.ndarray(qd.i32, shape=(251,))
    d21 = qd.ndarray(qd.i32, shape=(251,))
    d22 = qd.ndarray(qd.i32, shape=(251,))
    d31 = qd.ndarray(qd.i32, shape=(251,))
    d32 = qd.ndarray(qd.i32, shape=(251,))

    @dataclass
    class D1:
        d11: qd.types.NDArray[qd.i32, 1]
        d12: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class D2:
        d21: qd.types.NDArray[qd.i32, 1]
        d22: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class D3:
        d31: qd.types.NDArray[qd.i32, 1]
        d32: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class C1:
        a: qd.types.NDArray[qd.i32, 1]
        d1: D1
        d2: D2
        d3: D3
        b: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class C2:
        c: qd.types.NDArray[qd.i32, 1]
        d: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class C3:
        e: qd.types.NDArray[qd.i32, 1]
        f: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class P1:
        c1: C1
        c2: C2
        c3: C3

    @qd.kernel
    def k1(p1: P1) -> None:
        p1.c1.a[0] = 22
        p1.c1.b[0] = 33
        p1.c2.c[0] = 44
        p1.c2.d[0] = 55
        p1.c3.e[0] = 66
        p1.c3.f[0] = 77

    d1 = D1(d11=d11, d12=d12)
    d2 = D2(d21=d21, d22=d22)
    d3 = D3(d31=d31, d32=d32)
    c1 = C1(a=a, b=b, d1=d1, d2=d2, d3=d3)
    c2 = C2(c=c, d=d)
    c3 = C3(e=e, f=f)
    p1 = P1(c1=c1, c2=c2, c3=c3)
    k1(p1)
    assert a[0] == 22
    assert b[0] == 33
    assert c[0] == 44
    assert d[0] == 55
    assert e[0] == 66
    assert f[0] == 77


@test_utils.test()
def test_ndarray_struct_multiple_child_structs_field():
    a = qd.field(qd.i32, shape=(55,))
    b = qd.field(qd.i32, shape=(57,))
    c = qd.field(qd.i32, shape=(211,))
    d = qd.field(qd.i32, shape=(211,))
    e = qd.field(qd.i32, shape=(251,))
    f = qd.field(qd.i32, shape=(251,))

    @dataclass
    class C1:
        a: qd.Template
        b: qd.Template

    @dataclass
    class C2:
        c: qd.Template
        d: qd.Template

    @dataclass
    class C3:
        e: qd.Template
        f: qd.Template

    @dataclass
    class P1:
        c1: C1
        c2: C2
        c3: C3

    @qd.kernel
    def k1(p1: P1) -> None:
        p1.c1.a[0] = 22
        p1.c1.b[0] = 33
        p1.c2.c[0] = 44
        p1.c2.d[0] = 55
        p1.c3.e[0] = 66
        p1.c3.f[0] = 77

    c1 = C1(a=a, b=b)
    c2 = C2(c=c, d=d)
    c3 = C3(e=e, f=f)
    p1 = P1(c1=c1, c2=c2, c3=c3)
    k1(p1)
    assert a[0] == 22
    assert b[0] == 33
    assert c[0] == 44
    assert d[0] == 55
    assert e[0] == 66
    assert f[0] == 77


# --- Sub-struct passing: f(s.child) where the child is itself a dataclass ---


class _TemplateBuilder:
    """Makes ``qd.Template`` subscriptable so ``_TemplateBuilder()[qd.i32, 1]`` returns ``qd.Template`` (matching the
    shape of ``qd.types.ndarray[qd.i32, 1]``). Lets a single test body work for both NDArray-annotated and
    Template-annotated leaves."""

    def __getitem__(self, _):
        return qd.Template


# (leaf-value factory, leaf-annotation builder). NDArray and qd.Tensor share the same annotation form (qd.Tensor
# wrappers are unwrapped to bare impls at arg-binding time, so the annotation stays NDArray).
_SUBSTRUCT_LEAF_KINDS = [
    pytest.param(qd.ndarray, qd.types.ndarray, id="ndarray"),
    pytest.param(qd.field, _TemplateBuilder(), id="field"),
    pytest.param(
        lambda dtype, shape: qd.tensor(dtype, shape=shape, backend=qd.Backend.NDARRAY), qd.types.ndarray, id="tensor"
    ),
]


@test_utils.test()
@pytest.mark.parametrize("qd_make,qd_anno", _SUBSTRUCT_LEAF_KINDS)
def test_substruct_passed_to_func(qd_make: Any, qd_anno: Any, request) -> None:
    """``f(s.struct_cd)`` where the kernel arg is a nested dataclass and the callee is typed with the child dataclass.
    Mirrors test_ndarray_struct_nested_ndarray but passes the sub-struct (not the whole struct) into the inner func.
    Parametrized across the three supported leaf kinds (raw ndarray, field/template, qd.Tensor wrapper).
    Every dataclass also carries one ``extra`` leaf that no kernel/func ever reads, so pruning is checked end-to-end
    via ``kernel_args_count_by_type``."""
    a = qd_make(qd.i32, shape=(101,))
    b = qd_make(qd.i32, shape=(57,))
    c = qd_make(qd.i32, shape=(211,))
    d = qd_make(qd.i32, shape=(211,))
    e = qd_make(qd.i32, shape=(251,))
    f = qd_make(qd.i32, shape=(251,))
    extra_ab = qd_make(qd.i32, shape=(8,))
    extra_cd = qd_make(qd.i32, shape=(8,))
    extra_ef = qd_make(qd.i32, shape=(8,))

    @dataclass
    class MyStructEF:
        e: qd_anno[qd.i32, 1]
        f: qd_anno[qd.i32, 1]
        extra: qd_anno[qd.i32, 1]

    @dataclass
    class MyStructCD:
        c: qd_anno[qd.i32, 1]
        d: qd_anno[qd.i32, 1]
        extra: qd_anno[qd.i32, 1]
        struct_ef: MyStructEF

    @dataclass
    class MyStructAB:
        a: qd_anno[qd.i32, 1]
        b: qd_anno[qd.i32, 1]
        extra: qd_anno[qd.i32, 1]
        struct_cd: MyStructCD

    @qd.func
    def fef(struct_ef: MyStructEF) -> None:
        struct_ef.e[12] += 14
        struct_ef.f[18] += 24

    @qd.func
    def fcd(struct_cd: MyStructCD) -> None:
        struct_cd.c[11] += 13
        struct_cd.d[17] += 23
        fef(struct_cd.struct_ef)

    @qd.kernel
    def k1(my_struct_ab: MyStructAB) -> None:
        my_struct_ab.a[7] += 3
        my_struct_ab.b[2] += 5
        fcd(my_struct_ab.struct_cd)
        fef(my_struct_ab.struct_cd.struct_ef)

    s = MyStructAB(
        a=a,
        b=b,
        extra=extra_ab,
        struct_cd=MyStructCD(c=c, d=d, extra=extra_cd, struct_ef=MyStructEF(e=e, f=f, extra=extra_ef)),
    )
    k1(s)

    assert a[7] == 3
    assert b[2] == 5
    assert c[11] == 13
    assert d[17] == 23
    assert e[12] == 28
    assert f[18] == 48

    # The three ``extra`` leaves must be pruned. ndarray/tensor leaves show up in QD_ARRAY; field leaves are template
    # globals and never appear as kernel args at all (QD_ARRAY == 0 across the board).
    leaf_kind = request.node.callspec.id.split("-")[0]
    expected_qd_arrays = 6 if leaf_kind in ("ndarray", "tensor") else 0
    k1_primal: Kernel = k1._primal
    assert k1_primal.launch_stats.kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == expected_qd_arrays


@test_utils.test()
def test_substruct_passed_to_func_kwargs() -> None:
    """``f(child=s.struct_cd)`` — kwargs at the sub-struct call site. ``a``, ``extra_ab``, ``extra_cd`` are all
    unread and must be pruned out of the compiled kernel arg list."""
    c = qd.ndarray(qd.i32, shape=(8,))
    d = qd.ndarray(qd.i32, shape=(8,))

    @dataclass
    class CD:
        c: qd.types.NDArray[qd.i32, 1]
        d: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class AB:
        a: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]
        cd: CD

    @qd.func
    def fcd(cd: CD) -> None:
        cd.c[0] += 7
        cd.d[0] += 9

    @qd.kernel
    def k(s: AB) -> None:
        fcd(cd=s.cd)

    a = qd.ndarray(qd.i32, shape=(8,))
    extra_ab = qd.ndarray(qd.i32, shape=(8,))
    extra_cd = qd.ndarray(qd.i32, shape=(8,))
    k(AB(a=a, extra=extra_ab, cd=CD(c=c, d=d, extra=extra_cd)))

    assert c[0] == 7
    assert d[0] == 9
    k_primal: Kernel = k._primal
    assert k_primal.launch_stats.kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@test_utils.test()
def test_substruct_pruning() -> None:
    """When the callee uses only one of the sub-struct's leaves, the unused leaves must be pruned from the kernel's
    compiled argument list. Exercises pruning across the sub-struct boundary."""
    c = qd.ndarray(qd.i32, shape=(8,))
    d = qd.ndarray(qd.i32, shape=(8,))
    a = qd.ndarray(qd.i32, shape=(8,))

    @dataclass
    class CD:
        c: qd.types.NDArray[qd.i32, 1]
        d: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class AB:
        a: qd.types.NDArray[qd.i32, 1]
        cd: CD

    @qd.func
    def fcd(cd: CD) -> None:
        cd.c[0] += 5

    @qd.kernel
    def k(s: AB) -> None:
        fcd(s.cd)

    k(AB(a=a, cd=CD(c=c, d=d)))

    assert c[0] == 5
    assert d[0] == 0
    assert a[0] == 0

    k_primal: Kernel = k._primal
    kernel_args_count_by_type = k_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 1


@test_utils.test()
def test_substruct_inside_func() -> None:
    """The sub-struct call site is inside a ``qd.func`` body (not directly in the kernel).
    Exercises ``_transform_as_func``'s intermediate sentinel binding. ``a``, ``extra_a``, ``extra_c`` are all unread
    and must be pruned out of the compiled kernel arg list (only ``c`` survives)."""
    c = qd.ndarray(qd.i32, shape=(8,))

    @dataclass
    class C:
        c: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class A:
        a: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]
        child: C

    @qd.func
    def f2(child: C) -> None:
        child.c[0] += 11

    @qd.func
    def f1(s: A) -> None:
        f2(s.child)

    @qd.kernel
    def k(s: A) -> None:
        f1(s)

    a = qd.ndarray(qd.i32, shape=(8,))
    extra_a = qd.ndarray(qd.i32, shape=(8,))
    extra_c = qd.ndarray(qd.i32, shape=(8,))
    k(A(a=a, extra=extra_a, child=C(c=c, extra=extra_c)))

    assert c[0] == 11
    k_primal: Kernel = k._primal
    assert k_primal.launch_stats.kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 1


@test_utils.test()
def test_substruct_scalar_leaf() -> None:
    """Check that a kernel reads nested dataclass scalars and omits an unused ndarray member from its array parameters."""
    out = qd.ndarray(qd.i32, shape=(8,))
    extra_ab = qd.ndarray(qd.i32, shape=(8,))

    @dataclass
    class CD:
        c: int
        d: int

    @dataclass
    class AB:
        out: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]
        cd: CD

    @qd.func
    def add_pair(cd: CD, out: qd.types.NDArray[qd.i32, 1]) -> None:
        out[0] = cd.c + cd.d

    @qd.kernel
    def k(s: AB) -> None:
        add_pair(s.cd, s.out)

    k(AB(out=out, extra=extra_ab, cd=CD(c=3, d=4)))

    assert out[0] == 7
    k_primal: Kernel = k._primal
    assert k_primal.launch_stats.kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 1


@test_utils.test()
def test_substruct_deep_nesting() -> None:
    """Three levels of dataclass nesting (L0 -> L1 -> L2 -> L3) combined with a three-level func-call chain
    (kernel -> touch_l1 -> touch_l2 -> touch_l3). Each layer writes its own leaf and forwards its inner sub-struct to
    the next callee. The kernel also exercises a direct 3-deep attribute access ``s.inner.inner.inner`` to make sure
    multi-level call-site flattening works straight from the kernel body, not just via intermediate funcs.
    Every level also carries an unused ``extra`` leaf to confirm pruning works at every depth — only the 4 ``leaf``
    fields must survive in the compiled kernel arg list."""
    n0 = qd.ndarray(qd.i32, shape=(4,))
    n1 = qd.ndarray(qd.i32, shape=(4,))
    n2 = qd.ndarray(qd.i32, shape=(4,))
    n3 = qd.ndarray(qd.i32, shape=(4,))
    x0 = qd.ndarray(qd.i32, shape=(4,))
    x1 = qd.ndarray(qd.i32, shape=(4,))
    x2 = qd.ndarray(qd.i32, shape=(4,))
    x3 = qd.ndarray(qd.i32, shape=(4,))

    @dataclass
    class L3:
        leaf: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class L2:
        leaf: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]
        inner: L3

    @dataclass
    class L1:
        leaf: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]
        inner: L2

    @dataclass
    class L0:
        leaf: qd.types.NDArray[qd.i32, 1]
        extra: qd.types.NDArray[qd.i32, 1]
        inner: L1

    @qd.func
    def touch_l3(s: L3) -> None:
        s.leaf[0] += 1

    @qd.func
    def touch_l2(s: L2) -> None:
        s.leaf[0] += 10
        touch_l3(s.inner)

    @qd.func
    def touch_l1(s: L1) -> None:
        s.leaf[0] += 100
        touch_l2(s.inner)

    @qd.kernel
    def k(s: L0) -> None:
        s.leaf[0] += 1000
        touch_l1(s.inner)
        touch_l3(s.inner.inner.inner)

    s = L0(leaf=n0, extra=x0, inner=L1(leaf=n1, extra=x1, inner=L2(leaf=n2, extra=x2, inner=L3(leaf=n3, extra=x3))))
    k(s)

    assert n0[0] == 1000
    assert n1[0] == 100
    assert n2[0] == 10
    assert n3[0] == 1 + 1
    k_primal: Kernel = k._primal
    assert k_primal.launch_stats.kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@pytest.mark.parametrize("use_slots", [False, True])
@test_utils.test()
def test_kernel_specialization_mapper_cache(use_slots, monkeypatch):
    # Mock '_build_argument_mem_spec_sig' to track the number of (recursive) calls
    counter = 0
    _build_argument_mem_spec_sig_orig = qd.lang._kernel_specialization_mapper_hotpath._build_argument_mem_spec_sig

    def _build_argument_mem_spec_sig(*args, **kwargs):
        nonlocal counter
        counter += 1
        return _build_argument_mem_spec_sig_orig(*args, **kwargs)

    monkeypatch.setattr(
        "quadrants.lang._kernel_specialization_mapper_hotpath._build_argument_mem_spec_sig",
        _build_argument_mem_spec_sig,
    )

    @dataclass(frozen=True, slots=use_slots)
    class MyStruct:
        value: qd.types.ndarray()
        placeholder: qd.i32

    @qd.kernel
    def my_kernel(my_struct_1d: MyStruct, my_struct_2d: MyStruct) -> None:
        for i in qd.ndrange(my_struct_1d.value.shape[0]):
            my_struct_1d.value[i] += 1
        for i, j in qd.ndrange(my_struct_2d.value.shape[0], my_struct_2d.value.shape[1]):
            my_struct_2d.value[i, j] += 1

    num_fields = len(fields(MyStruct))
    value = qd.ndarray(qd.i32, shape=(1,))
    value.fill(0)
    placeholder = 0
    my_struct_1d = MyStruct(value=value, placeholder=placeholder)
    value = qd.ndarray(qd.f32, shape=(1, 2))
    value.fill(0.0)
    my_struct_2d = MyStruct(value=value, placeholder=placeholder)

    my_kernel(my_struct_1d, my_struct_2d)
    assert counter == 2 * num_fields
    assert my_struct_1d.value[0] == 1
    assert my_struct_2d.value[0, 0] == 1.0
    assert my_struct_2d.value[0, 1] == 1.0

    counter = 0
    my_kernel(my_struct_1d, my_struct_2d)
    if use_slots:
        # template mapper caching mechanism is disabled for dataclasses that enable slots
        assert counter == 2 * num_fields
    else:
        assert counter == 0
    assert my_struct_1d.value[0] == 2
    assert my_struct_2d.value[0, 0] == 2.0
    assert my_struct_2d.value[0, 1] == 2.0


@test_utils.test()
def test_print_used_parameters():
    @dataclasses.dataclass
    class MyDataclass:
        used1: qd.types.NDArray[qd.i32, 1]
        used2: qd.types.NDArray[qd.i32, 1]
        used3: qd.types.NDArray[qd.i32, 1]
        an_int: qd.i32
        not_used_int: qd.i32
        not_used: qd.types.NDArray[qd.i32, 1]

    @qd.func
    def f1(md: MyDataclass) -> None:
        md.used3[0] = 123
        md.used3[1] = md.an_int

    @qd.kernel
    def k1(md: MyDataclass, trigger_static: qd.Template) -> None:
        md.used1[0] = 222
        md.used1[1] = md.used2[0]
        f1(md)
        if qd.static(trigger_static):
            md.used1[2] = 444

    u1 = qd.ndarray(qd.i32, (10,))
    u2 = qd.ndarray(qd.i32, (10,))
    u3 = qd.ndarray(qd.i32, (10,))
    nu1 = qd.ndarray(qd.i32, (10,))
    md = MyDataclass(used1=u1, used2=u2, used3=u3, not_used=nu1, an_int=555, not_used_int=888)

    u2[0] = 333
    k1(md, False)
    assert u1[0] == 222
    assert u3[0] == 123
    assert u1[1] == 333
    assert u1[2] == 0
    kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3
    assert kernel_args_count_by_type[KernelBatchedArgType.INT] == 1

    u1[0] = 0
    u1[1] = 0
    u1[2] = 0
    u3[0] = 0
    u2[0] = 333
    k1(md, True)
    assert u1[0] == 222
    assert u3[0] == 123
    assert u1[1] == 333
    assert u1[2] == 444
    kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3
    assert kernel_args_count_by_type[KernelBatchedArgType.INT] == 1


@test_utils.test()
def test_prune_used_parameters1():
    @dataclasses.dataclass
    class Nested1:
        n1: qd.types.NDArray[qd.i32, 1]
        n1u: qd.types.NDArray[qd.i32, 1]

    @dataclasses.dataclass
    class MyDataclass1:
        used1: qd.types.NDArray[qd.i32, 1]
        used2: qd.types.NDArray[qd.i32, 1]
        used3: qd.types.NDArray[qd.i32, 1]
        not_used: qd.types.NDArray[qd.i32, 1]
        nested1: Nested1

    @dataclasses.dataclass
    class MyDataclass2:
        used1: qd.types.NDArray[qd.i32, 1]
        used2: qd.types.NDArray[qd.i32, 1]
        used3: qd.types.NDArray[qd.i32, 1]
        not_used: qd.types.NDArray[qd.i32, 1]

    @qd.func
    def f1(md1: MyDataclass1, md2: MyDataclass2) -> None:
        md1.used3[0] = 123
        md2.used1[5] = 555
        md2.used2[5] = 444
        md2.used3[5] = 333
        md1.nested1.n1[0] = 777

    @qd.kernel
    def k1(md1: MyDataclass1, md2: MyDataclass2, trigger_static: qd.Template) -> None:
        md1.used1[0] = 222
        md1.used1[1] = md1.used2[0]
        f1(md1, md2)
        if qd.static(trigger_static):
            md1.used1[2] = 444

    u1 = qd.ndarray(qd.i32, (10,))
    u2 = qd.ndarray(qd.i32, (10,))
    u3 = qd.ndarray(qd.i32, (10,))
    n1 = qd.ndarray(qd.i32, (10,))
    nu1 = qd.ndarray(qd.i32, (10,))
    n1u = qd.ndarray(qd.i32, (10,))
    nested1 = Nested1(n1=n1, n1u=n1u)
    md1 = MyDataclass1(used1=u1, used2=u2, used3=u3, not_used=nu1, nested1=nested1)

    u1b = qd.ndarray(qd.i32, (10,))
    u2b = qd.ndarray(qd.i32, (10,))
    u3b = qd.ndarray(qd.i32, (10,))
    nu1b = qd.ndarray(qd.i32, (10,))
    md2 = MyDataclass2(used1=u1b, used2=u2b, used3=u3b, not_used=nu1b)

    u2[0] = 333
    k1(md1, md2, False)
    assert u1[0] == 222
    assert u3[0] == 123
    assert u1[1] == 333
    assert u1b[5] == 555
    assert n1[0] == 777
    assert u1[2] == 0

    u1[0] = 0
    u1[1] = 0
    u1[2] = 0
    u3[0] = 0
    u2[0] = 333
    u1b[5] = 0
    n1[0] == 0
    k1(md1, md2, True)
    assert u1[0] == 222
    assert u3[0] == 123
    assert u1[1] == 333
    assert u1[2] == 444
    assert u1b[5] == 555
    assert n1[0] == 777


@test_utils.test()
def test_prune_used_parameters2():
    @dataclasses.dataclass
    class MyDataclass1:
        used1: qd.types.NDArray[qd.i32, 1]
        used2: qd.types.NDArray[qd.i32, 1]
        used3: qd.types.NDArray[qd.i32, 1]
        not_used: qd.types.NDArray[qd.i32, 1]

    @dataclasses.dataclass
    class MyDataclass2:
        used1: qd.types.NDArray[qd.i32, 1]
        used2: qd.types.NDArray[qd.i32, 1]
        used3: qd.types.NDArray[qd.i32, 1]
        not_used: qd.types.NDArray[qd.i32, 1]

    @qd.func
    def f2(i_b, md1: MyDataclass1, md2: MyDataclass2) -> None:
        md1.used1[0] = 111
        md1.used2[0] = 222
        md1.used3[0] = 123
        md2.used1[0] = 555
        md2.used2[0] = 444
        md2.used3[0] = 333

    @qd.func
    def f1(i_b, md1: MyDataclass1, md2: MyDataclass2) -> None:
        f2(i_b, md1=md1, md2=md2)

    @qd.kernel
    def k1(envs_idx: qd.types.NDArray[qd.i32, 1], md1: MyDataclass1, md2: MyDataclass2) -> None:
        for i_b_ in range(envs_idx.shape[0]):
            i_b = envs_idx[i_b_]
            f1(i_b, md1=md1, md2=md2)

    envs_idx = qd.ndarray(qd.i32, (10,))

    u1 = qd.ndarray(qd.i32, (10,))
    u2 = qd.ndarray(qd.i32, (10,))
    u3 = qd.ndarray(qd.i32, (10,))
    nu1 = qd.ndarray(qd.i32, (10,))
    md1 = MyDataclass1(used1=u1, used2=u2, used3=u3, not_used=nu1)

    u1b = qd.ndarray(qd.i32, (10,))
    u2b = qd.ndarray(qd.i32, (10,))
    u3b = qd.ndarray(qd.i32, (10,))
    nu1b = qd.ndarray(qd.i32, (10,))
    md2 = MyDataclass2(used1=u1b, used2=u2b, used3=u3b, not_used=nu1b)

    k1(envs_idx, md1=md1, md2=md2)
    assert u1[0] == 111
    assert u2[0] == 222
    assert u3[0] == 123
    assert u1b[0] == 555
    assert u2b[0] == 444
    assert u3b[0] == 333

    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    print(
        sorted(
            list(
                k1_primal._used_py_dataclass_parameters_by_key_enforcing[k1_primal._current_launch.compiled_kernel_key]
            )
        )
    )
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 7  # +1 for envs_idx


@test_utils.test()
def test_prune_used_parameters_fastcache1(tmp_path: Path):
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class Nested1:
            n1: qd.types.NDArray[qd.i32, 1]
            n1u: qd.types.NDArray[qd.i32, 1]

        @dataclasses.dataclass
        class MyDataclass1:
            used1: qd.types.NDArray[qd.i32, 1]
            used2: qd.types.NDArray[qd.i32, 1]
            used3: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]
            nested1: Nested1

        @dataclasses.dataclass
        class MyDataclass2:
            used1: qd.types.NDArray[qd.i32, 1]
            used2: qd.types.NDArray[qd.i32, 1]
            used3: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def f1(md1: MyDataclass1, md2: MyDataclass2) -> None:
            # used:
            # __qd_md1__qd_used3
            # __qd_md2__qd_used1
            # __qd_md2__qd_used2
            # __qd_md2__qd_used3
            # __qd_md1__qd_nested1__qd_n1
            md1.used3[0] = 123
            md2.used1[5] = 555
            md2.used2[5] = 444
            md2.used3[5] = 333
            md1.nested1.n1[0] = 777

        @qd.kernel(fastcache=True)
        def k1(md1: MyDataclass1, md2: MyDataclass2, trigger_static: qd.Template) -> None:
            # used:
            # __qd_md1__qd_used1
            # __qd_md1__qd_used2
            # __qd_md1__qd_used3
            # __qd_md2__qd_used1
            # __qd_md2__qd_used2
            # __qd_md2__qd_used3
            # __qd_md1__qd_nested1__qd_n1
            md1.used1[0] = 222
            md1.used1[1] = md1.used2[0]
            f1(md1, md2)
            if qd.static(trigger_static):
                md1.used1[2] = 444

        u1 = qd.ndarray(qd.i32, (10,))
        u2 = qd.ndarray(qd.i32, (10,))
        u3 = qd.ndarray(qd.i32, (10,))
        n1 = qd.ndarray(qd.i32, (10,))
        nu1 = qd.ndarray(qd.i32, (10,))
        n1u = qd.ndarray(qd.i32, (10,))
        nested1 = Nested1(n1=n1, n1u=n1u)
        md1 = MyDataclass1(used1=u1, used2=u2, used3=u3, not_used=nu1, nested1=nested1)

        u1b = qd.ndarray(qd.i32, (10,))
        u2b = qd.ndarray(qd.i32, (10,))
        u3b = qd.ndarray(qd.i32, (10,))
        nu1b = qd.ndarray(qd.i32, (10,))
        md2 = MyDataclass2(used1=u1b, used2=u2b, used3=u3b, not_used=nu1b)

        u2[0] = 333
        k1(md1, md2, False)
        assert u1[0] == 222
        assert u3[0] == 123
        assert u1[1] == 333
        assert u1[2] == 0
        assert u1b[5] == 555
        assert n1[0] == 777
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 7
        assert kernel_args_count_by_type[KernelBatchedArgType.INT] == 0

        u1[0] = 0
        u1[1] = 0
        u1[2] = 0
        u3[0] = 0
        u2[0] = 333
        u1b[5] = 0
        n1[0] == 0
        k1(md1, md2, True)
        assert u1[0] == 222
        assert u3[0] == 123
        assert u1[1] == 333
        assert u1[2] == 444
        assert u1b[5] == 555
        assert n1[0] == 777
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 7
        assert kernel_args_count_by_type[KernelBatchedArgType.INT] == 0


@test_utils.test()
def test_prune_used_parameters_fastcache2(tmp_path: Path):
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass1:
            used1: qd.types.NDArray[qd.i32, 1]
            used2: qd.types.NDArray[qd.i32, 1]
            used3: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]
            not_used2: qd.types.NDArray[qd.i32, 1]

        @dataclasses.dataclass
        class MyDataclass2:
            used1: qd.types.NDArray[qd.i32, 1]
            used2: qd.types.NDArray[qd.i32, 1]
            used3: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]
            not_used2: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def f2(i_b, md1: MyDataclass1, md2: MyDataclass2) -> None:
            md1.used1[0] = 111
            md1.used2[0] = 222
            md1.used3[0] = 123
            md2.used1[0] = 555
            md2.used2[0] = 444
            md2.used3[0] = 333

        @qd.func
        def f1(i_b, md1: MyDataclass1, md2: MyDataclass2) -> None:
            f2(i_b, md1=md1, md2=md2)

        @qd.kernel(fastcache=True)
        def k1(envs_idx: qd.types.NDArray[qd.i32, 1], md1: MyDataclass1, md2: MyDataclass2) -> None:
            for i_b_ in range(envs_idx.shape[0]):
                i_b = envs_idx[i_b_]
                f1(i_b, md1=md1, md2=md2)

        envs_idx = qd.ndarray(qd.i32, (10,))

        u1 = qd.ndarray(qd.i32, (10,))
        u2 = qd.ndarray(qd.i32, (10,))
        u3 = qd.ndarray(qd.i32, (10,))
        nu1 = qd.ndarray(qd.i32, (10,))
        nu2 = qd.ndarray(qd.i32, (10,))
        md1 = MyDataclass1(used1=u1, used2=u2, used3=u3, not_used=nu1, not_used2=nu2)

        u1b = qd.ndarray(qd.i32, (10,))
        u2b = qd.ndarray(qd.i32, (10,))
        u3b = qd.ndarray(qd.i32, (10,))
        nu1b = qd.ndarray(qd.i32, (10,))
        nu2b = qd.ndarray(qd.i32, (10,))
        md2 = MyDataclass2(used1=u1b, used2=u2b, used3=u3b, not_used=nu1b, not_used2=nu2b)

        k1(envs_idx, md1=md1, md2=md2)
        assert u1[0] == 111
        assert u2[0] == 222
        assert u3[0] == 123
        assert u1b[0] == 555
        assert u2b[0] == 444
        assert u3b[0] == 333

        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        # remember to add 1 for envs_idx
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 7
        assert kernel_args_count_by_type[KernelBatchedArgType.INT] == 0


@test_utils.test()
def test_prune_used_parameters_fastcache_no_used(tmp_path: Path):
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass1:
            not_used1: qd.types.NDArray[qd.i32, 1]
            not_used2: qd.types.NDArray[qd.i32, 1]

        @dataclasses.dataclass
        class MyDataclass2:
            not_used1: qd.types.NDArray[qd.i32, 1]
            not_used2: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def f2(i_b, md1: MyDataclass1, md2: MyDataclass2) -> None:
            pass

        @qd.func
        def f1(i_b, md1: MyDataclass1, md2: MyDataclass2) -> None:
            f2(i_b, md1, md2=md2)

        @qd.kernel(fastcache=True)
        def k1(envs_idx: qd.types.NDArray[qd.i32, 1], md1: MyDataclass1, md2: MyDataclass2) -> None:
            for i_b_ in range(envs_idx.shape[0]):
                i_b = envs_idx[i_b_]
                f1(i_b, md1, md2=md2)

        envs_idx = qd.ndarray(qd.i32, (10,))

        nu1 = qd.ndarray(qd.i32, (10,))
        nu2 = qd.ndarray(qd.i32, (10,))
        md1 = MyDataclass1(not_used1=nu1, not_used2=nu2)

        nu1b = qd.ndarray(qd.i32, (10,))
        nu2b = qd.ndarray(qd.i32, (10,))
        md2 = MyDataclass2(not_used1=nu1b, not_used2=nu2b)

        k1(envs_idx, md1, md2=md2)


@test_utils.test()
def test_prune_used_parameters_fastcache_dead_static_branch(tmp_path: Path):
    # inner() reads md.deep only inside a dead qd.static branch, so md.deep is marked used under inner's
    # (instantiation-shared) func id via the qd.static(True) instantiation alone. Two separate caller paths
    # forward md to inner: path_dead (qd.static(False)) is walked before path_live (qd.static(True)), so the
    # single-shot used-set copy at path_dead's call misses md.deep. Without cross-call fixpoint propagation
    # the enforcing pass still forwards md.deep from path_dead, which never bound it -> compile failure.
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass:
            base: qd.types.NDArray[qd.i32, 1]
            deep: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def inner(md: MyDataclass, use_deep: qd.Template) -> None:
            md.base[0] = 1
            if qd.static(use_deep):
                md.deep[0] = 99

        @qd.func
        def path_dead(md: MyDataclass) -> None:
            inner(md, False)

        @qd.func
        def path_live(md: MyDataclass) -> None:
            inner(md, True)

        @qd.kernel(fastcache=True)
        def k1(md: MyDataclass) -> None:
            path_dead(md)
            path_live(md)

        base = qd.ndarray(qd.i32, (4,))
        deep = qd.ndarray(qd.i32, (4,))
        not_used = qd.ndarray(qd.i32, (4,))
        md = MyDataclass(base=base, deep=deep, not_used=not_used)

        k1(md)
        assert base[0] == 1
        assert deep[0] == 99
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@test_utils.test()
def test_prune_used_parameters_fastcache_dead_static_branch_reversed_order(tmp_path: Path):
    # Same setup as the flat dead-static-branch case, but the kernel walks path_live (qd.static(True)) before
    # path_dead (qd.static(False)). In this order inner's used-set already contains md.deep by the time
    # path_dead's call is recorded, so this case compiles even without the fix. It is included as a regression
    # guard: a correct fix must stay order-independent, so both walk orders must keep passing.
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass:
            base: qd.types.NDArray[qd.i32, 1]
            deep: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def inner(md: MyDataclass, use_deep: qd.Template) -> None:
            md.base[0] = 1
            if qd.static(use_deep):
                md.deep[0] = 99

        @qd.func
        def path_dead(md: MyDataclass) -> None:
            inner(md, False)

        @qd.func
        def path_live(md: MyDataclass) -> None:
            inner(md, True)

        @qd.kernel(fastcache=True)
        def k1(md: MyDataclass) -> None:
            path_live(md)
            path_dead(md)

        base = qd.ndarray(qd.i32, (4,))
        deep = qd.ndarray(qd.i32, (4,))
        not_used = qd.ndarray(qd.i32, (4,))
        md = MyDataclass(base=base, deep=deep, not_used=not_used)

        k1(md)
        assert base[0] == 1
        assert deep[0] == 99
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@test_utils.test()
def test_prune_used_parameters_fastcache_dead_static_branch_kwargs(tmp_path: Path):
    # Same dead-static-branch bug as the flat case, but md is forwarded by keyword (md=md) at every call site
    # instead of positionally. Keyword-forwarded dataclasses are pruned in _expand_Call_dataclass_kwargs (gated
    # on the callee used-set), a different path from the positional filter_call_args, so this confirms the used-
    # set fixpoint also closes over keyword-forwarded edges. use_deep stays positional so the template value is
    # not passed by keyword (an unrelated concern).
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass:
            base: qd.types.NDArray[qd.i32, 1]
            deep: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def inner(use_deep: qd.Template, md: MyDataclass) -> None:
            md.base[0] = 1
            if qd.static(use_deep):
                md.deep[0] = 99

        @qd.func
        def path_dead(md: MyDataclass) -> None:
            inner(False, md=md)

        @qd.func
        def path_live(md: MyDataclass) -> None:
            inner(True, md=md)

        @qd.kernel(fastcache=True)
        def k1(md: MyDataclass) -> None:
            path_dead(md=md)
            path_live(md=md)

        base = qd.ndarray(qd.i32, (4,))
        deep = qd.ndarray(qd.i32, (4,))
        not_used = qd.ndarray(qd.i32, (4,))
        md = MyDataclass(base=base, deep=deep, not_used=not_used)

        k1(md)
        assert base[0] == 1
        assert deep[0] == 99
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@test_utils.test()
def test_prune_used_parameters_fastcache_dead_static_branch_nested(tmp_path: Path):
    # Same dead-static-branch forwarding bug as the flat case, but the forwarded field lives three dataclass
    # levels deep (top.mid.leaf.deep), confirming the fix closes the used set across arbitrary nesting depth.
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class Leaf:
            deep: qd.types.NDArray[qd.i32, 1]
            not_used: qd.types.NDArray[qd.i32, 1]

        @dataclasses.dataclass
        class Mid:
            not_used: qd.types.NDArray[qd.i32, 1]
            leaf: Leaf

        @dataclasses.dataclass
        class Top:
            base: qd.types.NDArray[qd.i32, 1]
            mid: Mid

        @qd.func
        def inner(top: Top, use_deep: qd.Template) -> None:
            top.base[0] = 1
            if qd.static(use_deep):
                top.mid.leaf.deep[0] = 99

        @qd.func
        def path_dead(top: Top) -> None:
            inner(top, False)

        @qd.func
        def path_live(top: Top) -> None:
            inner(top, True)

        @qd.kernel(fastcache=True)
        def k1(top: Top) -> None:
            path_dead(top)
            path_live(top)

        base = qd.ndarray(qd.i32, (4,))
        deep = qd.ndarray(qd.i32, (4,))
        mid_not_used = qd.ndarray(qd.i32, (4,))
        leaf_not_used = qd.ndarray(qd.i32, (4,))
        top = Top(base=base, mid=Mid(not_used=mid_not_used, leaf=Leaf(deep=deep, not_used=leaf_not_used)))

        k1(top)
        assert base[0] == 1
        assert deep[0] == 99
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@test_utils.test()
def test_prune_used_parameters_fastcache_forward_same_name_swapped_slots(tmp_path: Path):
    # inner() reads only its first struct (a); b is entirely unused. caller1 and caller2 declare identically
    # named parameters and forward them into swapped inner slots, so the flat name __qd_md__qd_x binds inner's
    # used slot a in one caller and its unused slot b in the other. Keyed by callee alone, the mapping from a
    # caller argument name to its callee parameter lets the second caller overwrite the first, so the enforcing
    # pass prunes the field the first caller needs -> a Missing argument failure and a write to the wrong struct.
    # Keying the mapping by (caller, callee) keeps the two call sites independent.
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass:
            x: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def inner(a: MyDataclass, b: MyDataclass) -> None:
            a.x[0] = 42

        @qd.func
        def caller1(md: MyDataclass, other: MyDataclass) -> None:
            inner(md, other)

        @qd.func
        def caller2(md: MyDataclass, other: MyDataclass) -> None:
            inner(other, md)

        @qd.kernel(fastcache=True)
        def k1(p: MyDataclass, q: MyDataclass) -> None:
            caller1(p, q)
            caller2(p, q)

        p_x = qd.ndarray(qd.i32, (4,))
        q_x = qd.ndarray(qd.i32, (4,))
        k1(MyDataclass(x=p_x), MyDataclass(x=q_x))
        assert p_x[0] == 42
        assert q_x[0] == 42
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@test_utils.test()
def test_prune_used_parameters_fastcache_forward_same_name_swapped_slots_same_caller(tmp_path: Path):
    # Same swapped-slot forwarding as the cross-caller case, but both call sites live in a single caller: md
    # binds inner's used slot a on the first line and its unused slot b on the second. The forwarding map is
    # keyed per call site (source position), so the two calls stay independent; a map shared for the whole
    # (caller, callee) pair would let the second line overwrite the first and prune the field the first needs.
    arch_name = qd.lang.impl.current_cfg().arch.name
    for _it in range(3):
        qd.init(arch=getattr(qd, arch_name), offline_cache_file_path=str(tmp_path), offline_cache=True)

        @dataclasses.dataclass
        class MyDataclass:
            x: qd.types.NDArray[qd.i32, 1]

        @qd.func
        def inner(a: MyDataclass, b: MyDataclass) -> None:
            a.x[0] = 42

        @qd.func
        def caller(md: MyDataclass, other: MyDataclass) -> None:
            inner(md, other)
            inner(other, md)

        @qd.kernel(fastcache=True)
        def k1(p: MyDataclass, q: MyDataclass) -> None:
            caller(p, q)

        p_x = qd.ndarray(qd.i32, (4,))
        q_x = qd.ndarray(qd.i32, (4,))
        k1(MyDataclass(x=p_x), MyDataclass(x=q_x))
        assert p_x[0] == 42
        assert q_x[0] == 42
        kernel_args_count_by_type = k1._primal.launch_stats.kernel_args_count_by_type
        assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2


@pytest.mark.parametrize(("nested", "expected_warnings"), [(False, 1), (True, 0)])
@test_utils.test(arch=qd.cpu)
def test_container_weakref_warning(nested: bool, expected_warnings: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check warnings for a dataclass that cannot be weakly referenced.

    The dataclass uses slots without enabling weak-reference support:

        @dataclass(slots=True)
        class SlottedState:
            n: int

    Weak references let caches track an object without keeping it alive.

    | Passed to the kernel                              | Expected warnings |
    |---------------------------------------------------|-------------------|
    | SlottedState directly                             | 1                 |
    | Another dataclass containing SlottedState          | 0                 |

    The nested case can use the outer object as the weak cache key. Despite its name, the outer class DataOriented
    is a dataclass, not a class decorated with @qd.data_oriented.

    Each case calls the kernel twice, changing n from 7 to 9. Both calls must return the current value, and the
    direct case must warn only once.
    """

    from quadrants import _warnings

    monkeypatch.setattr(_warnings, "_seen", set())

    @dataclass(slots=True)
    class SlottedState:
        n: int

    @dataclass
    class DataOriented:
        state: SlottedState

    @qd.kernel
    def read_direct(state: SlottedState) -> int:
        return state.n

    @qd.kernel
    def read_nested(data_oriented_obj: DataOriented) -> int:
        return data_oriented_obj.state.n

    state = SlottedState(7)
    kernel, arg = (read_nested, DataOriented(state)) if nested else (read_direct, state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kernel(arg) == 7
        state.n = 9
        assert kernel(arg) == 9
    weakref_warnings = [w for w in caught if "SlottedState" in str(w.message) and "weak cache key" in str(w.message)]
    assert len(weakref_warnings) == expected_warnings


@test_utils.test(arch=qd.cpu, container_alias_cache_size=1)
def test_container_alias_cache_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    # Check cache cleanup when objects die, eviction when full, reset callbacks, and objects that refer to themselves.
    from quadrants import _logging
    from quadrants.lang._container_aliases import cached_get_container_alias_key

    @dataclass
    class Node:
        child: "Node | None" = dataclasses.field(default=None, compare=False)

    assert cached_get_container_alias_key((Node(),)) == ((0,),)  # Released before the next insertion.
    leaf, cycle = Node(), Node()
    cycle.child = cycle
    assert cached_get_container_alias_key((leaf,)) == ((0,),)
    assert cached_get_container_alias_key((cycle,)) == ((0, 0),)

    messages = []
    monkeypatch.setattr(_logging, "warn", messages.append)
    qd.reset()
    # Coverage harvesting can insert one more cache entry during reset.
    expected_evictions = (1, 2) if os.environ.get("QD_KERNEL_COVERAGE") == "1" else (1,)
    assert (
        sum(
            any(f"evicted {count} entries at capacity 1" in message for count in expected_evictions)
            for message in messages
        )
        == 1
    ), messages
    with pytest.raises(ValueError, match="container_alias_cache_size must be a positive integer"):
        qd.init(arch=qd.cpu, container_alias_cache_size=0)


@test_utils.test(arch=qd.cpu)
def test_dataclass_alias_layout_and_live_values() -> None:
    """Shared and independent dataclass arguments select compatible bindings, including through functions."""

    @dataclass
    class State:
        value: int
        unused: int

    @qd.func
    def read(state: State) -> int:
        return state.value

    @qd.kernel
    def add(first: State, second: State) -> int:
        return read(first) + read(state=second)

    shared = State(2, 0)
    assert add(shared, shared) == 4
    first, second = State(2, 1), State(9, 2)
    assert add(first, second) == 11
    second.value = 13
    assert add(first, second) == 15
    assert add(shared, shared) == 4
    assert add(State(5, 3), State(6, 4)) == 11


@test_utils.test()
def test_pruning_with_keyword_rename() -> None:
    @dataclasses.dataclass
    class MyStruct:
        used: qd.types.NDArray[qd.f32, 2]
        not_used: qd.types.NDArray[qd.f32, 2]

    def create_struct():
        my_struct_outside = MyStruct(
            used=qd.ndarray(dtype=qd.f32, shape=(1, 1)), not_used=qd.ndarray(dtype=qd.f32, shape=(1, 1))
        )
        return my_struct_outside

    @qd.func
    def f1(new_struct_name: MyStruct):
        new_struct_name.used[0, 0] = 100

    @qd.kernel
    def k1(my_struct: MyStruct):
        f1(new_struct_name=my_struct)

    my_struct_outside = create_struct()
    k1(my_struct=my_struct_outside)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 1
    assert my_struct_outside.used[0, 0] == 100
    assert my_struct_outside.not_used[0, 0] == 0


@test_utils.test()
def test_pruning_with_arg_rename() -> None:
    @dataclasses.dataclass
    class MyStruct:
        used: qd.types.NDArray[qd.f32, 2]
        not_used: qd.types.NDArray[qd.f32, 2]

    def create_struct():
        return MyStruct(used=qd.ndarray(dtype=qd.f32, shape=(1, 1)), not_used=qd.ndarray(dtype=qd.f32, shape=(1, 1)))

    @qd.func
    def f1(new_struct_name: MyStruct):
        new_struct_name.used[0, 0] = 100

    @qd.kernel
    def k1(my_struct: MyStruct):
        f1(my_struct)

    my_struct = create_struct()
    k1(my_struct=my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 1
    assert my_struct.used[0, 0] == 100
    assert my_struct.not_used[0, 0] == 0

    my_struct = create_struct()
    k1(my_struct=my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 1
    assert my_struct.used[0, 0] == 100
    assert my_struct.not_used[0, 0] == 0


@test_utils.test()
def test_pruning_with_arg_kwargs_rename() -> None:
    @dataclasses.dataclass
    class MyStruct:
        used: qd.types.NDArray[qd.f32, 2]
        not_used: qd.types.NDArray[qd.f32, 2]

    def create_structs():
        my_struct1 = MyStruct(
            used=qd.ndarray(dtype=qd.f32, shape=(1, 1)), not_used=qd.ndarray(dtype=qd.f32, shape=(1, 1))
        )
        my_struct2 = MyStruct(
            used=qd.ndarray(dtype=qd.f32, shape=(1, 1)), not_used=qd.ndarray(dtype=qd.f32, shape=(1, 1))
        )
        my_struct3 = MyStruct(
            used=qd.ndarray(dtype=qd.f32, shape=(1, 1)), not_used=qd.ndarray(dtype=qd.f32, shape=(1, 1))
        )
        my_struct4 = MyStruct(
            used=qd.ndarray(dtype=qd.f32, shape=(1, 1)), not_used=qd.ndarray(dtype=qd.f32, shape=(1, 1))
        )
        return my_struct1, my_struct2, my_struct3, my_struct4

    @qd.func
    def g1(struc3_g1: MyStruct):
        # should be used:
        # struc3_g1.used
        struc3_g1.used[0, 0] = 102

    @qd.func
    def f2(a3: qd.i32, struct_f2: MyStruct, b3: qd.i32, d3: qd.i32, struct2_f2: MyStruct, c3: qd.i32):
        # should be used:
        # struct_f2.used
        # struct2_f2.useds
        struct_f2.used[0, 0] = 100
        struct2_f2.used[0, 0] = 101

    @qd.func
    def f1(a2: qd.i32, struct_f1: MyStruct, b2: qd.i32, d2: qd.i32, struct2_f1: MyStruct, c2: qd.i32):
        # should be used:
        # struct_f1.used
        # struct2_f1.used
        f2(a2, struct_f1, b2, d3=d2, struct2_f2=struct2_f1, c3=c2)

    @qd.kernel
    def k1(
        a: qd.i32,
        struct1_k1: MyStruct,
        b: qd.i32,
        d: qd.i32,
        struct2_k1: MyStruct,
        c: qd.i32,
        struct3_k1: MyStruct,
        struct4_k1: MyStruct,
    ):
        # should be used:
        # struct1_k1.used
        # struct2_k1.used
        f1(a, struct1_k1, b, d2=d, struct2_f1=struct2_k1, c2=c)
        # should be used:
        # struct3_k1.used
        g1(struct3_k1)
        # should be used:
        # struct4_k1.used
        g1(struct4_k1)

    # should be used:
    # my_struct1.used
    # my_struct2.used
    # my_struct3.used
    # my_struct4.used
    s1, s2, s3, s4 = create_structs()
    k1(1, s1, 2, d=5, struct2_k1=s2, c=3, struct3_k1=s3, struct4_k1=s4)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4
    assert s1.used[0, 0] == 100
    assert s2.used[0, 0] == 101
    assert s3.used[0, 0] == 102
    assert s4.used[0, 0] == 102

    assert s1.not_used[0, 0] == 0
    assert s2.not_used[0, 0] == 0
    assert s3.not_used[0, 0] == 0
    assert s4.not_used[0, 0] == 0

    s1, s2, s3, s4 = create_structs()
    k1(1, s1, 2, d=5, struct2_k1=s2, c=3, struct3_k1=s3, struct4_k1=s4)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4

    assert s1.used[0, 0] == 100
    assert s2.used[0, 0] == 101
    assert s3.used[0, 0] == 102
    assert s4.used[0, 0] == 102

    assert s1.not_used[0, 0] == 0
    assert s2.not_used[0, 0] == 0
    assert s3.not_used[0, 0] == 0
    assert s4.not_used[0, 0] == 0


@pytest.mark.xfail(reason="calling sub functions with different templated values seems unsupported currently")
@test_utils.test()
def test_pruning_with_recursive_func() -> None:
    @dataclasses.dataclass
    class MyStruct:
        a: qd.types.NDArray[qd.f32, 2]
        b: qd.types.NDArray[qd.f32, 2]
        c: qd.types.NDArray[qd.f32, 2]
        d: qd.types.NDArray[qd.f32, 2]

    def create_struct():
        my_struct = MyStruct(
            a=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            b=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            c=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            d=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f1(depth: qd.Template, struc_f1: MyStruct):
        if qd.static(depth) == 0:
            struc_f1.a[0, 0] = 100
            f1(1, struc_f1)
        elif qd.static(depth) == 1:
            struc_f1.b[0, 0] = 101
            f1(2, struc_f1)
        elif qd.static(depth) == 2:
            struc_f1.c[0, 0] = 102
            f1(2, struc_f1)

    @qd.kernel
    def k1(struct_k1: MyStruct):
        f1(0, struct_k1)

    my_struct = create_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3
    assert my_struct.a[0, 0] == 100
    assert my_struct.b[0, 0] == 101
    assert my_struct.c[0, 0] == 102

    my_struct = create_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3
    assert my_struct.a[0, 0] == 100
    assert my_struct.b[0, 0] == 101
    assert my_struct.c[0, 0] == 102


@test_utils.test()
def test_pruning_reuse_func_diff_kernel_parameters() -> None:
    """
    In this test, any vertical call stack doesn't ever
    contain the same function more than once.
    However, the same function might be present in multiple
    child calls of a function.
    We assume however that the same py dataclass members will be used
    in both calls.s
    """

    @dataclasses.dataclass
    class MyStruct:
        _f3: qd.types.NDArray[qd.f32, 2]
        _f2b: qd.types.NDArray[qd.f32, 2]
        _f2a: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _k1: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def create_struct():
        my_struct = MyStruct(
            _f3=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2b=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2a=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f3(struc_f3: MyStruct):
        struc_f3._f3[0, 0] = 104
        f2b(struc_f3)

    @qd.func
    def f2b(struc_f2b: MyStruct):
        struc_f2b._f2b[0, 0] = 103

    @qd.func
    def f2a(struc_f2a: MyStruct):
        struc_f2a._f2a[0, 0] = 102
        f2b(struc_f2a)

    @qd.func
    def f1(struc_f1: MyStruct):
        struc_f1._f1[0, 0] = 101
        f2a(struc_f1)
        f3(struc_f1)

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(struct_k1)

    my_struct = create_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 5
    assert my_struct._f1[0, 0] == 101
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f2a[0, 0] == 102
    assert my_struct._f2b[0, 0] == 103
    assert my_struct._f3[0, 0] == 104

    my_struct = create_struct()
    k1(my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 5
    assert my_struct._f1[0, 0] == 101
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f2a[0, 0] == 102
    assert my_struct._f2b[0, 0] == 103
    assert my_struct._f3[0, 0] == 104


@test_utils.test()
def test_pruning_reuse_func_same_kernel_call_l1() -> None:
    @dataclasses.dataclass
    class MyStruct:
        _f1b: qd.types.NDArray[qd.f32, 2]
        _f1a: qd.types.NDArray[qd.f32, 2]
        _k1: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def create_struct():
        my_struct = MyStruct(
            _f1b=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1a=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f1(flag: qd.Template, struc_f1: MyStruct):
        if qd.static(flag):
            struc_f1._f1a[0, 0] = 101
        else:
            struc_f1._f1b[0, 0] = 102

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(False, struct_k1)
        f1(True, struct_k1)

    my_struct = create_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1a[0, 0] == 101
    assert my_struct._f1b[0, 0] == 102

    my_struct = create_struct()
    k1(my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1a[0, 0] == 101
    assert my_struct._f1b[0, 0] == 102


@test_utils.test()
def test_pruning_reuse_func_same_kernel_call_l2() -> None:
    @dataclasses.dataclass
    class MyStruct:
        _f2b: qd.types.NDArray[qd.f32, 2]
        _f2a: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _k1: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def create_struct():
        my_struct = MyStruct(
            _f2b=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2a=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f2(flag: qd.Template, struc_f2: MyStruct):
        if qd.static(flag):
            struc_f2._f2a[0, 0] = 102
        else:
            struc_f2._f2b[0, 0] = 103

    @qd.func
    def f1(struct_f1: MyStruct):
        struct_f1._f1[0, 0] = 101
        f2(False, struct_f1)
        f2(True, struct_f1)

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(struct_k1)

    my_struct = create_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1[0, 0] == 101
    assert my_struct._f2a[0, 0] == 102
    assert my_struct._f2b[0, 0] == 103

    my_struct = create_struct()
    k1(my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1[0, 0] == 101
    assert my_struct._f2a[0, 0] == 102
    assert my_struct._f2b[0, 0] == 103


@test_utils.test()
def test_pruning_reuse_func_across_kernels() -> None:
    """
    In this test, the same function can be used in different kernels,
    but with *different* used members
    """

    @dataclasses.dataclass
    class MyStruct:
        _k1: qd.types.NDArray[qd.f32, 2]
        _k2: qd.types.NDArray[qd.f32, 2]
        _f1_no_flag: qd.types.NDArray[qd.f32, 2]
        _f1_with_flag: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_struct():
        my_struct = MyStruct(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _k2=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1_no_flag=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1_with_flag=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f1(flag: qd.Template, struct_f1: MyStruct):
        if qd.static(flag):
            struct_f1._f1_with_flag[0, 0] = 102
        else:
            struct_f1._f1_no_flag[0, 0] = 103

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 101
        f1(False, struct_k1)

    @qd.kernel
    def k2(struct_k2: MyStruct):
        struct_k2._k2[0, 0] = 100
        f1(True, struct_k2)

    my_struct = make_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert my_struct._k1[0, 0] == 101
    assert my_struct._f1_with_flag[0, 0] == 0
    assert my_struct._f1_no_flag[0, 0] == 103

    my_struct = make_struct()
    k2(my_struct)
    k2_primal: Kernel = k2._primal
    kernel_args_count_by_type = k2_primal.launch_stats.kernel_args_count_by_type
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert my_struct._k2[0, 0] == 100
    assert my_struct._f1_with_flag[0, 0] == 102
    assert my_struct._f1_no_flag[0, 0] == 0


@test_utils.test()
def test_pruning_reuse_func_same_kernel_diff_call() -> None:
    """
    In this test, the same function can be used in different calls to the same kernel,
    but with *different* used members
    """

    @dataclasses.dataclass
    class MyStruct:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1_no_flag: qd.types.NDArray[qd.f32, 2]
        _f1_with_flag: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_struct():
        my_struct = MyStruct(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1_no_flag=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1_with_flag=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f1(flag: qd.Template, struct_f1: MyStruct):
        if qd.static(flag):
            struct_f1._f1_with_flag[0, 0] = 101
        else:
            struct_f1._f1_no_flag[0, 0] = 102

    @qd.kernel
    def k1(flag: qd.Template, struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(flag, struct_k1)

    my_struct = make_struct()
    k1(False, my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1_no_flag[0, 0] == 102
    assert my_struct._f1_with_flag[0, 0] == 0
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert sorted(
        list(k1_primal._used_py_dataclass_parameters_by_key_enforcing[k1_primal._current_launch.compiled_kernel_key])
    ) == [
        "__qd_struct_k1",
        "__qd_struct_k1__qd__f1_no_flag",
        "__qd_struct_k1__qd__k1",
    ]

    my_struct = make_struct()
    k1(False, my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1_no_flag[0, 0] == 102
    assert my_struct._f1_with_flag[0, 0] == 0
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert sorted(
        list(k1_primal._used_py_dataclass_parameters_by_key_enforcing[k1_primal._current_launch.compiled_kernel_key])
    ) == [
        "__qd_struct_k1",
        "__qd_struct_k1__qd__f1_no_flag",
        "__qd_struct_k1__qd__k1",
    ]

    my_struct = make_struct()
    k1(True, my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1_no_flag[0, 0] == 0
    assert my_struct._f1_with_flag[0, 0] == 101
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert sorted(
        list(k1_primal._used_py_dataclass_parameters_by_key_enforcing[k1_primal._current_launch.compiled_kernel_key])
    ) == [
        "__qd_struct_k1",
        "__qd_struct_k1__qd__f1_with_flag",
        "__qd_struct_k1__qd__k1",
    ]

    my_struct = make_struct()
    k1(False, my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1_no_flag[0, 0] == 102
    assert my_struct._f1_with_flag[0, 0] == 0
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert sorted(
        list(k1_primal._used_py_dataclass_parameters_by_key_enforcing[k1_primal._current_launch.compiled_kernel_key])
    ) == [
        "__qd_struct_k1",
        "__qd_struct_k1__qd__f1_no_flag",
        "__qd_struct_k1__qd__k1",
    ]

    my_struct = make_struct()
    k1(True, my_struct)
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1_no_flag[0, 0] == 0
    assert my_struct._f1_with_flag[0, 0] == 101
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 2
    assert sorted(
        list(k1_primal._used_py_dataclass_parameters_by_key_enforcing[k1_primal._current_launch.compiled_kernel_key])
    ) == [
        "__qd_struct_k1",
        "__qd_struct_k1__qd__f1_with_flag",
        "__qd_struct_k1__qd__k1",
    ]


@test_utils.test()
def test_pruning_kwargs_same_param_names_diff_names() -> None:
    """
    In this test, we call functions from one parent, passing the same struct
    with same name, and with different name
    """

    @dataclasses.dataclass
    class MyStruct:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _f2a: qd.types.NDArray[qd.f32, 2]
        _f2b: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_struct():
        my_struct = MyStruct(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2a=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2b=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f2a(struct_f2a: MyStruct):
        struct_f2a._f2a[0, 0] += 3

    @qd.func
    def f2b(struct_f2b: MyStruct):
        struct_f2b._f2b[0, 0] += 5

    @qd.func
    def f1(struct_f1: MyStruct):
        struct_f1._f1[0, 0] = 101
        f2a(struct_f2a=struct_f1)
        f2a(struct_f2a=struct_f1)
        f2b(struct_f2b=struct_f1)

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(struct_f1=struct_k1)

    my_struct = make_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1[0, 0] == 101
    assert my_struct._f2a[0, 0] == 6
    assert my_struct._f2b[0, 0] == 5
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@pytest.mark.xfail(reason="cannot use * when calling qd.func")
@test_utils.test()
def test_pruning_func_return_star_to_another() -> None:
    """
    Using the tuple return from one fucntion as the args to
    another
    """

    @qd.func
    def return_params(a: qd.i32):
        return a + 1, a + 5

    @qd.func
    def f2(t: qd.types.NDArray[qd.i32, 1], a: qd.i32, b: qd.i32) -> None:
        t[0] = a
        t[1] = b

    @qd.kernel
    def k1(t: qd.types.NDArray[qd.i32, 1], a: qd.i32) -> None:
        f2(t, *return_params(a))

    t = qd.ndarray(qd.i32, (10,))
    k1(t, 3)
    assert t[0] == 4
    assert t[0] == 8


@pytest.mark.xfail(reason="cannot use * when calling qd.func")
@test_utils.test()
def test_pruning_func_return_star_to_another_two_step() -> None:
    """
    Using the tuple return from one fucntion as the args to
    another
    """

    @qd.func
    def return_params(a: qd.i32):
        return a + 1, a + 5

    @qd.func
    def f2(t: qd.types.NDArray[qd.i32, 1], a: qd.i32, b: qd.i32) -> None:
        t[0] = a
        t[1] = b

    @qd.kernel
    def k1(t: qd.types.NDArray[qd.i32, 1], a: qd.i32) -> None:
        res = return_params(a)
        f2(t, *res)

    t = qd.ndarray(qd.i32, (10,))
    k1(t, 3)
    assert t[0] == 4
    assert t[0] == 8


@test_utils.test()
def test_pruning_func_return_star_to_another_explicit_vars() -> None:
    """
    Using the tuple return from one fucntion as the args to
    another
    """

    @qd.func
    def return_params(a: qd.i32):
        return a + 1, a + 5

    @qd.func
    def f2(t: qd.types.NDArray[qd.i32, 1], a: qd.i32, b: qd.i32) -> None:
        t[0] = a
        t[1] = b

    @qd.kernel
    def k1(t: qd.types.NDArray[qd.i32, 1], a: qd.i32) -> None:
        b, c = return_params(a)
        f2(t, b, c)

    t = qd.ndarray(qd.i32, (10,))
    k1(t, 3)
    assert t[0] == 4
    assert t[1] == 8


@test_utils.test()
def test_pruning_pass_element_of_tensor_of_dataclass() -> None:
    vec3 = qd.types.vector(3, qd.f32)

    @dataclasses.dataclass
    class MyStruct:
        _unused0: qd.types.NDArray[vec3, 2]
        _k1: qd.types.NDArray[vec3, 2]
        _unused0b: qd.types.NDArray[vec3, 2]
        _f1: qd.types.NDArray[vec3, 2]
        _unused1: qd.types.NDArray[vec3, 2]
        _in: qd.types.NDArray[vec3, 2]
        _unused2: qd.types.NDArray[vec3, 2]
        _out: qd.types.NDArray[vec3, 2]
        _unused3: qd.types.NDArray[vec3, 2]

    def make_struct():
        my_struct = MyStruct(
            _unused0=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _k1=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _unused0b=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _f1=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _unused1=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _in=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _unused2=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _out=qd.ndarray(dtype=vec3, shape=(1, 1)),
            _unused3=qd.ndarray(dtype=vec3, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f2(_in: vec3) -> vec3:
        return _in + 5.0

    @qd.func
    def f1(struct_f1: MyStruct):
        struct_f1._f1[0, 0] = 101
        struct_f1._out[0, 0] = f2(struct_f1._in[0, 0])

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(struct_f1=struct_k1)

    my_struct = make_struct()
    k1(my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0][0] == 100
    assert my_struct._f1[0, 0][0] == 101
    assert my_struct._out[0, 0][0] == 5
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@test_utils.test()
def test_pruning_kwargs_swap_order() -> None:
    """
    In this test, we call into a kwargs function with the kwargs in a different
    order than in the child function declaration; and different number of params
    in each struct
    """

    @dataclasses.dataclass
    class MyStruct1:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _unused1: qd.types.NDArray[qd.f32, 2]
        _unused2: qd.types.NDArray[qd.f32, 2]

    @dataclasses.dataclass
    class MyStruct2:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_structs():
        my_struct1 = MyStruct1(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused2=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        my_struct2 = MyStruct2(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct1, my_struct2

    @qd.func
    def f1(struct1_f1: MyStruct1, struct2_f1: MyStruct2):
        struct1_f1._f1[0, 0] = 102
        struct2_f1._f1[0, 0] = 103

    @qd.kernel
    def k1(struct1_k1: MyStruct1, struct2_k1: MyStruct2):
        struct1_k1._k1[0, 0] = 100
        struct2_k1._k1[0, 0] = 101
        f1(struct2_f1=struct2_k1, struct1_f1=struct1_k1)

    my_struct1, my_struct2 = make_structs()
    k1(my_struct1, my_struct2)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct1._k1[0, 0] == 100
    assert my_struct2._k1[0, 0] == 101
    assert my_struct1._f1[0, 0] == 102
    assert my_struct2._f1[0, 0] == 103
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@test_utils.test()
def test_pruning_kwargs_swap_order_bound_callable() -> None:
    """
    In this test, we call into a kwargs function with the kwargs in a different
    order than in the child function declaration; and different number of params
    in each struct.

    Compared to test_pruning_kwargs_swap_order, we use a data oriented object, with
    the function on that
    """

    @dataclasses.dataclass
    class MyStruct1:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _unused1: qd.types.NDArray[qd.f32, 2]
        _unused2: qd.types.NDArray[qd.f32, 2]

    @dataclasses.dataclass
    class MyStruct2:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_structs():
        my_struct1 = MyStruct1(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused2=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        my_struct2 = MyStruct2(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct1, my_struct2

    @qd.data_oriented
    class MyDataOriented:
        def __init__(self) -> None: ...

        @qd.func
        def f1(self, struct1_f1: MyStruct1, struct2_f1: MyStruct2):
            struct1_f1._f1[0, 0] = 102
            struct2_f1._f1[0, 0] = 103

    @qd.kernel
    def k1(my_data_oriented: qd.Template, struct1_k1: MyStruct1, struct2_k1: MyStruct2):
        struct1_k1._k1[0, 0] = 100
        struct2_k1._k1[0, 0] = 101
        my_data_oriented.f1(struct2_f1=struct2_k1, struct1_f1=struct1_k1)

    my_struct1, my_struct2 = make_structs()
    my_data_oriented = MyDataOriented()
    k1(my_data_oriented, my_struct1, my_struct2)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct1._k1[0, 0] == 100
    assert my_struct2._k1[0, 0] == 101
    assert my_struct1._f1[0, 0] == 102
    assert my_struct2._f1[0, 0] == 103
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@test_utils.test()
def test_pruning_bound_callable_args() -> None:
    @dataclasses.dataclass
    class MyStruct1:
        _k1: qd.types.NDArray[qd.f32, 1]
        _f1: qd.types.NDArray[qd.f32, 2]
        _unused1: qd.types.NDArray[qd.f32, 4]
        _unused2: qd.types.NDArray[qd.f32, 4]

    @dataclasses.dataclass
    class MyStruct2:
        _k1: qd.types.NDArray[qd.f32, 1]
        _f1: qd.types.NDArray[qd.f32, 3]
        _unused: qd.types.NDArray[qd.f32, 4]

    def make_structs():
        my_struct1 = MyStruct1(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused1=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1, 1)),
            _unused2=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1, 1)),
        )
        my_struct2 = MyStruct2(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1, 1)),
        )
        return my_struct1, my_struct2

    @qd.data_oriented
    class MyDataOriented:
        def __init__(self) -> None: ...

        @qd.func
        def f1(self, struct1_f1: MyStruct1, struct2_f1: MyStruct2):
            struct1_f1._f1[0, 0] = 102
            struct2_f1._f1[0, 0, 0] = 103

    @qd.kernel
    def k1(my_data_oriented: qd.Template, struct1_k1: MyStruct1, struct2_k1: MyStruct2):
        struct1_k1._k1[0] = 100
        struct2_k1._k1[0] = 101
        my_data_oriented.f1(struct1_k1, struct2_k1)

    my_struct1, my_struct2 = make_structs()
    my_data_oriented = MyDataOriented()
    k1(my_data_oriented, my_struct1, my_struct2)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct1._k1[0] == 100
    assert my_struct2._k1[0] == 101
    assert my_struct1._f1[0, 0] == 102
    assert my_struct2._f1[0, 0, 0] == 103
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@test_utils.test()
def test_pruning_bound_callable_kwargs() -> None:
    @dataclasses.dataclass
    class MyStruct1:
        _k1: qd.types.NDArray[qd.f32, 1]
        _f1: qd.types.NDArray[qd.f32, 2]
        _unused1: qd.types.NDArray[qd.f32, 4]
        _unused2: qd.types.NDArray[qd.f32, 4]

    @dataclasses.dataclass
    class MyStruct2:
        _k1: qd.types.NDArray[qd.f32, 1]
        _f1: qd.types.NDArray[qd.f32, 3]
        _unused: qd.types.NDArray[qd.f32, 4]

    def make_structs():
        my_struct1 = MyStruct1(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused1=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1, 1)),
            _unused2=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1, 1)),
        )
        my_struct2 = MyStruct2(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1, 1, 1)),
        )
        return my_struct1, my_struct2

    @qd.data_oriented
    class MyDataOriented:
        def __init__(self) -> None: ...

        @qd.func
        def f1(self, struct1_f1: MyStruct1, struct2_f1: MyStruct2):
            struct1_f1._f1[0, 0] = 102
            struct2_f1._f1[0, 0, 0] = 103

    @qd.kernel
    def k1(my_data_oriented: qd.Template, struct1_k1: MyStruct1, struct2_k1: MyStruct2):
        struct1_k1._k1[0] = 100
        struct2_k1._k1[0] = 101
        my_data_oriented.f1(struct1_f1=struct1_k1, struct2_f1=struct2_k1)

    my_struct1, my_struct2 = make_structs()
    my_data_oriented = MyDataOriented()
    k1(my_data_oriented=my_data_oriented, struct1_k1=my_struct1, struct2_k1=my_struct2)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct1._k1[0] == 100
    assert my_struct2._k1[0] == 101
    assert my_struct1._f1[0, 0] == 102
    assert my_struct2._f1[0, 0, 0] == 103
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 4


@test_utils.test()
def test_pruning_star_args() -> None:
    """
    Designed to test
    https://github.com/Genesis-Embodied-AI/Genesis/blob/2d98bbb786e94b3f6c4e7171c87b4ff31ff3ccdf/tests/test_utils.py#L103
    scenario
    """

    @qd.func
    def f1(a: qd.types.NDArray[qd.i32, 1], b: qd.i32, c: qd.i32):
        a[0] = b
        a[1] = c

    @qd.kernel
    def k1(a: qd.types.NDArray[qd.i32, 1]) -> None:
        f1(a, *star_args)

    star_args = [3, 5]

    a = qd.ndarray(qd.i32, (10,))
    k1(a)
    assert a[0] == 3
    assert a[1] == 5


@test_utils.test()
def test_pruning_star_args_followed_by_positional_or_keyword_arg() -> None:
    @qd.func
    def pack_digits(a: qd.i32, b: qd.i32, c: qd.i32) -> qd.i32:
        return 100 * a + 10 * b + c

    star_args = [3, 5]

    @qd.kernel
    def run(out: qd.types.NDArray[qd.i32, 1]) -> None:
        out[0] = pack_digits(*star_args, 7)
        out[1] = pack_digits(*star_args, c=8)

    out = qd.ndarray(qd.i32, (2,))
    run(out)
    assert [out[0], out[1]] == [357, 358]


@test_utils.test()
def test_pruning_iterate_function() -> None:
    """
    Designed to test
    https://github.com/Genesis-Embodied-AI/Genesis/blob/6d344d0d4c46b7c9de98442bc4d09f9f9bfa541b/genesis/engine/couplers/sap_coupler.py#L631
    """

    @dataclasses.dataclass
    class MyStruct:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _f2: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_struct():
        my_struct = MyStruct(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f1(struct: MyStruct):
        struct._f1[0, 0] = 101

    @qd.func
    def f2(struct: MyStruct):
        struct._f2[0, 0] = 102

    functions = [f1, f2]

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        for fn in qd.static(functions):
            fn(struct=struct_k1)

    my_struct = make_struct()
    k1(struct_k1=my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1[0, 0] == 101
    assert my_struct._f2[0, 0] == 102
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3


@test_utils.test()
def test_pruning_iterate_function_no_iterate() -> None:
    @dataclasses.dataclass
    class MyStruct:
        _k1: qd.types.NDArray[qd.f32, 2]
        _f1: qd.types.NDArray[qd.f32, 2]
        _f2: qd.types.NDArray[qd.f32, 2]
        _unused: qd.types.NDArray[qd.f32, 2]

    def make_struct():
        my_struct = MyStruct(
            _k1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f1=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _f2=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
            _unused=qd.ndarray(dtype=qd.f32, shape=(1, 1)),
        )
        return my_struct

    @qd.func
    def f1(struct: MyStruct):
        struct._f1[0, 0] = 101

    @qd.func
    def f2(struct: MyStruct):
        struct._f2[0, 0] = 102

    @qd.kernel
    def k1(struct_k1: MyStruct):
        struct_k1._k1[0, 0] = 100
        f1(struct=struct_k1)
        f2(struct=struct_k1)

    my_struct = make_struct()
    k1(struct_k1=my_struct)
    k1_primal: Kernel = k1._primal
    kernel_args_count_by_type = k1_primal.launch_stats.kernel_args_count_by_type
    assert not k1_primal._current_launch.launch_observations.found_kernel_in_materialize_cache
    assert my_struct._k1[0, 0] == 100
    assert my_struct._f1[0, 0] == 101
    assert my_struct._f2[0, 0] == 102
    assert kernel_args_count_by_type[KernelBatchedArgType.QD_ARRAY] == 3


@test_utils.test()
def test_kernel_accepts_subclass_of_annotated_dataclass_param():
    @dataclass
    class QdSafe:
        x: qd.types.NDArray[qd.i32, 1]

    @dataclass
    class SubDataclass(QdSafe):
        y: str

    class SubPyClass(QdSafe):
        y: str | None

    x_desired = 100

    @qd.kernel
    def mykernel(dat: QdSafe) -> None:
        for i in range(dat.x.shape[0]):
            dat.x[i] = x_desired

    y_desired = "i love quadrants"

    dat = SubDataclass(x=qd.ndarray(qd.i32, (8,)), y=y_desired)
    mykernel(dat)
    assert dat.x[0] == x_desired
    assert dat.x[4] == x_desired
    assert dat.x[7] == x_desired
    assert dat.y == y_desired

    pydat = SubPyClass(x=qd.ndarray(qd.i32, (8,)))
    pydat.y = y_desired
    mykernel(pydat)
    assert pydat.x[1] == x_desired
    assert pydat.x[5] == x_desired
    assert pydat.x[6] == x_desired
    assert pydat.y == y_desired


@test_utils.test()
def test_kernel_accepts_subclass_of_annotated_frozen_dataclass_param():
    @dataclass(frozen=True)
    class QdSafe:
        x: int

    @dataclass(frozen=True)
    class SubDataclass(QdSafe):
        y: set[int]

    class SubPyClass(QdSafe):
        y: set[int] | None

    @qd.func
    def read_x(dat: QdSafe) -> int:
        return dat.x

    @qd.kernel
    def mykernel(dat: QdSafe) -> int:
        return read_x(dat)

    y_desired = {1, 2, 3, 4, 5, 6, 7, 8}
    x_desired = 12345678

    dat = SubDataclass(x=x_desired, y=y_desired)
    assert mykernel(dat) == x_desired
    assert dat.y is y_desired

    pydat = SubPyClass(x=x_desired)
    object.__setattr__(pydat, "y", y_desired)
    assert mykernel(pydat) == x_desired
    assert pydat.y is y_desired


@test_utils.test()
def test_kernel_rejects_data_oriented_dataclass_subclass():
    """Dataclass handling rejects a data-oriented subclass of the annotated class."""

    @dataclass
    class State:
        x: qd.types.NDArray[qd.i32, 1]

    @qd.data_oriented
    class Child(State):
        pass

    @qd.kernel
    def read(state: State) -> qd.i32:
        return state.x[0]

    with pytest.raises(Exception, match="both a Python dataclass and data-oriented"):
        read(Child(qd.ndarray(qd.i32, shape=1)))


@test_utils.test()
def test_offline_dataclass_repr_does_not_modify_instance() -> None:
    """Check that building a dataclass disk signature leaves the instance's attributes unchanged."""
    from typing import Final

    from quadrants.lang._fast_caching.args_hasher import build_dataclass_disk_spec_sig
    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )

    @dataclass(frozen=True)
    class PlainCfg:
        a: int

    @dataclass(frozen=True)
    class FinalCfg:
        x: Final[int]

    for config in (PlainCfg(a=1), FinalCfg(x=1)):
        original_members = vars(config).copy()
        schema = cached_infer_dataclass_schema(config, "config")
        assert isinstance(build_dataclass_disk_spec_sig(False, (), config, schema), str)
        assert vars(config) == original_members


@test_utils.test()
def test_subclass_extra_field_offline_fastcache_uses_runtime_schema() -> None:
    """Check disk specialization signatures for a dataclass subclass with an unsupported extra member."""
    from typing import Final

    from quadrants.lang._fast_caching.args_hasher import (
        _FAIL_FASTCACHE,
        build_dataclass_disk_spec_sig,
    )
    from quadrants.lang._name_utils import create_flat_name
    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )

    @dataclass(frozen=True)
    class Base:
        scale: Final[int]

    @dataclass(frozen=True)
    class Sub(Base):
        name: list

    base = Base(scale=1)
    base_repr = build_dataclass_disk_spec_sig(False, (), base, cached_infer_dataclass_schema(base, "config"))
    assert isinstance(base_repr, str) and "scale" in base_repr

    config = Sub(scale=1, name=["a"])
    schema = cached_infer_dataclass_schema(config, "config")
    assert "name" in schema.__dataclass_fields__
    assert build_dataclass_disk_spec_sig(False, (), config, schema) is _FAIL_FASTCACHE
    used_fields = {create_flat_name("config", "scale")}
    pruned_repr = build_dataclass_disk_spec_sig(
        False, (), config, schema, pruning_paths=used_fields, parent_flat="config"
    )
    assert pruned_repr == base_repr
    config2 = Sub(scale=2, name=["a"])
    assert (
        build_dataclass_disk_spec_sig(
            False,
            (),
            config2,
            cached_infer_dataclass_schema(config2, "config"),
            pruning_paths=used_fields,
            parent_flat="config",
        )
        != base_repr
    ), "a Final field still distinguishes the offline key by value"


@test_utils.test(arch=qd.cpu)
def test_template_rejects_dataclass_after_data_oriented_launch() -> None:
    """Check that a qd.Template parameter keeps rejecting dataclasses after successful cached calls with data-oriented
    arguments.
    """

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.data_oriented
    class Container:
        def __init__(self, value: int) -> None:
            self.value = value

    @qd.kernel
    def read(state: qd.Template) -> qd.i32:
        return state.value

    dataclass_instance = State(7)
    data_oriented_obj = Container(3)
    for py_obj, expected in (
        (data_oriented_obj, 3),
        (data_oriented_obj, 3),
        (dataclass_instance, 7),
        (dataclass_instance, 7),
        (data_oriented_obj, 3),
        (dataclass_instance, 7),
    ):
        if isinstance(py_obj, State):
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match="qd.Template-annotated parameter is unsupported"):
                read(py_obj)
        else:
            assert read(py_obj) == expected


@test_utils.test(arch=qd.cpu)
def test_container_reference_changes_are_rejected() -> None:
    """Check that scalar updates work but replacing, deleting, or adding container references raises an error."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class Owner:
        def __init__(self, shared: bool) -> None:
            self.first = State(3)
            self.second = self.first if shared else State(7)
            self.states = ((self.second,),)

    @qd.kernel
    def read(owner: qd.Template) -> qd.i32:
        return owner.first.value + owner.second.value + owner.states[0][0].value

    distinct = Owner(False)
    assert read(distinct) == 17
    shared = Owner(True)
    assert read(shared) == 9
    shared.first.value = 5
    assert read(shared) == 15
    fresh = Owner(True)
    assert read(fresh) == 9
    with pytest.raises(Exception, match="frozen after first kernel use"):
        shared.second = State(9)
    with pytest.raises(Exception, match="frozen after first kernel use"):
        del shared.states
    with pytest.raises(Exception, match="Cannot add container reference"):
        shared.new_state = State(9)


@pytest.mark.parametrize("nested", [False, True])
@test_utils.test(arch=qd.cpu)
def test_mutable_container_rejected(nested: bool) -> None:
    """Reject lists even when hidden inside tuples."""

    @qd.data_oriented
    class Owner:
        def __init__(self) -> None:
            self.items = (([],),) if nested else []

    @qd.kernel
    def read(owner: qd.Template) -> qd.i32:
        return 3

    with pytest.raises(Exception, match="Mutable Python collections"):
        read(Owner())


@test_utils.test(arch=qd.cpu)
def test_nested_reference_guard_preserves_custom_setattr() -> None:
    """Check that freezing nested dataclass references preserves custom setters and setup on fresh instances."""

    @dataclass
    class State:
        value: int

    @dataclass
    class Pair:
        state: State

        def __setattr__(self, name: str, value: object) -> None:
            object.__setattr__(self, name, value)

    @qd.data_oriented
    class Owner:
        def __init__(self) -> None:
            self.pair = Pair(State(3))

    @qd.kernel
    def read(owner: qd.Template) -> qd.i32:
        return owner.pair.state.value

    owner = Owner()
    owner.pair = Pair(State(7))
    assert read(owner) == 7
    with pytest.raises(Exception, match="frozen after first kernel use"):
        owner.pair.state = State(9)
    fresh = Owner()
    fresh.pair = Pair(State(11))
    assert read(fresh) == 11


@test_utils.test(arch=qd.cpu)
def test_slotted_mutable_owner_requires_weak_references() -> None:
    """Check that guarding nested container references requires a weak-referenceable dataclass."""

    @dataclass
    class Child:
        value: int

    @dataclass(slots=True)
    class Owner:
        child: Child

    @qd.kernel
    def read(owner: qd.RuntimeTyped) -> int:
        return owner.child.value

    with pytest.raises(Exception, match="must support weak references"):
        read(Owner(Child(3)))
