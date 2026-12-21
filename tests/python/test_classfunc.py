import importlib
import textwrap
import zipfile

import pytest

import quadrants as qd
from quadrants.lang.misc import get_host_arch_list

from tests.helpers import test_utils


@test_utils.test(arch=get_host_arch_list())
def test_classfunc():
    @qd.data_oriented
    class Foo:
        def __init__(self):
            self.val = qd.Matrix.field(n=3, m=3, dtype=qd.f32, shape=3)

        @qd.func
        def add_mat(self, a, b):
            return a + b

        @qd.kernel
        def fill(self):
            self.val[0] = self.add_mat(self.val[1], self.val[2])

    foo = Foo()
    foo.fill()


@test_utils.test(arch=get_host_arch_list())
def test_class_with_field() -> None:
    """Check that new data-oriented instances can allocate and use fields after an earlier instance destroys its fields.

    Each instance also stores a nested data-oriented object with a field. Kernel-used attributes remain fixed for the
    lifetime of each instance.
    """

    @qd.data_oriented
    class B(object):
        def __init__(self) -> None:
            self.x = qd.field(int)
            fb = qd.FieldsBuilder()
            fb.dense(qd.i, 1).place(self.x)
            self.snode_tree = fb.finalize()

        def clear(self) -> None:
            self.snode_tree.destroy()

    @qd.data_oriented
    class A(object):
        def __init__(self) -> None:
            self.n = 12345

        def init(self) -> None:
            self.b = B()
            self.x = qd.field(int)
            fb = qd.FieldsBuilder()
            fb.dense(qd.i, self.n).place(self.x)
            self.snode_tree = fb.finalize()

        def clear(self) -> None:
            self.snode_tree.destroy()
            self.b.clear()

        @qd.kernel
        def k(self, m: int) -> None:
            for i in range(self.n):
                self.x[i] = m * i
                qd.atomic_add(self.b.x[0], m)

    for multiplier in (1, 2):
        a = A()
        a.init()
        a.k(multiplier)
        assert a.x[34] == 34 * multiplier
        assert a.b.x[0] == 12345 * multiplier
        a.clear()


_DATA_ORIENTED_MODULE_SRC = textwrap.dedent(
    """
    import quadrants as qd


    @qd.data_oriented
    class Foo:
        def __init__(self):
            self.val = qd.field(qd.i32, shape=())

        @qd.kernel
        def fill(self):
            self.val[()] = VALUE
    """
)


@test_utils.test(arch=qd.cpu)
def test_classfunc_after_module_reload(tmp_path, monkeypatch):
    # Check that class kernels still bind self after editing and reloading a module with cached source lines.
    #
    # 1. Import a temporary module and run its class kernel, populating the source cache.
    # 2. Rewrite the file, adding seven lines above the class and changing the kernel's output from 1 to 2.
    # 3. Reload the module and check that the new class kernel runs and produces 2.
    #
    # The shifted lines expose stale-cache reads. This covers a change in file size; it does not separately test
    # an edit where only the modification time changes.
    module_path = tmp_path / "reloaded_data_oriented.py"
    module_path.write_text(_DATA_ORIENTED_MODULE_SRC.replace("VALUE", "1"))
    monkeypatch.syspath_prepend(tmp_path)
    module = importlib.import_module("reloaded_data_oriented")
    foo = module.Foo()
    foo.fill()
    assert foo.val[()] == 1

    # Shift every line of the class so that the source lines cached from the first import point elsewhere.
    module_path.write_text("# padding\n" * 7 + _DATA_ORIENTED_MODULE_SRC.replace("VALUE", "2"))
    module = importlib.reload(module)
    foo = module.Foo()
    foo.fill()
    assert foo.val[()] == 2


@test_utils.test(arch=qd.cpu)
def test_classfunc_in_zipimported_module(tmp_path, monkeypatch):
    # Check that class kernels bind self when their source comes from a ZIP loader instead of a file on disk.
    archive_path = tmp_path / "kernels.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("zipped_data_oriented.py", _DATA_ORIENTED_MODULE_SRC.replace("VALUE", "3"))
    monkeypatch.syspath_prepend(archive_path)
    module = importlib.import_module("zipped_data_oriented")
    foo = module.Foo()
    foo.fill()
    assert foo.val[()] == 3


@pytest.mark.parametrize("location", ["direct", "base", "subclass"])
def test_data_oriented_rejects_slots(location: str) -> None:
    """Check that data-oriented classes reject slots declared directly, inherited, or introduced by a subclass."""
    with pytest.raises(qd.QuadrantsSyntaxError, match="cannot define or inherit __slots__"):
        if location == "direct":

            @qd.data_oriented
            class Slotted:
                __slots__ = ("value", "__weakref__")

        elif location == "base":

            class SlottedBase:
                __slots__ = ("value",)

            @qd.data_oriented
            class Derived(SlottedBase):
                pass

        else:

            @qd.data_oriented
            class Base:
                pass

            class SlottedSubclass(Base):
                __slots__ = ("value",)


def test_data_oriented_preserves_subclass_hook() -> None:
    """Check that a data-oriented class still passes subclass options to its existing subclass hook."""

    @qd.data_oriented
    class Base:
        def __init_subclass__(cls, *, value: int, **kwargs: object) -> None:
            super().__init_subclass__(**kwargs)
            cls.value = value

    class Derived(Base, value=3):
        pass

    assert Derived.value == 3
