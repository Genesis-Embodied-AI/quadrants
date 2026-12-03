from dataclasses import dataclass
from unittest.mock import Mock

import quadrants as qd
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)
from quadrants.lang.ast.ast_transformer_utils import KernelCompilePassContext
from quadrants.lang.ast.ast_transformers.function_def_transformer import (
    FunctionDefTransformer,
)

from tests.helpers import test_utils


@test_utils.test(arch=qd.cpu)
def test_process_func_arg_preserves_dataclass() -> None:
    """The compiler creates one local variable, "state", holding the caller's original nested dataclass."""

    @dataclass
    class Grid:
        size: int

    @dataclass
    class State:
        grid: Grid

    state = State(Grid(4))
    ctx = Mock(fn_param_names=set())
    ctx.kernel_compile_context.current_pass = KernelCompilePassContext(0)
    schema = cached_infer_dataclass_schema(state, "state")
    FunctionDefTransformer._transform_func_arg(ctx, "state", schema, state)

    ctx.create_variable.assert_called_once()
    name, value = ctx.create_variable.call_args.args
    assert name == "state"
    assert value is state
