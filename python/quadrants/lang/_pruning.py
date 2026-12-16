from ast import Attribute, Name, expr, keyword
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

from ._name_utils import (
    ArgumentPath,
    create_argument_path,
    extract_dotted_name_parts,
)
from ._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from .func import Func
from .kernel_arguments import ArgMetadata


def _extract_arg_path(node: expr) -> ArgumentPath | None:
    """Return the recorded argument path, or recover a name/attribute path from syntax when possible."""
    # Compilation records tuple indices and local aliases that cannot be recovered from syntax alone.
    if (arg_path := getattr(node, "_qd_arg_path", None)) is not None:
        return arg_path

    name_parts = extract_dotted_name_parts(node)
    if name_parts is None:
        return None

    return tuple(name_parts)


if TYPE_CHECKING:
    import ast

    from .ast.ast_transformer_utils import FuncCompilePassContext


# (caller_func_id, callee_func_id, call node lineno, call node col_offset). We key call edges by the
# call site's source position rather than by object identity because the AST is re-parsed on every
# pass, so the ``ast.Call`` node is a different object in the discovery and enforcing passes; the
# source position is stable across passes and unique within a caller.
CallSiteKey = tuple[int, int, int, int]


class CallEdge:
    """
    One `@qd.func` / `@qd.kernel` -> `@qd.func` call site, recorded during the discovery pass.

    `pairs` holds every `(caller_arg_name, callee_param_name)` correspondence, for both positional args and kwargs; it
    drives the used-set fixpoint (a caller needs every argument it forwards into a callee parameter the callee needs).

    `callee_param_to_caller_arg_path_pairs` holds `(callee_param_name, caller_arg_path)`, such as `(s, self.dofs)`
    for a call `f(self.dofs)` to parameter `s`. These pairs translate used paths from `s.x` to `self.dofs.x`.

    Edges are keyed per call site (source position), not per callee, so two call sites that forward the same argument
    into different callee slots (swapped-slot forwarding) stay independent.
    """

    __slots__ = ("caller_func_id", "callee_func_id", "pairs", "callee_param_to_caller_arg_path_pairs")

    def __init__(self, caller_func_id: int, callee_func_id: int) -> None:
        self.caller_func_id = caller_func_id
        self.callee_func_id = callee_func_id
        self.pairs: list[tuple[str, str]] = []
        self.callee_param_to_caller_arg_path_pairs: list[tuple[str, ArgumentPath]] = []


class Pruning:
    """
    We use the func id to uniquely identify each function.

    Thus, each function has a single set of used parameters associated with it, within
    a single call to a single kernel. When the same function is called multiple times
    within the same call, to the same kernel, then the used parameters for that function
    will be the union over the parameters used by each call to that function.

    A function can have different used parameters parameters between kernels, and
    between different calls to the same kernel.

    Note that we unify handling of func and kernel by using func_id KERNEL_FUNC_ID
    to denote the kernel.

    Propagation of used parameters from callee to caller is done as a fixpoint over the recorded call
    edges (``propagate_fixpoint``), run once after the discovery pass. This is required because a
    callee's used-set (shared across template instantiations via its func id) keeps growing as later
    call sites and instantiations are discovered - e.g. a field read only inside a
    ``qd.static(True)`` branch is marked used only when that instantiation is walked. A single forward
    copy at call-record time would miss such a field for any caller walked earlier, so the enforcing
    pass would prune a parameter the callee still needs. Iterating to a fixpoint makes the result
    independent of discovery order.
    """

    KERNEL_FUNC_ID = 0

    def __init__(self, kernel_used_parameters: set[ArgumentPath] | None) -> None:
        self.enforcing: bool = False
        self.used_vars_by_func_id: dict[int, set[ArgumentPath]] = defaultdict(set)
        if kernel_used_parameters is not None:
            self.used_vars_by_func_id[Pruning.KERNEL_FUNC_ID].update(kernel_used_parameters)
        # One entry per call site (source position), recorded during discovery. Consumed by propagate_fixpoint() (used-
        # set + argument-path propagation).
        self.edges_by_call_site: dict[CallSiteKey, CallEdge] = {}
        # ids of struct ndarrays a chain like `self.x.y` resolved to on the first pass. On the enforcing pass
        # `_declare_args_for_ndarrays_in_containers` registers only these, dropping reachable-but-unused ndarrays from
        # the kernel's parameter list.
        self.used_struct_ndarray_ids: set[int] = set()
        # A fastcache hit skips pass 0, leaving `used_struct_ndarray_ids` unpopulated rather than empty-because- unused;
        # `_declare_args_for_ndarrays_in_containers` then has to register every reachable ndarray.
        self.pass_0_ran: bool = False
        # Argument paths used by each func, as tuples (`("self", "dofs", "x")`). `Pruning.fold_arg_paths` merges them
        # into the kernel's used paths after both passes, for fastcache's benefit.
        self.arg_paths_by_func_id: dict[int, set[ArgumentPath]] = defaultdict(set)

    def mark_used(self, func_id: int, argument_path: ArgumentPath) -> None:
        assert not self.enforcing
        self.used_vars_by_func_id[func_id].add(argument_path)

    def mark_arg_path_used(self, func_id: int, arg_path: ArgumentPath) -> None:
        """Record an argument-rooted attribute path (e.g. `self.dofs.x`)."""
        assert not self.enforcing
        self.arg_paths_by_func_id[func_id].add(arg_path)

    def fold_struct_nd_paths(
        self,
        argument_slots_and_paths_for_ndarrays_in_containers: list[tuple[Any, int, ArgumentPath]],
        arg_metas: list[ArgMetadata],
    ) -> None:
        """Add data_oriented (and dataclass-nested) ndarray attribute paths to the kernel's pruning path set.

        `@qd.data_oriented` args stay as objects in the AST, so ndarray accesses that bypass attribute tracking must
        be folded in after compilation for fastcache's pruned argument hashing. Add every prefix so the walk descends
        into nested containers.
        """
        if not argument_slots_and_paths_for_ndarrays_in_containers:
            return
        kernel_used: set[ArgumentPath] = self.used_vars_by_func_id[Pruning.KERNEL_FUNC_ID]
        for _arg_id_cpp, arg_idx, attr_chain in argument_slots_and_paths_for_ndarrays_in_containers:
            if arg_idx < 0 or arg_idx >= len(arg_metas):
                continue
            arg_name = arg_metas[arg_idx].name
            if not arg_name:
                continue
            argument_path = (arg_name,)
            for attr in attr_chain:
                argument_path = create_argument_path(argument_path, attr)
                kernel_used.add(argument_path)

    def fold_arg_paths(self) -> None:
        """
        Merge the kernel's argument paths into `used_vars_by_func_id[KERNEL_FUNC_ID]`.

        Must run after both compile passes - see `arg_paths_by_func_id`. Fastcache's L1 entry sees the merged paths
        because `used_py_dataclass_parameters_by_key_enforcing[key]` holds the same set by reference.
        """
        kernel_arg_paths = self.arg_paths_by_func_id.get(Pruning.KERNEL_FUNC_ID)
        if not kernel_arg_paths:
            return

        self.used_vars_by_func_id[Pruning.KERNEL_FUNC_ID].update(kernel_arg_paths)

    @staticmethod
    def _propagate_arg_paths(
        callee_arg_paths: set[ArgumentPath],
        callee_param_name: str,
        caller_arg_path: ArgumentPath,
        arg_paths_to_propagate: set[ArgumentPath],
    ) -> None:
        """
        Rewrite a callee chain path into the caller's rooting: for `f(self.dofs)` whose body reads `s.x`, the callee's
        `s.x` becomes the caller's `self.dofs.x`.
        """
        for callee_arg_path in callee_arg_paths:
            if len(callee_arg_path) > 1 and callee_arg_path[0] == callee_param_name:
                member_path = callee_arg_path[1:]
                arg_paths_to_propagate.add((*caller_arg_path, *member_path))

    def enforce(self) -> None:
        self.enforcing = True

    def is_used(self, func_id: int, argument_path: ArgumentPath) -> bool:
        return argument_path in self.used_vars_by_func_id[func_id]

    @staticmethod
    def _call_site_key(caller_func_id: int, callee_func_id: int, node: "ast.Call") -> CallSiteKey:
        return (caller_func_id, callee_func_id, node.lineno, node.col_offset)

    def record_after_call(
        self,
        ctx: "FuncCompilePassContext",
        func: "QuadrantsCallable",
        node: "ast.Call",
        node_args: list[expr],
        node_keywords: list[keyword],
    ) -> None:
        """
        called from build_Call, after making the call, in the discovery pass (pass 0)

        Records the call-graph edge for this call site (handles both args and kwargs). Used-set
        propagation is deferred to ``propagate_fixpoint``; nothing here mutates the used-sets.
        """
        if type(func) not in {QuadrantsCallable, BoundQuadrantsCallable}:
            return

        caller_func_id = ctx.func.func_id
        callee_func_id = func.wrapper.func_id  # type: ignore
        # Match positional arguments to the callee's parameter names, skipping self for bound methods.
        # We use declared argument metadata because we only need names and order, which runtime types do not change,
        # and it is easier to access here than the callee's runtime metadata.
        callee_func: Func = node.func.ptr.wrapper  # type: ignore
        has_self = type(func) is BoundQuadrantsCallable
        self_offset = 1 if has_self else 0

        edge = CallEdge(caller_func_id, callee_func_id)
        if has_self and isinstance(node.func, Attribute):
            # A method reads its instance even though self is absent from the explicit argument list.
            self_path = _extract_arg_path(node.func.value)
            if self_path is not None:
                edge.callee_param_to_caller_arg_path_pairs.append((callee_func._declared_arg_metas[0].name, self_path))
        for arg_id, arg in enumerate(node_args):
            if type(arg) in {Name}:
                caller_arg_name = arg.id  # type: ignore
                callee_param_name = callee_func._declared_arg_metas[arg_id + self_offset].name  # type: ignore
                edge.pairs.append((caller_arg_name, callee_param_name))
            # Argument paths (`f(self)`, `f(self.dofs)`) that `propagate_fixpoint` rewrites into caller-rooted form.
            arg_path = _extract_arg_path(arg)
            if arg_path is not None:
                callee_param_name = callee_func._declared_arg_metas[arg_id + self_offset].name  # type: ignore
                edge.callee_param_to_caller_arg_path_pairs.append((callee_param_name, arg_path))
        # For keywords we don't need the callee metas (whose ordering need not match ours): the
        # callee's parameter name is available directly from our own keyword node.
        for kwarg in node_keywords:
            if type(kwarg.value) in {Name}:
                caller_arg_name = kwarg.value.id  # type: ignore
                callee_param_name = kwarg.arg
                edge.pairs.append((caller_arg_name, callee_param_name))  # type: ignore
            arg_path = _extract_arg_path(kwarg.value)
            if arg_path is not None:
                # ``kwarg.arg`` is ``None`` for ``**kwargs``, which leaves no parameter name to propagate against.
                if kwarg.arg is not None:
                    edge.callee_param_to_caller_arg_path_pairs.append((kwarg.arg, arg_path))

        call_site = self._call_site_key(caller_func_id, callee_func_id, node)
        previous = self.edges_by_call_site.get(call_site)
        if previous is not None:
            # Unrolled tuple iterations can pass different objects through the same source call site.
            edge.pairs.extend(pair for pair in previous.pairs if pair not in edge.pairs)
            edge.callee_param_to_caller_arg_path_pairs.extend(
                pair
                for pair in previous.callee_param_to_caller_arg_path_pairs
                if pair not in edge.callee_param_to_caller_arg_path_pairs
            )
        self.edges_by_call_site[call_site] = edge

    def propagate_fixpoint(self) -> None:
        """
        Propagate used-sets and kernel-arg chain paths from callees up to callers along the recorded call edges, until
        they stop growing. Run once after the discovery pass, before the enforcing pass.

        A caller needs every argument it forwards into a callee parameter that the callee needs. Both kinds of set only
        grow, and the argument-path rewrite adds no new suffixes, so this terminates. See the class docstring for why a
        fixpoint is required rather than a forward copy at record time.
        """
        assert not self.enforcing
        edges_by_callee: dict[int, list[CallEdge]] = defaultdict(list)
        for edge in self.edges_by_call_site.values():
            edges_by_callee[edge.callee_func_id].append(edge)

        worklist: deque[int] = deque({*self.used_vars_by_func_id, *self.arg_paths_by_func_id})
        queued: set[int] = set(worklist)
        while worklist:
            callee_func_id = worklist.popleft()
            queued.discard(callee_func_id)
            callee_used = self.used_vars_by_func_id[callee_func_id]
            callee_arg_paths = self.arg_paths_by_func_id.get(callee_func_id)
            for edge in edges_by_callee.get(callee_func_id, ()):
                caller_used = self.used_vars_by_func_id[edge.caller_func_id]
                grew = False
                for caller_arg, callee_param in edge.pairs:
                    if (callee_param,) in callee_used and (caller_arg,) not in caller_used:
                        caller_used.add((caller_arg,))
                        grew = True
                if callee_arg_paths and edge.callee_param_to_caller_arg_path_pairs:
                    propagated: set[ArgumentPath] = set()
                    for callee_param, caller_arg_path in edge.callee_param_to_caller_arg_path_pairs:
                        self._propagate_arg_paths(callee_arg_paths, callee_param, caller_arg_path, propagated)
                    if propagated:
                        caller_arg_paths = self.arg_paths_by_func_id[edge.caller_func_id]
                        if not propagated <= caller_arg_paths:
                            caller_arg_paths |= propagated
                            grew = True
                if grew and edge.caller_func_id not in queued:
                    worklist.append(edge.caller_func_id)
                    queued.add(edge.caller_func_id)
