"""Check scalar disk-cache paths without folding scalar launch entries into pruning."""
import dataclasses
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import quadrants as qd


@dataclasses.dataclass
class State:
    value: object


@qd.data_oriented(template_primitives=False)
class ScalarContainer:
    def __init__(self, value):
        self.value = value


@qd.data_oriented
class Container:
    def __init__(self, child):
        self.child = child
        self.alias = child
        self.aliases = (child,)


@qd.func
def helper(child: qd.Template):
    return child.value


@qd.kernel(fastcache=True)
def direct(container: qd.Template) -> qd.f32:
    return container.alias.value


@qd.kernel(fastcache=True)
def through_func(container: qd.Template) -> qd.f32:
    return helper(container.alias)


@qd.kernel(fastcache=True)
def tuple_alias(container: qd.Template) -> qd.f32:
    return container.aliases[0].value


def child(kind, route, numeric_type, phase, cache):
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=cache)
    value = 7 if numeric_type == 'int' else 7.5
    scalar = State(value) if kind == 'dataclass' else ScalarContainer(value)
    argument = Container(scalar)
    kernel = {'direct': direct, 'func': through_func, 'tuple': tuple_alias}[route]
    result = kernel(argument)
    observations = kernel._primal.src_ll_cache_observations
    print('RESULT', json.dumps(dict(kind=kind, route=route, numeric_type=numeric_type, phase=phase,
          result=result, loaded=observations.cache_loaded, stored=observations.cache_stored,
          used=sorted(next(iter(kernel._primal._used_py_dataclass_parameters_by_key_enforcing.values()))))), flush=True)
    assert result == value, (result, value)
    if phase == 'write':
        assert observations.cache_stored
        assert not observations.cache_loaded
    else:
        assert observations.cache_loaded
    qd.reset()


def main():
    if len(sys.argv) > 1:
        child(*sys.argv[1:])
        return
    failures = []
    with tempfile.TemporaryDirectory(prefix='scalar-fold-') as cache_root:
        for kind in ('dataclass', 'data_oriented'):
            for route in ('direct', 'func', 'tuple'):
                cache = str(Path(cache_root) / (kind + '-' + route))
                for numeric_type in ('int', 'float'):
                    for phase in ('write', 'read'):
                        args = [kind, route, numeric_type, phase, cache]
                        result = subprocess.run([sys.executable, __file__, *args])
                        if result.returncode:
                            failures.append(args[:-1])
    print('FAILURES', failures, flush=True)
    assert not failures
    print('PASS: all 24 fresh-process checks')


if __name__ == '__main__':
    main()
