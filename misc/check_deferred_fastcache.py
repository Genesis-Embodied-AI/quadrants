"""Exercise deferred errors across fresh processes with a shared disk cache."""
import dataclasses
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Final

import quadrants as qd


@dataclasses.dataclass(frozen=True)
class State:
    value: object
    unused: object
    flag: Final[bool]


@qd.kernel(fastcache=True)
def read_unused(state: qd.RuntimeTyped) -> qd.i32:
    return state.value


@qd.kernel(fastcache=True)
def read_branch(state: qd.RuntimeTyped) -> qd.i32:
    if qd.static(state.flag):
        return state.unused
    return state.value


@qd.data_oriented
class Container:
    def __init__(self, state):
        self.state = state


@qd.kernel(fastcache=True)
def read_nested(container: qd.Template) -> qd.i32:
    return container.state.value


def child(mode, phase, cache):
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=cache)
    value = set() if mode == 'used' and phase == 'reject' else 7
    state = State(value, set(), mode == 'branch' and phase == 'reject')
    kernel = read_branch if mode == 'branch' else read_nested if mode == 'nested' else read_unused
    argument = Container(state) if mode == 'nested' else state
    error = None
    try:
        result = kernel(argument)
    except Exception as exc:
        error = str(exc)
        if phase != 'reject':
            raise
    observations = kernel._primal.src_ll_cache_observations
    if phase == 'reject':
        assert error is not None, 'Expected an unsupported-member error, got a cached result'
        assert 'unsupported runtime type set' in error, error
        assert not observations.cache_loaded
    else:
        assert error is None
        assert result == 7
        if phase == 'write':
            assert observations.cache_stored, observations
            assert not observations.cache_loaded
        else:
            assert observations.cache_loaded, observations
    print('RESULT', json.dumps(dict(mode=mode, phase=phase, loaded=observations.cache_loaded,
                                  stored=observations.cache_stored, error=error)))
    qd.reset()


def main():
    if len(sys.argv) > 1:
        child(*sys.argv[1:])
        return
    with tempfile.TemporaryDirectory(prefix='deferred-fastcache-') as cache_root:
        for mode in ('unused', 'used', 'branch', 'nested'):
            cache = str(Path(cache_root) / mode)
            phases = ('write', 'read', 'reject', 'read') if mode in ('used', 'branch') else ('write', 'read')
            for phase in phases:
                subprocess.run([sys.executable, __file__, mode, phase, cache], check=True)
    print('PASS: all 12 fresh-process checks')


if __name__ == '__main__':
    main()
