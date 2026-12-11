"""Cross-workgroup publication tests for the Vulkan backend."""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("use_ndarray", [False, True], ids=["field", "ndarray"])
@test_utils.test(arch=qd.vulkan)
def test_vulkan_grid_publication(use_ndarray: bool) -> None:
    """Check that the last workgroup reads each payload after observing its ready flag through an atomic."""
    blocks, block_size, words = 257, 64, 19
    allocate = qd.ndarray if use_ndarray else qd.field
    payload = allocate(qd.i32, shape=(blocks, words))
    flags = allocate(qd.i32, shape=blocks)
    arrivals = allocate(qd.i32, shape=1)
    observed = allocate(qd.i32, shape=(blocks, words))

    @qd.func
    def publish(
        data: qd.template(), ready: qd.template(), count: qd.template(), result: qd.template(), epoch: qd.i32
    ) -> None:
        qd.loop_config(block_dim=block_size)
        for index in range(blocks * block_size):
            if index % block_size == 0:
                slot = index // block_size
                for word in range(words):
                    data[slot, word] = (epoch * blocks + slot) * words + word
                qd.simt.grid.mem_fence()
                qd.atomic_exchange(ready[slot], epoch)
                if qd.atomic_add(count[0], 1) == blocks - 1:
                    for peer in range(blocks):
                        if qd.atomic_or(ready[peer], 0) == epoch:
                            qd.simt.grid.mem_fence()
                            for word in range(words):
                                result[peer, word] = data[peer, word]

    @qd.kernel
    def publish_field(epoch: qd.i32) -> None:
        publish(payload, flags, arrivals, observed, epoch)

    @qd.kernel
    def publish_ndarray(
        data: qd.types.ndarray(dtype=qd.i32, ndim=2),
        ready: qd.types.ndarray(dtype=qd.i32, ndim=1),
        count: qd.types.ndarray(dtype=qd.i32, ndim=1),
        result: qd.types.ndarray(dtype=qd.i32, ndim=2),
        epoch: qd.i32,
    ) -> None:
        publish(data, ready, count, result, epoch)

    word_count = blocks * words
    for epoch in range(1, 21):
        payload.fill(-2)
        flags.fill(0)
        arrivals.fill(0)
        observed.fill(-1)
        if use_ndarray:
            publish_ndarray(payload, flags, arrivals, observed, epoch)
        else:
            publish_field(epoch)
        expected = np.arange(epoch * word_count, (epoch + 1) * word_count, dtype=np.int32).reshape(blocks, words)
        np.testing.assert_array_equal(observed.to_numpy(), expected)
