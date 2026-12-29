# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise graph correctness on physical Vulkan or explicitly selected software CI."""
import gc
import os
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp


@wp.kernel
def add_lane(a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = out[i] + a[i]


@wp.kernel
def rounded_subtraction(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                        out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    value = a[i] * b[i]
    out[i] = value - wp.float64(1.0)


@wp.kernel
def double_values(a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.float64(2.) * a[i]


@wp.kernel
def gather_column(a: wp.array2d(dtype=wp.float64), index: wp.array2d(dtype=wp.int32),
                  out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = out[i] + a[index[i, 0], 1]


@wp.kernel
def shift_column(a: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    a[i, 1] = a[i, 1] + wp.float64(1.)


@wp.kernel
def advance(a: wp.array(dtype=wp.float64), index: wp.array(dtype=wp.int32),
            out: wp.array(dtype=wp.float64), offset: wp.float64):
    i = wp.tid()
    out[i] = a[index[i]] + offset


@wp.kernel
def update_flag(a: wp.array(dtype=wp.float64), flag: wp.array(dtype=wp.int32)):
    flag[0] = int(a[0] < wp.float64(60.))


@wp.kernel
def update_pair(a: wp.array(dtype=wp.float64), words: wp.array(dtype=wp.vec2i)):
    words[0] = wp.vec2i(int(a[0] < wp.float64(60.)), 73)


@wp.kernel
def relax(values: wp.array(dtype=wp.float64), neighbors: wp.array(dtype=wp.int32),
          ids: wp.array(dtype=wp.int32)):
    i = ids[wp.tid()]
    values[i] = values[neighbors[i]] + wp.float64(1.)


@wp.kernel
def guarded_shift(a: wp.array(dtype=wp.float64), failed: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x = a[i]
    if not wp.isfinite(x) or x < wp.float64(0.):
        wp.atomic_max(failed, 2, wp.float64(1.))
        return
    a[i] = x + wp.float64(7.)


@wp.kernel
def invalid_shift(a: wp.array(dtype=wp.float64), failed: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x = a[i]
    if x < wp.float64(0.):
        wp.atomic_max(failed, 9, wp.float64(1.))
        return
    a[i] = x + wp.float64(7.)


@unittest.skipUnless(os.getenv("GPU_EXECUTION_GPU_ONLY") == "1"
                     or os.getenv("GPU_EXECUTION_DEVICE") == "vulkan-software", "requires Vulkan")
class Staging(unittest.TestCase):
    def setUp(self):
        self.device = os.environ["GPU_EXECUTION_DEVICE"]

    @patch.dict(os.environ, GPU_EXECUTION_STRUCTURED_SHADER="large")
    def test_expanded_product_rounding(self):
        # (1+2^-29)*(1-2^-29) rounds to one in FP64. Contracting
        # the subtraction into the product leaves a nonzero residual.
        n = 513
        a = wp.array(np.full(n, 1.0 + 2.0**-29), device=self.device)
        b = wp.array(np.full(n, 1.0 - 2.0**-29), device=self.device)
        z = wp.zeros_like(a)
        with wp.ScopedCapture(device=self.device) as capture:
            wp.launch(rounded_subtraction, n, inputs=[a, b, z], device=self.device)
            wp.launch(add_lane, n, inputs=[z, a], device=self.device)
        for _ in range(3):
            z.fill_(5.)
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(z.numpy(), np.zeros(n))

    def test_stream_capture(self):
        stream = wp.get_stream(self.device)
        values = wp.zeros(7, dtype=wp.float64, device=self.device)
        with self.assertRaisesRegex(ValueError, "stream and capture devices differ"):
            wp.ScopedCapture(device="vulkan:999", stream=stream)
        with wp.ScopedCapture(stream=stream, force_module_load=False) as capture:
            values.fill_(3.)
        np.testing.assert_array_equal(values.numpy(), np.zeros(7))
        wp.capture_launch(capture.graph, stream=stream)
        np.testing.assert_array_equal(values.numpy(), np.full(7, 3.))
        with wp.ScopedCapture(device=self.device, stream=stream) as outer:
            wp.capture_launch(capture.graph, stream)
        values.zero_()
        wp.capture_launch(outer.graph)
        np.testing.assert_array_equal(values.numpy(), np.full(7, 3.))

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    def test_pointwise_boundary(self):
        values = np.arange(1031, dtype=np.float64)
        x = wp.array(values, device=self.device)
        z = wp.zeros_like(x)
        for setting, saved in (("off", 0), ("on", 255)):
            with patch.dict(os.environ, GPU_EXECUTION_POINTWISE=setting):
                with wp.ScopedCapture(device=self.device) as capture:
                    for _ in range(257):
                        wp.launch(add_lane, len(values), inputs=[x, z], device=self.device)
                for trial, initial in enumerate((3., 7., 5.)):
                    z.fill_(initial)
                    before = wp.graph_stats()
                    wp.capture_launch(capture.graph)
                    after = wp.graph_stats()
                    np.testing.assert_array_equal(z.numpy(), values * 257 + initial)
                    recorded = after["pointwise_recorded_savings"] - before["pointwise_recorded_savings"]
                    replayed = after["pointwise_replay_savings"] - before["pointwise_replay_savings"]
                    self.assertEqual(recorded, saved if trial == 0 else 0)
                    self.assertEqual(replayed, saved if trial else 0)
                    if trial:
                        dispatches = after["sequence_dispatches"] - before["sequence_dispatches"]
                        self.assertEqual(dispatches, 257 - saved)

    @patch.dict(os.environ, GPU_EXECUTION_GPU_ONLY="1")
    def test_guard(self):
        with self.assertRaisesRegex(ValueError, "GPU-only"):
            wp.empty(2, device="cpu")
        with self.assertRaisesRegex(ValueError, "host"):
            wp.zeros(2, device=self.device, pinned=True)
        buffer = wp.zeros(2, dtype=wp.float64, device="cpu", pinned=True)
        report = wp.empty_like(buffer, pinned=True)
        with self.assertRaisesRegex(ValueError, "GPU-only"):
            wp.launch(double_values, 2, inputs=[buffer, report], device="cpu")
        with self.assertRaises(ValueError):
            wp.launch(double_values, 2, inputs=[buffer, report], device=self.device)
        self.assertTrue(buffer.is_staging and report.is_staging)
        self.assertFalse(buffer.pinned or report.pinned)
        view = buffer.numpy()
        buffer.fill_(5.)
        np.testing.assert_array_equal(view, [5., 5.])
        buffer.zero_()
        np.testing.assert_array_equal(buffer.numpy(), [0., 0.])

    def test_transfer_lifetime(self):
        a = wp.zeros(4, dtype=wp.float64, device=self.device)
        b = wp.empty_like(a)
        host = wp.empty(6, dtype=wp.float64, device="cpu", pinned=True)
        report = wp.zeros_like(host, pinned=True)
        inputs = host.numpy()[1:5]
        values = report.numpy()
        values[:] = -1
        with wp.ScopedCapture(device=self.device) as cap:
            wp.copy(a, host, src_offset=1, count=4)
            wp.launch(double_values, 4, inputs=[a, b], device=self.device)
            wp.copy(report, b, dest_offset=1, count=4)
        del host, report, a, b
        gc.collect()
        for i in (1., -5., 9.):
            inputs[:] = np.arange(4) + i
            wp.capture_launch(cap.graph)
            np.testing.assert_array_equal(values, [-1., *(2 * inputs), -1.])
        del cap
        gc.collect()
        np.testing.assert_array_equal(values[1:5], 2 * inputs)

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    def test_sequence(self):
        order = np.arange(32, dtype=np.int32)
        indices = wp.array(order, device=self.device)
        a = wp.zeros(32, dtype=wp.float64, device=self.device)
        b = wp.empty_like(a)
        offset = np.array(1., dtype=np.float64)
        with wp.ScopedCapture(device=self.device) as cap:
            for _ in range(5):
                wp.launch(advance, 32, inputs=[a, indices, b, offset], device=self.device)
                wp.launch(advance, 32, inputs=[b, indices, a, offset], device=self.device)
        offset[...] = 8.
        first = wp.graph_stats()
        for value in (2., 5., -7.):
            a.fill_(value)
            wp.capture_launch(cap.graph)
            np.testing.assert_array_equal(a.numpy(), [value + 10.] * 32)
        stats = wp.graph_stats()
        self.assertGreater(stats["sequence_replays"], first["sequence_replays"])
        before = wp.device_stats(self.device)
        wp.start_execution_profile()
        try:
            wp.capture_launch(cap.graph)
        finally:
            profile = wp.stop_execution_profile()
        after = wp.device_stats(self.device)
        self.assertEqual(sum(row["path_sequence"] for row in profile.values()), 10)
        self.assertEqual(sum(row["dispatches"] for row in profile.values()),
                         after["dispatches"] - before["dispatches"])
        self.assertEqual(after["d2h_count"], before["d2h_count"])
        self.assertEqual(after["synchronizations"], before["synchronizations"])
        np.testing.assert_array_equal(a.numpy(), [13.] * 32)
        indices.assign(order + 1)
        with self.assertRaises(ValueError):
            wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(a.numpy(), [13.] * 32)
        np.testing.assert_array_equal(b.numpy(), [12.] * 32)
        indices.assign(order[::-1].copy())
        a.assign(order.astype(np.float64))
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(a.numpy(), order + 10.)

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    def test_sequence_strided_inputs(self):
        values = np.arange(64, dtype=np.float64).reshape(2, 32)
        order = np.arange(64, dtype=np.int32).reshape(2, 32)
        src = wp.array(values, device=self.device)
        indices = wp.array(order, device=self.device)
        out = wp.zeros(32, dtype=wp.float64, device=self.device)
        args = [src.transpose(), indices.transpose(), out]
        with wp.ScopedCapture(device=self.device) as cap:
            for _ in range(8):
                wp.launch(gather_column, 32, inputs=args, device=self.device)
        for delta in (0., 9.):
            src.assign(values + delta)
            out.zero_()
            # A stale range first runs checked, then records on the next
            # launch. Only a third, unchanged launch is guaranteed to replay.
            wp.capture_launch(cap.graph)
            np.testing.assert_array_equal(out.numpy(), (values[1] + delta) * 8)
            wp.capture_launch(cap.graph)
            before = wp.graph_stats()
            wp.capture_launch(cap.graph)
            self.assertGreater(wp.graph_stats()["sequence_replays"], before["sequence_replays"])
            np.testing.assert_array_equal(out.numpy(), (values[1] + delta) * 24)
        # A changed index invalidates the packed input and the access proof.
        indices.assign(order + 1)
        with self.assertRaises(ValueError):
            wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(out.numpy(), (values[1] + 9.) * 24)
        indices.assign(order[:, ::-1].copy())
        out.zero_()
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(out.numpy(), (values[1, ::-1] + 9.) * 8)

    def test_strided_sequence_writer_publishes_every_step(self):
        values = np.arange(64, dtype=np.float64).reshape(2, 32)
        src = wp.array(values, device=self.device)
        indices = wp.array(np.arange(64, dtype=np.int32).reshape(2, 32), device=self.device)
        out = wp.zeros(32, dtype=wp.float64, device=self.device)
        writer = src.transpose()
        reader = src.transpose()
        order = indices.transpose()
        with wp.ScopedCapture(device=self.device) as cap:
            for _ in range(6):
                wp.launch(shift_column, 32, inputs=[writer], device=self.device)
                wp.launch(gather_column, 32, inputs=[reader, order, out], device=self.device)
        for step in (6, 12, 18):
            wp.capture_launch(cap.graph)
            np.testing.assert_array_equal(src.numpy()[1], values[1] + step)
            np.testing.assert_array_equal(out.numpy(), values[1] * step + step * (step + 1) // 2)

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    def test_sequence_publishes_before_switching_to_parent(self):
        data = np.arange(40, dtype=np.float64)
        parent = wp.array(data, device=self.device)
        window = parent[3:35]
        ones = wp.array(np.ones(32), device=self.device)
        out = wp.zeros(40, dtype=wp.float64, device=self.device)
        with wp.ScopedCapture(device=self.device) as cap:
            for _ in range(8):
                wp.launch(add_lane, 32, inputs=[ones, window], device=self.device)
            for _ in range(8):
                wp.launch(add_lane, 40, inputs=[parent, out], device=self.device)
        for step in (1, 2, 3):
            out.zero_()
            before = wp.graph_stats()
            wp.capture_launch(cap.graph)
            if step == 3:
                self.assertGreaterEqual(wp.graph_stats()["sequence_replays"] - before["sequence_replays"], 2)
            expected = data.copy()
            expected[3:35] += 8 * step
            np.testing.assert_array_equal(parent.numpy(), expected)
            np.testing.assert_array_equal(out.numpy(), expected * 8)

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    @unittest.skipIf(os.getenv("GPU_EXECUTION_INDIRECT") == "off", "requires indirect grids")
    def test_indirect_iteration(self):
        indices = wp.array(np.arange(32, dtype=np.int32), device=self.device)
        parent = wp.array(np.r_[np.zeros(32), -9., -8., -7.], device=self.device)
        a = parent[:32]
        b = wp.zeros_like(a)
        flag = wp.zeros(1, dtype=wp.int32, device=self.device)

        def body():
            for _ in range(3):
                wp.launch(advance, 32, inputs=[a, indices, b, 1.], device=self.device)
                wp.launch(advance, 32, inputs=[b, indices, a, 1.], device=self.device)
            wp.launch(update_flag, 1, inputs=[a, flag], device=self.device)

        with wp.ScopedCapture(device=self.device) as cap:
            wp.capture_while(flag, body)
        flag.fill_(1)
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(a.numpy(), [60.] * 32)
        a.fill_(5.)
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(a.numpy(), [5.] * 32)
        flag.fill_(1)
        before = wp.device_stats(self.device)
        wp.capture_launch(cap.graph)
        after = wp.device_stats(self.device)
        np.testing.assert_array_equal(a.numpy(), [65.] * 32)
        np.testing.assert_array_equal(parent.numpy(), [65.] * 32 + [-9., -8., -7.])
        self.assertGreater(after["indirect_submissions"], before["indirect_submissions"])
        if os.getenv("GPU_EXECUTION_INDIRECT_BATCH") == "1":
            self.assertEqual(after["d2h_count"] - before["d2h_count"], 10)
        else:
            self.assertLess(after["d2h_count"] - before["d2h_count"], 10)
        # The cached body must observe the refreshed predicate on each
        # iteration, even when convergence is partway through a batch.
        for interval in (1, 4, 32):
            with patch.dict(os.environ, GPU_EXECUTION_INDIRECT_BATCH=str(interval)):
                a.fill_(5.)
                flag.fill_(1)
                predicates = wp.device_stats(self.device)["predicate_dispatches"]
                start = wp.graph_stats()["condition_reads"]
                wp.capture_launch(cap.graph)
                polls = wp.graph_stats()["condition_reads"] - start
                self.assertEqual(polls, (10 + interval - 1) // interval)
                refreshes = wp.device_stats(self.device)["predicate_dispatches"] - predicates
                self.assertEqual(refreshes, interval * polls)
                np.testing.assert_array_equal(a.numpy(), [65.] * 32)
        # A recorded loop owns its grids and its predicate. Replaying
        # with changing values must not retain fresh allocations.
        with patch.dict(os.environ, GPU_EXECUTION_INDIRECT_BATCH="4"):
            wp.synchronize_device(self.device)
            live = wp.device_stats(self.device)["allocated_bytes"]
            captures = wp.graph_stats()["sequence_captures"]
            for index in range(64):
                initial = 54. + (index % 5)
                a.fill_(initial)
                flag.fill_(1)
                wp.capture_launch(cap.graph)
            np.testing.assert_array_equal(a.numpy(), [initial + 6.] * 32)
            self.assertEqual(wp.graph_stats()["sequence_captures"], captures)
            self.assertEqual(wp.device_stats(self.device)["allocated_bytes"], live)
        with patch.dict(os.environ, GPU_EXECUTION_INDIRECT_BATCH="0"):
            flag.fill_(1)
            with self.assertRaisesRegex(ValueError, "INDIRECT_BATCH"):
                wp.capture_launch(cap.graph)
            flag.zero_()
        np.testing.assert_array_equal(a.numpy(), [initial + 6.] * 32)
        # Rewarm if the interrupted replay dropped the cached block.
        a.fill_(5.)
        flag.fill_(1)
        wp.capture_launch(cap.graph)
        indices.assign(np.arange(32, dtype=np.int32) + 1)
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(a.numpy(), [65.] * 32)
        flag.fill_(1)
        with self.assertRaises(ValueError):
            wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(a.numpy(), [65.] * 32)
        np.testing.assert_array_equal(parent.numpy(), [65.] * 32 + [-9., -8., -7.])

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    @unittest.skipIf(os.getenv("GPU_EXECUTION_INDIRECT") == "off", "requires indirect grids")
    def test_conditional_offsets_and_copies(self):
        n = 32
        root = wp.array(np.arange(n + 5, dtype=np.float64), device=self.device)
        window = root[3:3 + n]
        source = wp.zeros(n, dtype=wp.float64, device=self.device)
        scratch = wp.zeros_like(source)
        flag = wp.zeros(1, dtype=wp.int32, device=self.device)

        def work():
            scratch.zero_()
            wp.copy(window, source)
            wp.launch(double_values, n, inputs=[window, scratch], device=self.device)
            wp.copy(window, scratch)
            source.fill_(-5.)
            wp.launch(double_values, n, inputs=[window, scratch], device=self.device)
            wp.launch(update_flag, 1, inputs=[scratch, flag], device=self.device)

        with wp.ScopedCapture(device=self.device) as cap:
            wp.capture_if(flag, work)
        for k in (1., 7., 23.):
            source.fill_(k)
            flag.fill_(1)
            wp.capture_launch(cap.graph)
            expected = np.arange(n + 5, dtype=np.float64)
            expected[3:3 + n] = 2. * k
            np.testing.assert_array_equal(root.numpy(), expected)
            np.testing.assert_array_equal(window.numpy(), expected[3:3 + n])
            np.testing.assert_array_equal(source.numpy(), np.full(n, -5.))
            np.testing.assert_array_equal(scratch.numpy(), np.full(n, 4. * k))
        root.fill_(13.)
        source.fill_(11.)
        scratch.fill_(9.)
        flag.zero_()
        before = wp.graph_stats()
        wp.capture_launch(cap.graph)
        after = wp.graph_stats()
        if os.getenv("GPU_EXECUTION_SEQUENCES") == "on":
            self.assertGreater(after["indirect_branches"], before["indirect_branches"])
            self.assertEqual(after["condition_reads"], before["condition_reads"])
        else:
            self.assertEqual(after["condition_reads"], before["condition_reads"] + 1)
        np.testing.assert_array_equal(root.numpy(), np.full(n + 5, 13.))
        np.testing.assert_array_equal(source.numpy(), np.full(n, 11.))
        np.testing.assert_array_equal(scratch.numpy(), np.full(n, 9.))
        self.assertEqual(flag.numpy()[0], 0)

    @unittest.skipIf(os.getenv("GPU_EXECUTION_INDIRECT") == "off", "requires indirect grids")
    @patch.dict(os.environ, GPU_EXECUTION_SEQUENCES="on")
    def test_fresh_indirect_grids_do_not_execute_the_body_during_capture(self):
        # Each new sequence needs a different shape table and private
        # grids. A warmup that runs the body would double an increment.
        sizes = (33, 257, 523, 1025, 1301, 2083, 3077)
        pairs = []
        for size in sizes:
            src = wp.array(np.full(size, 3.), device=self.device)
            pairs.append((src, wp.zeros_like(src)))
        flag = wp.zeros(1, dtype=wp.int32, device=self.device)

        def increment():
            for n, (source, result) in zip(sizes, pairs):
                wp.launch(add_lane, n, inputs=[source, result], device=self.device)
            wp.launch(update_flag, 1, inputs=[pairs[0][1], flag], device=self.device)

        with wp.ScopedCapture(device=self.device) as cap:
            wp.capture_if(flag, increment)
        expected = 0.
        for enabled in (1, 1, 0, 1, 0):
            before = wp.graph_stats()
            flag.fill_(enabled)
            wp.capture_launch(cap.graph)
            expected += 3. * enabled
            for n, (_, result) in zip(sizes, pairs):
                np.testing.assert_array_equal(result.numpy(), np.full(n, expected))
            if not enabled:
                after = wp.graph_stats()
                self.assertEqual(after["condition_reads"], before["condition_reads"])
                self.assertGreater(after["indirect_branches"], before["indirect_branches"])

    @unittest.skipIf(os.getenv("GPU_EXECUTION_SEQUENCES") == "off", "requires sequence cache")
    def test_repeated_scalar_proof(self):
        src = wp.array(np.array([4., 8.]), device=self.device)
        dst = wp.zeros(1, dtype=wp.float64, device=self.device)
        index = wp.zeros(1, dtype=wp.int32, device=self.device)
        with wp.ScopedCapture(device=self.device) as cap:
            for value in range(6):
                wp.launch(advance, 1, inputs=[src, index, dst, float(value)], device=self.device)
        index.fill_(1)
        wp.capture_launch(cap.graph)
        before = wp.graph_stats()
        index.fill_(1)
        wp.capture_launch(cap.graph)
        self.assertGreater(wp.graph_stats()["sequence_replays"], before["sequence_replays"])
        self.assertEqual(dst.numpy()[0], 13.)
        index.fill_(0)
        wp.capture_launch(cap.graph)
        self.assertGreater(wp.graph_stats()["sequence_invalidations"], before["sequence_invalidations"])
        self.assertEqual(dst.numpy()[0], 9.)
        index.assign(np.array([2], dtype=np.int32))
        with self.assertRaises(ValueError):
            wp.capture_launch(cap.graph)
        self.assertEqual(dst.numpy()[0], 9.)
        index.fill_(0)
        self.assertEqual(index.numpy()[0], 0)

    def test_unchanged_index_refresh(self):
        ids = np.arange(31, dtype=np.int32)
        indices = wp.zeros(31, dtype=wp.int32, device=self.device)
        indices.assign(ids)
        src = wp.array(ids.astype(np.float64), device=self.device)
        dst = wp.zeros_like(src)
        with wp.ScopedCapture(device=self.device) as cap:
            for shift in range(6):
                wp.launch(advance, 31, inputs=[src, indices, dst, float(shift)], device=self.device)
        wp.capture_launch(cap.graph)
        before = wp.device_stats(self.device)
        indices.assign(ids.copy())
        after = wp.device_stats(self.device)
        self.assertEqual(after["h2d_count"], before["h2d_count"])
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(dst.numpy(), ids + 5.)
        indices.fill_(3)
        indices.assign(ids)
        np.testing.assert_array_equal(indices.numpy(), ids)
        ids[-1] = 31
        indices.assign(ids)
        with self.assertRaises(ValueError):
            wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(dst.numpy(), np.arange(31) + 5.)

    @unittest.skipUnless(os.getenv("GPU_EXECUTION_SWEEPS") == "on", "requires alternating sweeps")
    def test_alternating_colors(self):
        n = 37
        red = np.arange(0, 2 * n, 2, dtype=np.int32)
        even = wp.array(red, device=self.device)
        odd = wp.array(red + 1, device=self.device)
        neighbors = wp.array(np.arange(2 * n, dtype=np.int32) ^ 1, device=self.device)
        state = wp.zeros(2 * n, dtype=wp.float64, device=self.device)
        with wp.ScopedCapture(device=self.device) as cap:
            for _ in range(5):
                for phase in (even, odd):
                    wp.launch(relax, n, inputs=[state, neighbors, phase], device=self.device)
        wp.capture_launch(cap.graph)
        for start in (1., 2.):
            data = np.arange(2 * n, dtype=np.float64) * start
            state.assign(data)
            before = wp.graph_stats()
            wp.capture_launch(cap.graph)
            after = wp.graph_stats()
            self.assertEqual(after["sequence_dispatches"] - before["sequence_dispatches"], 1)
            data[::2] = data[1::2] + 9.
            data[1::2] += 10.
            np.testing.assert_array_equal(state.numpy(), data)
        red[0] = 2 * n
        even.assign(red)
        with self.assertRaises(ValueError):
            wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(state.numpy(), data)

    def test_transpose_revisions(self):
        data = np.arange(55, dtype=np.float64).reshape(5, 11)
        root = wp.array(data, device=self.device)
        view = root.transpose()
        other = root.transpose()
        np.testing.assert_array_equal(view.numpy(), data.T)
        before = wp.device_stats(self.device)
        np.testing.assert_array_equal(view.numpy(), data.T)
        after = wp.device_stats(self.device)
        self.assertEqual(after["dispatches"], before["dispatches"])
        other.fill_(-3.)
        np.testing.assert_array_equal(view.numpy(), np.full((11, 5), -3.))
        root.assign(data)
        np.testing.assert_array_equal(view.numpy(), data.T)
        row = view[4]
        row.fill_(5.)
        expected = data.copy()
        expected[:, 4] = 5.
        np.testing.assert_array_equal(view.numpy(), expected.T)
        np.testing.assert_array_equal(root.numpy(), expected)

    def test_conditional_maximum(self):
        a = wp.array(np.ones(513), device=self.device)
        status = wp.zeros(4, dtype=wp.float64, device=self.device)
        with wp.ScopedCapture(device=self.device) as cap:
            wp.launch(guarded_shift, 513, inputs=[a, status], device=self.device)
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(status.numpy(), [0., 0., 0., 0.])
        for prior, expected in ((0., 1.), (3., 3.)):
            inputs = np.arange(513, dtype=np.float64)
            inputs[[7, 126, 512]] = -1.
            a.assign(inputs)
            status.fill_(prior)
            before = wp.device_stats(self.device)
            wp.capture_launch(cap.graph)
            after = wp.device_stats(self.device)
            if os.environ.get("GPU_EXECUTION_STRUCTURED_SHADER") not in ("0", "1", "auto"):
                self.assertEqual(after["d2h_count"], before["d2h_count"])
                self.assertGreater(after["replay_hits"], before["replay_hits"])
            np.testing.assert_array_equal(status.numpy(), [prior, prior, expected, prior])
            np.testing.assert_array_equal(a.numpy(), np.where(inputs < 0., inputs, inputs + 7.))
        a.fill_(1.)
        wp.launch(invalid_shift, 513, inputs=[a, status], device=self.device)
        a.assign(inputs)
        with self.assertRaises(ValueError):
            wp.launch(invalid_shift, 513, inputs=[a, status], device=self.device)
        np.testing.assert_array_equal(a.numpy(), inputs)
        np.testing.assert_array_equal(status.numpy(), [3., 3., 3., 3.])

    @patch.dict(os.environ, GPU_EXECUTION_TRANSACTIONS="on",
                GPU_EXECUTION_STRUCTURED_SHADER="large")
    def test_checked_graph_batch_retries_at_the_original_failure(self):
        device = self.device
        n = 513
        src = wp.array(np.ones(n), dtype=wp.float64, device=device)
        out = wp.zeros_like(src)
        result = wp.zeros_like(src)
        status = wp.zeros(4, dtype=wp.float64, device=device)
        with wp.ScopedCapture(device=device) as graph:
            wp.launch(add_lane, n, inputs=[src, out], device=device)
            wp.launch(invalid_shift, n, inputs=[out, status], device=device)
            wp.launch(double_values, n, inputs=[out, result], device=device)

        before = wp.device_stats(device)["d2h_count"]
        counts = wp.graph_stats()
        wp.capture_launch(graph.graph)
        self.assertEqual(wp.graph_stats()["transaction_batches"] - counts["transaction_batches"], 1)
        self.assertEqual(wp.graph_stats()["transaction_launches"] - counts["transaction_launches"], 3)
        self.assertEqual(wp.device_stats(device)["d2h_count"] - before, 1)
        np.testing.assert_array_equal(out.numpy(), np.full(n, 8.))
        np.testing.assert_array_equal(result.numpy(), np.full(n, 16.))
        # The last worker fails after earlier workers have updated scratch.
        changed = np.ones(n)
        changed[-1] = -11.
        src.assign(changed)
        with self.assertRaises(ValueError):
            wp.capture_launch(graph.graph)
        self.assertEqual(wp.graph_stats()["transaction_retries"] - counts["transaction_retries"], 1)
        np.testing.assert_array_equal(out.numpy(), 8. + changed)
        np.testing.assert_array_equal(result.numpy(), np.full(n, 16.))
        np.testing.assert_array_equal(status.numpy(), np.zeros(4))
        src.fill_(4.)
        wp.capture_launch(graph.graph)
        np.testing.assert_array_equal(result.numpy(), (19. + changed)*2.)

    @patch.dict(os.environ, GPU_EXECUTION_TRANSACTIONS="on",
                GPU_EXECUTION_STRUCTURED_SHADER="large")
    def test_transaction_splits_at_reinterpretation(self):
        device = self.device
        n = 9
        src = wp.array(np.ones(n), dtype=wp.float64, device=device)
        a = wp.zeros_like(src)
        b = wp.zeros_like(src)
        words = b.view(dtype=wp.vec2i)
        with wp.ScopedCapture(device=device) as graph:
            wp.launch(add_lane, n, inputs=[src, a], device=device)
            wp.launch(double_values, n, inputs=[a, b], device=device)
            wp.launch(update_pair, 1, inputs=[src, words], device=device)
        before = wp.graph_stats()
        wp.start_execution_profile()
        try:
            wp.capture_launch(graph.graph)
        finally:
            profile = wp.stop_execution_profile()
        self.assertEqual(wp.graph_stats()["transaction_launches"] - before["transaction_launches"], 2)
        self.assertEqual(sum(row.get("transaction_layout_change", 0)
                             for row in profile.values()), 1)
        expected = np.full(n, 2.).view(np.int32).reshape(n, 2)
        expected[0] = [1, 73]
        np.testing.assert_array_equal(words.numpy(), expected)
        src.fill_(70.)
        wp.capture_launch(graph.graph)
        expected = np.full(n, 142.).view(np.int32).reshape(n, 2)
        expected[0] = [0, 73]
        np.testing.assert_array_equal(words.numpy(), expected)

    def test_nested(self):
        flag = wp.zeros(1, dtype=wp.int32, device=self.device)
        out = wp.zeros(3, dtype=wp.float64, device=self.device)
        src = wp.zeros_like(out)
        stage = wp.zeros_like(out, device="cpu", pinned=True)

        def step():
            out.fill_(7.)
            flag.zero_()

        def invalid():
            wp.launch(double_values, 4, inputs=[src, out], device=self.device)

        def body():
            wp.capture_if(flag, step)
            for _ in range(4):
                wp.capture_if(flag, invalid)

        with wp.ScopedCapture(device=self.device) as cap:
            wp.capture_while(flag, body)
            wp.copy(stage, out)
        before = wp.graph_stats()
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(stage.numpy(), [0.] * 3)
        flag.fill_(1)
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(stage.numpy(), [7.] * 3)
        self.assertEqual(wp.graph_stats()["replays"] - before["replays"], 2)
        with wp.ScopedCapture(device=self.device) as bad:
            wp.capture_if(flag, invalid)
        flag.fill_(1)
        with self.assertRaises(ValueError):
            wp.capture_launch(bad.graph)
        np.testing.assert_array_equal(out.numpy(), [7.] * 3)


if __name__ == "__main__":
    unittest.main()
