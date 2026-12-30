import unittest
from miniprefix.benchmarks.sustained import arrivals, window_metrics
from miniprefix.benchmarks.launch_gaps import summarize as summarize_gaps
from miniprefix.bindings.python.client import NativeEngine


class SustainedMeasurements(unittest.TestCase):
    def test_kernel_gaps_exclude_between_forward_waits(self):
        kernels = []
        for call in (0, 1):
            offset = call * 10000
            for name, start, end, api in [('embedding_kernel', 2, 12, 0),
                                         ('rms_kernel', 20, 30, 16), ('gemm', 32, 42, 24)]:
                kernels.append(dict(mode='logits', phase='decode4', call=call, stream=7, name=name,
                                    start_ns=offset+start, end_ns=offset+end, api_start_ns=offset+api,
                                    call_ns=60, d2h_ns=1, d2h_bytes=16))
        result, = summarize_gaps(kernels)
        self.assertEqual(result['calls'], 2)
        self.assertEqual(result['gap_pct'], 25)
        self.assertEqual(result['api_late_pct_of_gaps'], 40)

    def test_same_open_loop_schedule_across_cache_modes(self):
        prompts = [{'prompt_tokens': [1]}, {'prompt_tokens': [2]}]
        requests = arrivals(prompts, 10, 20, 9)
        self.assertEqual(requests, arrivals(prompts, 10, 20, 9))
        for i, request in enumerate(requests):
            self.assertTrue(i*50 <= request['arrival_ms'] < (i+1)*50)
            self.assertEqual(request['prompt_tokens'], prompts[i%2]['prompt_tokens'])

    def test_service_window_and_backlog(self):
        rows = [dict(arrival_ms=t, token_times_ms=times) for t, times in
                [(0, [4, 6]), (1, [5, 8]), (2, [7, 10])]]
        speed, queued = window_metrics(rows, 3, 9, 1)
        self.assertAlmostEqual(speed, 5000/6)
        self.assertAlmostEqual(queued, 5/6)
        # No arrival/completion inside the window. Count its trailing backlog.
        self.assertEqual(window_metrics(rows, 4, 5, 1), (1000, 1))

    def test_execution_timers_wire_format(self):
        engine = NativeEngine.__new__(NativeEngine)
        commands = []
        def respond(fields):
            commands.append(fields)
            return [4, 90, 60, 80, 1]
        engine._command = respond
        engine.set_execution_timing(True)
        self.assertEqual(engine.execution_stats(), dict(forwards=4, forward_download_ns=90,
                         host_forward_ns=60, stream_forward_ns=80, admission_plan_ns=1))
        self.assertEqual(commands, [['EXEC_TIMING', 1], ['EXEC_STATS']])
        engine._command = lambda _: []
        with self.assertRaises(RuntimeError):
            engine.execution_stats()

    def test_graph_counters(self):
        engine = NativeEngine.__new__(NativeEngine)
        engine._command = lambda fields: [2, 30] if fields == ["GRAPH_STATS"] else []
        self.assertEqual(engine.graph_stats(), dict(captures=2, launches=30))
        engine._command = lambda _: [2]
        with self.assertRaises(RuntimeError):
            engine.graph_stats()
        with self.assertRaises(ValueError):
            NativeEngine("worker", "model", backend="cpu", cuda_graphs=True)

    def test_schedule_counters(self):
        engine = NativeEngine.__new__(NativeEngine)
        engine._command = lambda fields: list(range(18)) if fields == ["SCHEDULING_STATS"] else []
        data = engine.scheduling_stats()
        self.assertEqual((data["joint"], data["mixed_ns"], data["last_execution_ns"]), (2, 9, 17))
        engine._command = lambda fields: [1, 2, 3]
        with self.assertRaises(RuntimeError):
            engine.scheduling_stats()

    def test_sampled_id_byte_count(self):
        engine = NativeEngine.__new__(NativeEngine)
        def respond(fields):
            self.assertEqual(fields, ['SAMPLE_BYTES'])
            return [16]
        engine._command = respond
        self.assertEqual(engine.sampled_id_downloaded_bytes(), 16)
        engine._command = lambda _: [16, 4]
        with self.assertRaises(RuntimeError):
            engine.sampled_id_downloaded_bytes()
