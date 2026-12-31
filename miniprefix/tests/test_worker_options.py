import os
from pathlib import Path
import unittest
from unittest.mock import patch

from miniprefix.apps.generate import parse_args
from miniprefix.bindings.python.client import NativeEngine


class WorkerOptionsTests(unittest.TestCase):
    def test_sampling_protocol_and_greedy_compatibility(self):
        with patch.object(NativeEngine, "_start", return_value=True):
            engine = NativeEngine("worker", "model")
        engine.eos = 2
        with patch.object(engine, "_command") as command:
            engine.submit("plain", [5], 3)
            command.assert_called_with(["SUBMIT", 1, 3, 2, 1, 5])
            engine.submit("timed", [5], 3, timeout_ms=10, temperature=0.5, top_p=0)
            command.assert_called_with(["SUBMIT_TIMEOUT", 2, 3, 2, 10, 1, 5])
            engine.submit("sample", [5], 3, timeout_ms=10, temperature=0.5, top_p=0.9)
            command.assert_called_with(["SUBMIT_SAMPLE", 3, 3, 2, 10, 0.5, 0.9, 1, 5])
            for options in (dict(temperature=float("nan")), dict(temperature=2.1),
                            dict(top_p=True), dict(top_p=-1), dict(top_p=float("inf"))):
                with self.assertRaises(ValueError):
                    engine.submit("invalid", [5], **options)
            self.assertEqual(command.call_count, 3)

    def test_text_cli_forwards_only_explicit_worker_options(self):
        cli = ["--worker", "worker", "--model-dir", "model", "--prompt", "hello", "--json"]
        self.assertEqual(parse_args(cli)[1], {})
        _, options = parse_args(cli + ["--threads=3", "--affinity", "performance-first",
                                       "--cpu-policy", "adaptive", "--decode-target-us", "65000",
                                       "--latency-policy", "auto", "--history-ttl-ms", "0"])
        self.assertEqual(options, dict(threads=3, affinity="performance-first", cpu_policy="adaptive",
                                       decode_target_us=65000, latency_policy="auto", history_ttl_ms=0))

    def test_named_cpu_command(self):
        with patch.object(NativeEngine, "_start", return_value=True) as start:
            NativeEngine("worker", "my model", "cpu-w8a8", 256, threads=3, affinity="performance",
                         cpu_policy="adaptive", latency_policy="auto", decode_target_us=65000,
                         history_capacity=0, dense_kv_bytes=0)
        args, kwargs = start.call_args
        self.assertFalse(kwargs)
        argv, = args
        self.assertEqual(argv[0], str(Path("worker").resolve()))
        options = dict(zip(argv[1::2], argv[2::2]))
        self.assertEqual(len(argv), 1 + 2 * len(options))
        self.assertEqual(options["--model"], str(Path("my model").resolve()))
        self.assertEqual(options["--backend"], "cpu-w8a8")
        self.assertEqual(options["--context"], "256")
        self.assertEqual(options["--threads"], "3")
        self.assertEqual(options["--affinity"], "performance")
        self.assertEqual(options["--cpu-policy"], "adaptive")
        self.assertEqual(options["--latency-policy"], "auto")
        self.assertEqual(options["--decode-target-us"], "65000")
        self.assertEqual(options["--history-capacity"], "0")
        self.assertEqual(options["--dense-kv-bytes"], "0")

    def test_cuda_command(self):
        with patch.object(NativeEngine, "_start", return_value=True) as start:
            NativeEngine("worker", "model", "cuda-bf16", cuda_graphs=True)
        argv = start.call_args[0][0]
        self.assertIn("--cuda-graphs", argv)
        for name in ("threads", "affinity", "cpu-policy", "latency-policy", "decode-target-us"):
            self.assertNotIn("--" + name, argv)

    def test_invalid_arguments_before_launch(self):
        with patch.object(NativeEngine, "_start") as start:
            for invalid in (dict(threads=0), dict(threads=1025), dict(threads=True), dict(affinity="big"),
                            dict(cpu_policy="fixed"), dict(backend="cuda", threads=2),
                            dict(latency_policy="dynamic"), dict(latency_policy="joint", decode_target_us=0),
                            dict(latency_policy="fixed", decode_target_us=1),
                            dict(decode_target_us=-1), dict(decode_target_us=2**32)):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    NativeEngine("worker", "model", **invalid)
            start.assert_not_called()

    def test_old_worker_uses_child_environment_only(self):
        calls = []

        def launch(engine, argv, env=None):
            calls.append((argv, env))
            engine.last_stderr = "usage: miniprefix_worker MODEL cpu CONTEXT"
            return env is not None

        with patch.dict(os.environ, {"MINIPREFIX_AUTO_LATENCY": "1"}), patch.object(NativeEngine, "_start", launch):
            NativeEngine("worker", "model", "cpu-w8a8", cpu_policy="adaptive",
                         latency_policy="joint", decode_target_us=40000, dense_kv_bytes=72)
            self.assertEqual(os.environ["MINIPREFIX_AUTO_LATENCY"], "1")
            self.assertEqual(len(calls), 2)
            argv, env = calls[-1]
            self.assertEqual(argv[2:], ["cpu-w8a8", "512", "2", "32", "16", "16", "128", "0",
                                        "1024", "65536", "4096", "300000", "72"])
            self.assertEqual(env["MINIPREFIX_AUTO_LATENCY"], "0")
            self.assertEqual(env["MINIPREFIX_JOINT_LATENCY"], "1")
            self.assertEqual(env["MINIPREFIX_DECODE_TARGET_US"], "40000")
            self.assertEqual(env["MINIPREFIX_CPU_POLICY"], "adaptive")
            with self.assertRaisesRegex(RuntimeError, "legacy worker"):
                NativeEngine("worker", "model", threads=2)
            self.assertEqual(len(calls), 3)

    def test_model_errors_are_never_retried(self):
        with patch.object(NativeEngine, "last_stderr", "bad model", create=True), \
                patch.object(NativeEngine, "_start", return_value=False) as start:
            with self.assertRaisesRegex(RuntimeError, "bad model"):
                NativeEngine("worker", "model")
            start.assert_called_once()
