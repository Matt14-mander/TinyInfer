"""Loopback HTTP tests use no model weights or Transformers."""
import asyncio
import json
import sys
import threading
import unittest

if sys.version_info < (3, 9):
    raise unittest.SkipTest("The HTTP service requires Python 3.9+")
try:
    from aiohttp.test_utils import TestClient, TestServer
except ModuleNotFoundError:
    raise unittest.SkipTest("Install miniprefix/apps/requirements-serve.txt for HTTP tests")

from miniprefix.apps.serve import create_app, parse_args
from miniprefix.bindings.python.streams import NativeStreams


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [1, int(messages[-1]["content"])]

    def decode(self, tokens, **kwargs):
        return {(): "", (2,): "\ufffd", (2, 3): "你", (4,): "ok"}[tuple(tokens)]


class Engine:
    context = 64

    def __init__(self):
        self.pending = set()
        self.options = {}
        self.tokens = {}
        self.resume = threading.Event()
        self.resume.set()
        self.cancelled = []

    def submit(self, key, prompt, **options):
        if prompt[-1] == 9:
            raise RuntimeError("waiting queue full")
        self.pending.add(key)
        self.options[key] = options
        self.tokens[key] = [2, 3] if prompt[-1] == 2 else [4]

    def step(self):
        result = []
        for key in list(self.pending):
            token = self.tokens[key].pop(0)
            if token == 3 and not self.resume.wait(timeout=3):
                raise RuntimeError("stream did not start")
            reason = {2: None, 3: "eos", 4: "length"}[token]
            if reason:
                self.pending.remove(key)
            result.append(dict(request_id=key, token_id=token, finish_reason=reason))
        return result

    def cancel(self, key):
        self.pending.remove(key)
        self.cancelled.append(key)
        return []


class ServeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = Engine()
        self.client = TestClient(TestServer(create_app(self.engine, Tokenizer())))
        await self.client.start_server()

    async def asyncTearDown(self):
        self.engine.resume.set()
        await self.client.close()

    async def post(self, content="2", **kwargs):
        body = dict(model="miniprefix", messages=[dict(role="user", content=content)])
        return await self.client.post("/v1/chat/completions", json={**body, **kwargs})

    async def test_stream_starts_before_finish_and_buffers_incomplete_utf8(self):
        self.engine.resume.clear()
        response = await self.post(stream=True, max_tokens=2, temperature=0.7, top_p=0.9)
        self.assertEqual(response.content_type, "text/event-stream")
        first = await response.content.readline()
        self.engine.resume.set()
        lines = (first + await response.read()).decode().strip().split("\n\n")
        self.assertEqual(lines.pop(), "data: [DONE]")
        frames = [json.loads(line.removeprefix("data: ")) for line in lines]
        self.assertEqual(len({f["id"] for f in frames}), 1)
        self.assertTrue(all(f["object"] == "chat.completion.chunk" for f in frames))
        choices = [f["choices"][0] for f in frames]
        self.assertEqual([c["delta"] for c in choices],
                         [{"role": "assistant", "content": ""}, {"content": "你"}, {}])
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual(self.engine.options[frames[0]["id"]],
                         dict(max_new_tokens=2, temperature=0.7, top_p=0.9))

    async def test_parallel_responses_and_usage(self):
        a, b = await asyncio.gather(self.post(), self.post("4", max_completion_tokens=1))
        a, b = await a.json(), await b.json()
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(a["choices"][0]["message"]["content"], "你")
        self.assertEqual(b["choices"][0]["message"]["content"], "ok")
        self.assertEqual(b["choices"][0]["finish_reason"], "length")
        self.assertEqual(b["usage"], dict(prompt_tokens=2, completion_tokens=1, total_tokens=3))
        self.assertFalse(self.engine.pending)

    async def test_disconnect_while_step_is_reading(self):
        # Stop consuming while the first STEP is in flight. Its result must
        # be drained before CANCEL is sent on the same pipe.
        started = threading.Event()
        self.engine.resume.clear()
        step = self.engine.step

        def paused():
            started.set()
            self.engine.resume.wait(timeout=3)
            return step()

        self.engine.step = paused
        streams = NativeStreams(self.engine)
        async with streams.request("left", [1, 2]):
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
        self.engine.resume.set()
        await asyncio.wait_for(streams.task, 3)
        self.assertEqual(self.engine.cancelled, ["left"])
        self.assertFalse(self.engine.pending)

    async def test_rejections_are_json_before_stream_headers(self):
        for invalid in (dict(messages=[]), dict(messages=[{}]), dict(temperature=True),
                        dict(temperature=-1), dict(top_p=1.1), dict(max_tokens=63),
                        dict(max_tokens=0), dict(n=2), dict(tools=[])):
            response = await self.post(stream=True, **invalid)
            self.assertEqual(response.status, 400)
            self.assertEqual((await response.json())["error"]["type"], "invalid_request_error")
        self.assertEqual((await self.post(model="other")).status, 404)
        self.assertEqual((await self.post("9", stream=True)).status, 429)
        self.assertFalse(self.engine.options)

    async def test_thread_option(self):
        _, options = parse_args(["--worker", "native", "--model-dir", "model", "--threads=3"])
        self.assertEqual(options, {"threads": 3})
