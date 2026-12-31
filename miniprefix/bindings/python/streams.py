"""Route one NativeEngine's batched events to independent async consumers."""
import asyncio
import logging
from contextlib import asynccontextmanager


async def _events(queue):
    while True:
        event = await queue.get()
        if "error" in event:
            raise event["error"]
        reason = event["finish_reason"]
        if reason not in (None, "eos", "length"):
            raise RuntimeError("generation failed")
        yield event["token_id"], "stop" if reason == "eos" else reason
        if reason:
            return


class NativeStreams:
    def __init__(self, engine):
        self.engine = engine
        self.queues = {}
        self.new = {}
        self.task = None
        self.failed = False

    @asynccontextmanager
    async def request(self, key, prompt, **options):
        if self.failed:
            raise RuntimeError("native worker unavailable")
        queue = self.queues[key] = asyncio.Queue()
        self.new[key] = (prompt, options)
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._drive())
        try:
            yield _events(queue)
        finally:
            self.new.pop(key, None)
            self.queues.pop(key, None)

    def _step(self, submissions, disconnected):
        # Only this task touches the pipe. Never cancel an in-flight STEP read.
        events = []
        for key in disconnected:
            events.extend(self.engine.cancel(key))
        for key, (prompt, options) in submissions.items():
            try:
                self.engine.submit(key, prompt, **options)
            except (ValueError, RuntimeError) as exc:
                events.append(dict(request_id=key, error=exc))
        if self.engine.pending:
            events.extend(self.engine.step())
        return events

    async def _drive(self):
        try:
            while self.new or self.engine.pending:
                submissions, self.new = self.new, {}
                disconnected = self.engine.pending - self.queues.keys()
                for event in await asyncio.to_thread(self._step, submissions, disconnected):
                    queue = self.queues.get(event["request_id"])
                    if queue is not None:
                        queue.put_nowait(event)
        except Exception:
            logging.exception("MiniPrefix worker failed")
            self.failed = True
            for queue in self.queues.values():
                queue.put_nowait(dict(error=RuntimeError("native worker unavailable")))

    async def close(self, app):
        self.queues.clear()
        self.new.clear()
        if self.task:
            await self.task
