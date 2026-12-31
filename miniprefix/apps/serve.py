"""Serve one local MiniPrefix model over OpenAI-style HTTP and SSE."""
import argparse
import json
import time
import uuid

from aiohttp import web

from miniprefix.apps.options import parse_worker_args
from miniprefix.bindings.python.client import NativeEngine, validate_sampling
from miniprefix.bindings.python.streams import NativeStreams


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="miniprefix")
    return parse_worker_args(parser, argv)


def chat_input(body, tokenizer, context):
    unsupported = body.keys() - {"model", "messages", "max_tokens", "max_completion_tokens",
                                 "stream", "n", "temperature", "top_p"}
    if unsupported:
        raise ValueError(f"unsupported parameters: {', '.join(sorted(unsupported))}")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or any(
        not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
        or not isinstance(m.get("content"), str) for m in messages
    ):
        raise ValueError("messages must contain system, user or assistant text messages")
    if type(body.get("stream", False)) is not bool:
        raise ValueError("stream must be a boolean")
    n = body.get("n", 1)
    if type(n) is not int or n != 1:
        raise ValueError("only n=1 is supported")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("specify only one output token limit")
    limit = body.get("max_tokens", body.get("max_completion_tokens", 32))
    if type(limit) is not int or limit < 1:
        raise ValueError("max_tokens must be a positive integer")
    temperature, top_p = body.get("temperature", 1.0), body.get("top_p", 1.0)
    validate_sampling(temperature, top_p)
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if not prompt or len(prompt) + limit > context:
        raise ValueError(f"prompt ({len(prompt)}) + max_tokens must fit context ({context})")
    return prompt, dict(max_new_tokens=limit, temperature=temperature, top_p=top_p)


def sse(payload):
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode()


def error(message, status=400):
    kind = {400: "invalid_request_error", 404: "invalid_request_error",
            429: "rate_limit_error", 503: "server_error"}[status]
    return web.json_response({"error": dict(message=message, type=kind)}, status=status)


def create_app(engine, tokenizer, model="miniprefix"):
    app = web.Application()
    streams = NativeStreams(engine)
    app.on_cleanup.append(streams.close)

    async def completions(request):
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=model)

        def chunk(delta, finish=None):
            return sse(dict(meta, object="chat.completion.chunk",
                            choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        try:
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                return error("expected a JSON object with a model name")
            if body["model"] != model:
                return error("Unknown model", 404)
            prompt, options = chat_input(body, tokenizer, engine.context)
        except ValueError as exc:
            return error(str(exc))

        response, tokens, text = None, [], ""
        try:
            async with streams.request(meta["id"], prompt, **options) as events:
                async for token, finish in events:
                    if token is not None:
                        tokens.append(token)
                    if not body.get("stream"):
                        continue
                    if response is None:
                        response = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                                               "Cache-Control": "no-cache",
                                                               "X-Accel-Buffering": "no"})
                        await response.prepare(request)
                        await response.write(chunk({"role": "assistant", "content": ""}))
                    decoded = tokenizer.decode(tokens, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)
                    # A UTF-8 character can span byte tokens. Wait for a complete prefix.
                    if decoded != text and (finish or not decoded.endswith("\ufffd")):
                        await response.write(chunk({"content": decoded[len(text):]}))
                        text = decoded
            if response is None:
                text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                choice = dict(index=0, message=dict(role="assistant", content=text), finish_reason=finish)
                usage = dict(prompt_tokens=len(prompt), completion_tokens=len(tokens),
                             total_tokens=len(prompt) + len(tokens))
                return web.json_response(dict(meta, object="chat.completion", choices=[choice], usage=usage))
            await response.write(chunk({}, finish))
        except (ValueError, RuntimeError) as exc:
            if response is None:
                if str(exc).startswith(("waiting queue full", "event capacity exhausted")):
                    return error("Worker queue is full", 429)
                return error("Generation failed", 503)
            await response.write(sse({"error": dict(message="Generation failed", type="server_error")}))
        await response.write_eof(b"data: [DONE]\n\n")
        return response

    app.router.add_post("/v1/chat/completions", completions)
    return app


def main():
    args, options = parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    with NativeEngine(args.worker, args.model_dir / "model.mpf", **options) as engine:
        web.run_app(create_app(engine, tokenizer, args.served_model_name), host=args.host,
                    port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
