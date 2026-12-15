"""Local single-user Qwen service, with a subset of OpenAI Chat Completions."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import uuid

import torch

from frustum_runtime import Sampler

FIELDS = {'model', 'messages', 'temperature', 'top_p', 'seed', 'max_tokens',
          'max_completion_tokens', 'stream', 'n', 'user'}
BODY_LIMIT = 256 * 1024


class InvalidRequest(ValueError):
    pass


def validate(body, name):
    if not isinstance(body, dict) or body.get('model') != name:
        raise InvalidRequest('Choose the model listed by GET /v1/models.')
    if body.keys() - FIELDS or body.get('n', 1) != 1:
        raise InvalidRequest('Only single text completions and documented parameters are supported.')
    messages = body.get('messages')
    if not isinstance(messages, list) or not 1 <= len(messages) <= 256:
        raise InvalidRequest('Provide between 1 and 256 messages.')
    for msg in messages:
        if (not isinstance(msg, dict) or set(msg) != {'role', 'content'}
                or msg['role'] not in ('system', 'assistant', 'user')
                or not isinstance(msg['content'], str)):
            raise InvalidRequest('Expected system, assistant or user messages with text content.')
        try:
            msg['content'].encode('utf-8')
        except UnicodeError:
            raise InvalidRequest('Invalid Unicode in content.') from None
    if 'max_tokens' in body and 'max_completion_tokens' in body:
        raise InvalidRequest('Provide only one token limit.')
    limit = body.get('max_completion_tokens', body.get('max_tokens', 128))
    if type(limit) is not int or limit < 1 or type(body.get('stream', False)) is not bool:
        raise InvalidRequest('Expected a positive integer token limit and a boolean stream flag.')
    temp, top_p, seed = body.get('temperature', 0), body.get('top_p', 1), body.get('seed')
    if (type(temp) not in (int, float) or not 0 <= temp <= 2
            or type(top_p) not in (int, float) or not 0 < top_p <= 1
            or (seed is not None and (type(seed) is not int or not 0 <= seed < 2**63))):
        raise InvalidRequest('Invalid temperature, top_p or seed.')
    return limit


class Service(ThreadingHTTPServer):
    # Wait for the active generator before closing the weight cache.
    daemon_threads = False

    def __init__(self, port, key, name, model, tokenizer, template, eos, context):
        if not key or not key.isascii() or not key.isprintable() or key.strip() != key:
            raise ValueError('Set FRUSTUM_API_KEY to a nonempty printable ASCII secret.')
        self.auth = ('Bearer ' + key).encode()
        self.name, self.model, self.tokenizer = name, model, tokenizer
        self.template, self.eos, self.context = template, set(eos), context
        self.busy = threading.Lock()
        super().__init__(('127.0.0.1', port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 30
    server_version = 'Frustum'
    sys_version = ''

    def log_message(self, *args):
        pass  # Do not log request lines or bodies.

    def reply(self, status, data):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status, message):
        self.reply(status, {'error': {'message': message, 'code': status,
                                     'type': 'server_error' if status >= 500 else 'invalid_request_error'}})

    def authenticated(self):
        auth = self.headers.get('Authorization', '').encode('latin-1')
        if not hmac.compare_digest(auth, self.server.auth):
            self.error(401, 'Invalid bearer key.')
            return False
        return True

    def do_GET(self):
        if not self.authenticated():
            return
        if self.path == '/frustum/stats':
            svc = self.server
            if not svc.busy.acquire(blocking=False):
                return self.error(429, 'Wait for the current generation to finish.')
            try:
                metrics = svc.model.metrics()
                fields = ('gpu_hits', 'host_hits', 'disk_reads', 'payload_bytes_read',
                          'gpu_bytes', 'gpu_budget_bytes', 'host_bytes', 'host_budget_bytes',
                          'host_policy', 'adaptive', 'packed_routes', 'speculative', 'prefetch_gate')
                summary = {field: metrics.get(field) for field in fields}
            finally:
                svc.busy.release()
            return self.reply(200, dict(model=svc.name, context=svc.context, cache=summary))
        if self.path != '/v1/models':
            return self.error(404, 'Unknown route.')
        self.reply(200, dict(object='list', data=[dict(id=self.server.name, object='model',
                                                       created=0, owned_by='local')]))

    def do_POST(self):
        if not self.authenticated():
            return
        if self.path != '/v1/chat/completions':
            return self.error(404, 'Unknown route.')
        if self.headers.get_content_type() != 'application/json':
            return self.error(415, 'Expected application/json.')
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if 'Transfer-Encoding' in self.headers or not 0 < size <= BODY_LIMIT:
                return self.error(413, 'Expected a fixed JSON body up to 256 KiB.')
            body = json.loads(self.rfile.read(size).decode('utf-8'))
        except (ValueError, RecursionError, TimeoutError):
            return self.error(400, 'Invalid request body.')
        svc = self.server
        if not svc.busy.acquire(blocking=False):
            return self.error(429, 'The local model is busy. Retry after the active request finishes.')
        self.streaming = False
        try:
            self.complete(body)
        except InvalidRequest as exc:
            self.error(400, str(exc))
        except (ConnectionError, TimeoutError):
            pass
        except Exception as exc:
            print(f'Generation failed ({type(exc).__name__}).', flush=True)
            if self.streaming:
                self.event({'error': {'message': 'Generation failed.'}})
            else:
                self.error(500, 'Generation failed.')
        finally:
            try:
                svc.model.reset()
            finally:
                svc.busy.release()

    def event(self, data):
        payload = json.dumps(data) if isinstance(data, dict) else data
        self.wfile.write(f'data: {payload}\n\n'.encode())

    @torch.inference_mode()
    def complete(self, body):
        svc = self.server
        limit = validate(body, svc.name)
        ids = svc.tokenizer.encode(svc.template(body['messages']), add_special_tokens=False).ids
        if not ids or len(ids) + limit > svc.context:
            raise InvalidRequest(f'Prompt plus completion must fit {svc.context} tokens.')
        meta = dict(id='chatcmpl-' + uuid.uuid4().hex, created=int(time.time()), model=svc.name)
        stream = body.get('stream', False)
        sent = ''

        def chunk(delta, finish=None):
            self.event(dict(meta, object='chat.completion.chunk',
                            choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        def emit(tokens, final=False):
            nonlocal sent
            text = svc.tokenizer.decode(tokens, skip_special_tokens=True)
            # A byte-level token can end partway through a UTF-8 character.
            if not final:
                text = text.rstrip('\ufffd')
            if not text.startswith(sent):
                raise RuntimeError('Tokenizer changed already emitted text')
            if len(text) > len(sent):
                chunk(dict(content=text[len(sent):]))
                sent = text

        if stream:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.streaming = True
            chunk(dict(role='assistant'))
        output, _ = svc.model.generate(ids, limit, Sampler.from_request(body), svc.eos,
                                       on_token=emit if stream else None)
        reason = 'length' if len(output) == limit else 'stop'
        if stream:
            emit(output, final=True)
            chunk({}, reason)
            self.event('[DONE]')
        else:
            text = svc.tokenizer.decode(output, skip_special_tokens=True)
            self.reply(200, dict(meta, object='chat.completion',
                                choices=[dict(index=0, message=dict(role='assistant', content=text),
                                              finish_reason=reason)],
                                usage=dict(prompt_tokens=len(ids), completion_tokens=len(output),
                                           total_tokens=len(ids) + len(output))))


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer
    from qwen_next_chat import budgets
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--engine', choices=('qwen-next', 'qwen4'), required=True)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--context', type=int, default=2048)
    parser.add_argument('--host-gib', default='auto')
    args = parser.parse_args()
    key = os.environ.get('FRUSTUM_API_KEY', '')
    if not key or not key.isascii() or not key.isprintable() or key.strip() != key:
        parser.error('Set FRUSTUM_API_KEY to a nonempty printable ASCII secret.')
    if not 1 <= args.port <= 65535 or not 1 <= args.context <= 2048:
        parser.error('Choose port 1–65535 and a context of 1–2048 tokens.')
    if not torch.cuda.is_available():
        parser.error('A CUDA PyTorch build and an NVIDIA GPU are required.')
    if args.engine == 'qwen4':
        from qwen4_chat import Qwen4 as Engine, qwen4_prompt as template, EOS, tokenizer_path
        path = tokenizer_path(args.model)
    else:
        from qwen_next_chat import QwenNext as Engine, qwen_prompt as template, EOS
        path = args.model / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(path))
    free, total = torch.cuda.mem_get_info()
    cap, weights, host = budgets(free, total, args.host_gib)
    if weights <= 0:
        parser.error('Insufficient free GPU memory.')
    torch.cuda.set_per_process_memory_fraction(min(cap / total, 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Engine(args.model, weights, host, cap_bytes=cap)
    try:
        context = min(args.context, getattr(model, 'max_context', args.context))
        with Service(args.port, key, args.engine, model, tokenizer, template, EOS, context) as server:
            print(f'Serving {args.engine} at http://127.0.0.1:{args.port}/v1', flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        model.close()


if __name__ == '__main__':
    main()
