"""Loopback integration tests. No GPU or model files required."""
from http.client import HTTPConnection
import json
import threading
from types import SimpleNamespace
import unittest

import torch
from frustum_serve import Service


class Engine:
    resets = 0
    fail = False

    def generate(self, ids, limit, sampler, eos, on_token=None):
        assert torch.is_inference_mode_enabled()
        if self.fail:
            raise RuntimeError('sensitive detail')
        tokens = []
        for i in range(min(3, limit)):
            tokens.append(i)
            if on_token:
                on_token(tokens)
        return tokens, 0.0

    def metrics(self):
        return dict(host_policy='lru', token_ids=[123], prompt='sensitive detail')

    def reset(self):
        self.resets += 1


class Tokenizer:
    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=[1, 2, 3])

    def decode(self, tokens, skip_special_tokens):
        return ['', 'Hello ', 'Hello \ufffd', 'Hello 🌍'][len(tokens)]


class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Service(0, 'fixture', 'qwen-next', Engine(), Tokenizer(), str, [4], 32)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path='/v1/chat/completions', key='fixture', **params):
        client = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            data = dict(model='qwen-next', messages=[dict(role='user', content='Hi')], max_tokens=4)
            data.update(params)
            get = path in ('/v1/models', '/frustum/stats')
            client.request('GET' if get else 'POST', path, None if get else json.dumps(data),
                           {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
            res = client.getresponse()
            return res.status, res.read().decode()
        finally:
            client.close()

    def test_models_and_auth(self):
        self.assertEqual(self.request('/v1/models', key='wrong')[0], 401)
        self.assertEqual(self.request(key='wrong')[0], 401)
        status, body = self.request('/v1/models')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['data'][0]['id'], 'qwen-next')
        self.assertEqual(self.server.server_address[0], '127.0.0.1')

    def test_stats(self):
        self.assertEqual(self.request('/frustum/stats', key='wrong')[0], 401)
        status, body = self.request('/frustum/stats')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['cache']['host_policy'], 'lru')
        self.assertNotIn('sensitive detail', body)
        self.assertNotIn('token_ids', body)

    def test_stream_and_json(self):
        status, body = self.request()
        self.assertEqual(status, 200)
        response = json.loads(body)
        self.assertEqual(response['usage']['total_tokens'], 6)
        status, body = self.request(stream=True)
        self.assertEqual(status, 200)
        lines = body.strip().split('\n\n')
        self.assertEqual(lines[-1], 'data: [DONE]')
        choices = [json.loads(line[6:])['choices'][0] for line in lines[:-1]]
        text = ''.join(c['delta'].get('content', '') for c in choices)
        self.assertEqual(text, 'Hello 🌍')
        self.assertEqual(text, response['choices'][0]['message']['content'])
        self.assertEqual(choices[-1]['finish_reason'], 'stop')
        self.assertEqual(json.loads(self.request(max_tokens=1)[1])['choices'][0]['finish_reason'], 'length')

    def test_limits(self):
        for params in [dict(messages=[]), dict(stream='true'), dict(temperature=float('nan')),
                       dict(max_tokens=30), dict(tools=[]), dict(seed=-1), dict(max_tokens=True),
                       dict(messages=[dict(role='user', content=['image'])])]:
            self.assertEqual(self.request(**params)[0], 400)
        with self.server.busy:
            self.assertEqual(self.request()[0], 429)

    def test_cleanup_on_error(self):
        model = self.server.model
        model.fail = True
        before = model.resets
        try:
            status, body = self.request()
            self.assertEqual(status, 500)
            self.assertNotIn('sensitive detail', body)
        finally:
            model.fail = False
        with self.server.busy:
            self.assertGreater(model.resets, before)
        self.assertEqual(self.request()[0], 200)
