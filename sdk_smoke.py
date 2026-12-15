"""Optional offline SDK test using a tiny randomly initialized Qwen3-Next model."""
from pathlib import Path
import tempfile
import threading

import torch

from frustum_serve import Service
from qwen_next_chat import QwenNext, qwen_prompt
from qwen_next_parity import save_checkpoint, tiny_config


@torch.inference_mode()
def main():
    from openai import OpenAI
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

    torch.manual_seed(0)
    config = tiny_config(Qwen3NextConfig)
    ref = Qwen3NextForCausalLM(config).eval()
    vocab = {f't{i}': i for i in range(config.vocab_size)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token='t0'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        weights = save_checkpoint(ref, config, folder, torch.float32)
        dense = sum(v.numel() * v.element_size() for k, v in weights.items()
                    if '.mlp.experts.' not in k and k != 'model.embed_tokens.weight')
        one = 3 * config.hidden_size * config.moe_intermediate_size * 4
        engine = QwenNext(folder, dense + 7 * one, 40 * one, device='cpu')
        try:
            with Service(0, 'local-test', 'qwen-next', engine, tok, qwen_prompt, [], 128) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    url = f'http://127.0.0.1:{server.server_port}/v1'
                    with OpenAI(api_key='local-test', base_url=url, timeout=30, max_retries=0) as client:
                        model = client.models.list().data[0].id
                        params = dict(model=model, messages=[dict(role='user', content='t1 t2 t3')],
                                      max_tokens=8, temperature=0)
                        result = client.chat.completions.create(**params)
                        with client.chat.completions.create(**params, stream=True) as stream:
                            text = ''.join(c.choices[0].delta.content or '' for c in stream)
                        assert text and text == result.choices[0].message.content
                        assert result.usage.completion_tokens == 8
                        with server.busy:
                            assert not engine.tokens and not engine.kv
                        print('SDK discovery, chat, streaming and cleanup passed on CPU.')
                finally:
                    server.shutdown()
                    thread.join()
        finally:
            engine.close()


if __name__ == '__main__':
    main()
