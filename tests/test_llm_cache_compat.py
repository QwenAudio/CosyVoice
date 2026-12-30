import types

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from cosyvoice.llm.llm import CosyVoice3LM, Qwen2Encoder, Qwen2LM


def _build_tiny_encoder(vocab_size=32, hidden_size=32, dtype=torch.float32):
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    encoder = Qwen2Encoder.__new__(Qwen2Encoder)
    torch.nn.Module.__init__(encoder)
    encoder.model = Qwen2ForCausalLM(config).to(dtype).eval()
    return encoder


def _make_scripted_sampler(token_sequence):
    iterator = iter(token_sequence)

    def _sampling(weighted_scores, decoded_tokens, sampling):
        return next(iterator)

    return _sampling


class _MockTransformers4Cache:
    """Minimal stand-in for transformers 4.x DynamicCache (key_cache / value_cache)."""

    def __init__(self, key_cache, value_cache):
        self.key_cache = list(key_cache)
        self.value_cache = list(value_cache)

    def get_seq_length(self, layer_idx=0):
        return self.key_cache[layer_idx].shape[-2] if self.key_cache else 0


class _RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_cache = None
        self.seen_attention_mask = None

    def forward(self, inputs_embeds, attention_mask=None, past_key_values=None, **kwargs):
        self.seen_cache = past_key_values
        self.seen_attention_mask = attention_mask
        return types.SimpleNamespace(
            hidden_states=(inputs_embeds,),
            past_key_values=past_key_values,
        )


def test_forward_one_step_aligns_dynamic_cache_dtype_for_bf16():
    encoder = _build_tiny_encoder(dtype=torch.bfloat16)
    xs1 = torch.randn(1, 3, 32, dtype=torch.bfloat16)
    masks1 = torch.tril(torch.ones((1, 3, 3), dtype=torch.bool))

    _, cache = encoder.forward_one_step(xs1, masks=masks1, cache=None)
    if hasattr(cache, 'layers'):
        for layer in cache.layers:
            layer.keys = layer.keys.to(torch.float32)
            layer.values = layer.values.to(torch.float32)
    else:
        cache.key_cache = [k.to(torch.float32) for k in cache.key_cache]
        cache.value_cache = [v.to(torch.float32) for v in cache.value_cache]

    xs2 = torch.randn(1, 1, 32, dtype=torch.bfloat16)
    masks2 = torch.tril(torch.ones((1, 4, 4), dtype=torch.bool))
    out, new_cache = encoder.forward_one_step(xs2, masks=masks2, cache=cache)

    assert out.shape == (1, 1, 32)
    assert new_cache.get_seq_length() == 4
    if hasattr(new_cache, 'layers'):
        for layer in new_cache.layers:
            assert layer.keys.dtype == torch.bfloat16
            assert layer.values.dtype == torch.bfloat16
    else:
        for k, v in zip(new_cache.key_cache, new_cache.value_cache):
            assert k.dtype == torch.bfloat16
            assert v.dtype == torch.bfloat16


def test_forward_one_step_handles_uninitialized_layer_in_transformers5_cache():
    encoder = Qwen2Encoder.__new__(Qwen2Encoder)
    torch.nn.Module.__init__(encoder)
    recorder = _RecordingModel()
    encoder.model = recorder

    cache = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(keys=None, values=None),
            types.SimpleNamespace(
                keys=torch.randn(1, 2, 3, 8, dtype=torch.float32),
                values=torch.randn(1, 2, 3, 8, dtype=torch.float32),
            ),
        ]
    )
    xs = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    masks = torch.ones((1, 4, 4), dtype=torch.bool)

    encoder.forward_one_step(xs, masks=masks, cache=cache)

    assert recorder.seen_cache.layers[0].keys is None
    assert recorder.seen_cache.layers[0].values is None
    assert recorder.seen_cache.layers[1].keys.dtype == torch.bfloat16
    assert recorder.seen_cache.layers[1].values.dtype == torch.bfloat16


def test_forward_one_step_aligns_transformers4_key_value_cache_dtype():
    encoder = Qwen2Encoder.__new__(Qwen2Encoder)
    torch.nn.Module.__init__(encoder)
    recorder = _RecordingModel()
    encoder.model = recorder

    cache = _MockTransformers4Cache(
        key_cache=[torch.randn(1, 2, 3, 8, dtype=torch.float32)],
        value_cache=[torch.randn(1, 2, 3, 8, dtype=torch.float32)],
    )
    xs = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    masks = torch.ones((1, 4, 4), dtype=torch.bool)

    encoder.forward_one_step(xs, masks=masks, cache=cache)

    assert recorder.seen_cache.key_cache[0].dtype == torch.bfloat16
    assert recorder.seen_cache.value_cache[0].dtype == torch.bfloat16


def test_forward_one_step_aligns_legacy_tuple_cache_dtype():
    encoder = Qwen2Encoder.__new__(Qwen2Encoder)
    torch.nn.Module.__init__(encoder)
    recorder = _RecordingModel()
    encoder.model = recorder

    cache = (
        (
            torch.randn(1, 2, 3, 8, dtype=torch.float32),
            torch.randn(1, 2, 3, 8, dtype=torch.float32),
        ),
    )
    xs = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    masks = torch.ones((1, 4, 4), dtype=torch.bool)

    encoder.forward_one_step(xs, masks=masks, cache=cache)

    assert isinstance(recorder.seen_cache, tuple)
    assert recorder.seen_cache[0][0].dtype == torch.bfloat16
    assert recorder.seen_cache[0][1].dtype == torch.bfloat16


class _ModuloEmbedding(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return self.embedding(ids % self.embedding.num_embeddings)


def test_cosyvoice3_inference_bistream_works_with_transformers5_dynamic_cache():
    torch.manual_seed(0)
    speech_token_size = 16
    encoder = _build_tiny_encoder(vocab_size=32, hidden_size=32, dtype=torch.bfloat16)
    encoder.model.model.embed_tokens = _ModuloEmbedding(encoder.model.model.embed_tokens)

    eos_token = speech_token_size + 1
    # next_fill_index = (2 // 4 + 1) * 4 - 2 = 2, so Loop 1 samples 2 speech tokens
    # before forcing fill_token on step 3; Loop 2 (final decode) samples 2 speech tokens then eos_token.
    scripted_tokens = [1, 2, 3, 4, eos_token]
    lm = CosyVoice3LM(
        llm_input_size=32,
        llm_output_size=32,
        speech_token_size=speech_token_size,
        llm=encoder,
        sampling=_make_scripted_sampler(scripted_tokens),
        mix_ratio=[2, 4],
    ).to(torch.bfloat16).eval()

    # Include <|endofprompt|> (151646) followed by 2 prompt text tokens.
    prompt_text = torch.tensor([[1, 151646, 2, 3]], dtype=torch.long)
    prompt_text_len = torch.tensor([prompt_text.shape[1]], dtype=torch.int32)
    prompt_speech_token = torch.tensor([[0, 1]], dtype=torch.long)
    prompt_speech_token_len = torch.tensor([2], dtype=torch.int32)
    embedding = torch.zeros(1, 192, dtype=torch.bfloat16)

    def _text_stream():
        # Chunk 1 drains prompt_speech_token (consumes 2 text) and leaves 0 text in text_cache,
        # entering the streaming decode loop until fill_token.
        yield torch.tensor([[4]], dtype=torch.long)

    tokens = list(
        lm.inference_bistream(
            text=_text_stream(),
            prompt_text=prompt_text,
            prompt_text_len=prompt_text_len,
            prompt_speech_token=prompt_speech_token,
            prompt_speech_token_len=prompt_speech_token_len,
            embedding=embedding,
        )
    )
    assert tokens == [1, 2, 3, 4]


def test_qwen2lm_inference_bistream_supports_legacy_tuple_cache():
    speech_token_size = 16
    eos_token = speech_token_size
    fill_token = speech_token_size + 2
    seen_mask_lengths = []

    class _LegacyTupleEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = types.SimpleNamespace(
                model=types.SimpleNamespace(embed_tokens=torch.nn.Embedding(32, 16))
            )

        def forward_one_step(self, xs, masks, cache=None):
            seen_mask_lengths.append(masks.shape[1])
            prev_len = 0 if cache is None else cache[0][0].size(2)
            new_len = prev_len + xs.shape[1]
            new_cache = ((torch.zeros(1, 2, new_len, 4), torch.zeros(1, 2, new_len, 4)),)
            return xs, new_cache

    lm = Qwen2LM(
        llm_input_size=16,
        llm_output_size=16,
        speech_token_size=speech_token_size,
        llm=_LegacyTupleEncoder(),
        sampling=_make_scripted_sampler([1, fill_token, 2, eos_token]),
        mix_ratio=[2, 4],
    ).eval()

    prompt_text = torch.tensor([[1, 2]], dtype=torch.long)
    prompt_text_len = torch.tensor([2], dtype=torch.int32)
    prompt_speech_token = torch.tensor([[0, 1]], dtype=torch.long)
    prompt_speech_token_len = torch.tensor([2], dtype=torch.int32)
    embedding = torch.zeros(1, 192)

    def _text_stream():
        # Chunk 1 consumes 2 text + 2 prompt speech -> streaming loop emits [1, fill_token]
        # Remaining 1 text token stays in text_cache for the final decode loop -> emits [2, eos_token].
        yield torch.tensor([[3]], dtype=torch.long)

    tokens = list(
        lm.inference_bistream(
            text=_text_stream(),
            prompt_text=prompt_text,
            prompt_text_len=prompt_text_len,
            prompt_speech_token=prompt_speech_token,
            prompt_speech_token_len=prompt_speech_token_len,
            embedding=embedding,
        )
    )
    assert tokens == [1, 2]
    assert seen_mask_lengths == [5, 6, 9, 10]
