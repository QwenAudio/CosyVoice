# Copyright (c) 2026 Alibaba Inc
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Text/speech interleaving schedule of Qwen2LM/CosyVoice3LM.inference_bistream with tiny random models."""
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from cosyvoice.llm.llm import CosyVoice3LM, Qwen2Encoder, Qwen2LM

SPEECH_TOKEN_SIZE = 30
MIX_RATIO = [5, 15]


def build_lm(lm_cls, vocab_size):
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024)
    encoder = Qwen2Encoder.__new__(Qwen2Encoder)
    torch.nn.Module.__init__(encoder)
    encoder.model = Qwen2ForCausalLM(config)

    def sampling(weighted_scores, decoded_tokens, top_k):
        # a speech token while eos is masked, eos once it is allowed (final decode); never fill_token by itself
        return lm.eos_token if weighted_scores[lm.eos_token] > -float('inf') and weighted_scores[SPEECH_TOKEN_SIZE] > -float('inf') else 0

    lm = lm_cls(16, 16, SPEECH_TOKEN_SIZE, encoder, sampling=sampling, mix_ratio=MIX_RATIO).eval()
    # record the length of every chunk fed to the LLM
    fed = []
    forward_one_step = lm.llm.forward_one_step

    def recording_forward_one_step(xs, masks, cache=None):
        fed.append(xs.size(1))
        return forward_one_step(xs, masks, cache=cache)
    lm.llm.forward_one_step = recording_forward_one_step
    return lm, fed


def run_bistream(lm, prompt_text, prompt_speech_len, text_len=20):
    text = torch.randint(0, 100, (1, text_len))
    prompt_speech_token = torch.randint(0, SPEECH_TOKEN_SIZE, (1, prompt_speech_len))
    return list(lm.inference_bistream((text[:, i:i + 1] for i in range(text_len)), prompt_text, torch.tensor([prompt_text.shape[1]]),
                                      prompt_speech_token, torch.tensor([prompt_speech_len]), torch.zeros(0, 192)))


@pytest.mark.parametrize('prompt_speech_len, expected_speech_before_fill', [(20, 10), (15, 0), (30, 0)])
def test_fill_token_follows_last_prompt_chunk(prompt_speech_len, expected_speech_before_fill):
    lm, fed = build_lm(Qwen2LM, vocab_size=128)
    # enough prompt text to consume every prompt speech chunk
    prompt_text = torch.randint(0, 100, (1, -(-prompt_speech_len // MIX_RATIO[1]) * MIX_RATIO[0] + 1))
    run_bistream(lm, prompt_text, prompt_speech_len)
    # fed[0] is the prompt, then one call per sampled speech token until fill_token makes room for the next text chunk
    first_text_chunk = next(i for i, n in enumerate(fed[1:], start=1) if n > 1)
    assert first_text_chunk - 1 == expected_speech_before_fill


def test_cosyvoice3_first_text_chunk_fed_with_instruct_and_no_prompt_speech():
    lm, fed = build_lm(CosyVoice3LM, vocab_size=151700)
    instruct = torch.tensor([[11, 12, 13, 151646]])  # instruct text ending with <|endofprompt|>
    run_bistream(lm, instruct, 0)
    # sos + instruct + first text chunk must be fed before any speech token is sampled
    assert fed[0] == 1 + instruct.shape[1] + MIX_RATIO[0]
