# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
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
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice, CosyVoice2, CosyVoice3
from cosyvoice.cli.model import CosyVoiceModel, CosyVoice2Model, CosyVoice3Model
from cosyvoice.flow.flow import MaskedDiffWithXvec, CausalMaskedDiffWithXvec, CausalMaskedDiffWithDiT
from cosyvoice.hifigan.generator import HiFTGenerator, CausalHiFTGenerator
from cosyvoice.llm.llm import TransformerLM, Qwen2LM, CosyVoice3LM
from cosyvoice.utils.class_utils import get_model_type


_LLM_INIT_CALLS = []


class _TinyLLMBase(nn.Module):
    def __init__(self, hidden=16):
        nn.Module.__init__(self)
        _LLM_INIT_CALLS.append(self.__class__.__name__)
        self.proj = nn.Linear(hidden, hidden)
        self.text_encoder = nn.Identity()
        self.llm = nn.Identity()

    def inference(self, text, text_len, prompt_text, prompt_text_len,
                  prompt_speech_token, prompt_speech_token_len, embedding, uuid=''):
        for tok in [10, 11, 12, 13, 14, 15]:
            yield tok


class _StubTransformerLM(TransformerLM):
    def __init__(self, hidden=16):
        _TinyLLMBase.__init__(self, hidden=hidden)

    inference = _TinyLLMBase.inference


class _StubQwen2LM(Qwen2LM):
    def __init__(self, pretrain_path='', hidden=16):
        _TinyLLMBase.__init__(self, hidden=hidden)
        self.pretrain_path = pretrain_path

    inference = _TinyLLMBase.inference


class _StubCosyVoice3LM(CosyVoice3LM):
    def __init__(self, pretrain_path='', hidden=16):
        _TinyLLMBase.__init__(self, hidden=hidden)
        self.pretrain_path = pretrain_path

    inference = _TinyLLMBase.inference


class _StubFlowV1(MaskedDiffWithXvec):
    def __init__(self):
        nn.Module.__init__(self)
        self.input_frame_rate = 50
        self.encoder = nn.Identity()
        self.weight = nn.Parameter(torch.ones(1))

    @torch.inference_mode()
    def inference(self, token, token_len, prompt_token, prompt_token_len,
                  prompt_feat, prompt_feat_len, embedding, flow_cache):
        n_frames = max(int(token.shape[1]) * 2, 48)
        base = token.float().mean() if token.numel() > 0 else torch.tensor(0.0)
        mel = torch.ones(1, 80, n_frames, device=token.device) * (self.weight + base * 0.01)
        return mel, flow_cache


class _StubFlowV2(CausalMaskedDiffWithXvec):
    def __init__(self):
        nn.Module.__init__(self)
        self.input_frame_rate = 25
        self.token_mel_ratio = 2
        self.pre_lookahead_len = 3
        self.encoder = nn.Identity()
        self.weight = nn.Parameter(torch.ones(1))

    @torch.inference_mode()
    def inference(self, token, token_len, prompt_token, prompt_token_len,
                  prompt_feat, prompt_feat_len, embedding, streaming=False, finalize=False):
        n_frames = max(int(token.shape[1]) * self.token_mel_ratio, 32)
        base = token.float().mean() if token.numel() > 0 else torch.tensor(0.0)
        mel = torch.ones(1, 80, n_frames, device=token.device) * (self.weight + base * 0.01)
        return mel, None


class _StubFlowV3(CausalMaskedDiffWithDiT):
    def __init__(self):
        nn.Module.__init__(self)
        self.input_frame_rate = 25
        self.token_mel_ratio = 2
        self.pre_lookahead_len = 3
        self.encoder = nn.Identity()
        self.weight = nn.Parameter(torch.ones(1))

    @torch.inference_mode()
    def inference(self, token, token_len, prompt_token, prompt_token_len,
                  prompt_feat, prompt_feat_len, embedding, streaming=False, finalize=False):
        n_frames = max(int(token.shape[1]) * self.token_mel_ratio, 32)
        base = token.float().mean() if token.numel() > 0 else torch.tensor(0.0)
        mel = torch.ones(1, 80, n_frames, device=token.device) * (self.weight + base * 0.01)
        return mel, None


class _StubHiFT(HiFTGenerator):
    def __init__(self, samples_per_frame=256):
        nn.Module.__init__(self)
        self.samples_per_frame = samples_per_frame
        self.scale = nn.Parameter(torch.tensor([0.5]))

    @torch.inference_mode()
    def inference(self, speech_feat, cache_source=None, finalize=True):
        n_samples = speech_feat.shape[2] * self.samples_per_frame
        val = speech_feat.mean() * self.scale
        speech = torch.ones(1, n_samples, device=speech_feat.device) * val
        source = torch.zeros(1, 1, n_samples, device=speech_feat.device)
        return speech, source


class _StubCausalHiFT(CausalHiFTGenerator):
    def __init__(self, samples_per_frame=480):
        nn.Module.__init__(self)
        self.samples_per_frame = samples_per_frame
        self.scale = nn.Parameter(torch.tensor([0.5]))

    @torch.inference_mode()
    def inference(self, speech_feat, cache_source=None, finalize=True):
        n_samples = speech_feat.shape[2] * self.samples_per_frame
        val = speech_feat.mean() * self.scale
        speech = torch.ones(1, n_samples, device=speech_feat.device) * val
        source = torch.zeros(1, 1, n_samples, device=speech_feat.device)
        return speech, source


class _StubFrontEnd:
    def __init__(self, get_tokenizer, feat_extractor, campplus_model,
                 speech_tokenizer_model, spk2info='', allowed_special='all'):
        self.spk2info = {'spk1': {'embedding': torch.zeros(1, 192)}}
        self.text_normalize_called = False

    def text_normalize(self, text, split=True, text_frontend=True):
        self.text_normalize_called = True
        return [text] if split else text

    def frontend_sft(self, tts_text, spk_id):
        return {
            'text': torch.tensor([[1, 2, 3]], dtype=torch.int32),
            'text_len': torch.tensor([3], dtype=torch.int32),
            'llm_embedding': torch.zeros(1, 192),
            'flow_embedding': torch.zeros(1, 192),
        }

    def frontend_zero_shot(self, tts_text, prompt_text, prompt_wav, resample_rate, zero_shot_spk_id):
        return {
            'text': torch.tensor([[1, 2, 3]], dtype=torch.int32),
            'text_len': torch.tensor([3], dtype=torch.int32),
            'prompt_text': torch.tensor([[4, 5]], dtype=torch.int32),
            'prompt_text_len': torch.tensor([2], dtype=torch.int32),
            'llm_prompt_speech_token': torch.tensor([[6, 7]], dtype=torch.int32),
            'llm_prompt_speech_token_len': torch.tensor([2], dtype=torch.int32),
            'flow_prompt_speech_token': torch.tensor([[6, 7]], dtype=torch.int32),
            'flow_prompt_speech_token_len': torch.tensor([2], dtype=torch.int32),
            'prompt_speech_feat': torch.zeros(1, 4, 80),
            'prompt_speech_feat_len': torch.tensor([4], dtype=torch.int32),
            'llm_embedding': torch.zeros(1, 192),
            'flow_embedding': torch.zeros(1, 192),
        }

    def frontend_cross_lingual(self, tts_text, prompt_wav, resample_rate, zero_shot_spk_id):
        out = self.frontend_zero_shot(tts_text, '', prompt_wav, resample_rate, zero_shot_spk_id)
        for k in ('prompt_text', 'prompt_text_len', 'llm_prompt_speech_token', 'llm_prompt_speech_token_len'):
            del out[k]
        return out

    def frontend_instruct(self, tts_text, spk_id, instruct_text):
        out = self.frontend_sft(tts_text, spk_id)
        del out['llm_embedding']
        out['prompt_text'] = torch.tensor([[4, 5]], dtype=torch.int32)
        out['prompt_text_len'] = torch.tensor([2], dtype=torch.int32)
        return out

    def frontend_instruct2(self, tts_text, instruct_text, prompt_wav, resample_rate, zero_shot_spk_id):
        out = self.frontend_zero_shot(tts_text, instruct_text, prompt_wav, resample_rate, zero_shot_spk_id)
        del out['llm_prompt_speech_token']
        del out['llm_prompt_speech_token_len']
        return out

    def frontend_vc(self, source_speech_16k, prompt_wav, resample_rate):
        return {
            'source_speech_token': torch.arange(1, 61, dtype=torch.int32).unsqueeze(0),
            'source_speech_token_len': torch.tensor([60], dtype=torch.int32),
            'flow_prompt_speech_token': torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
            'flow_prompt_speech_token_len': torch.tensor([4], dtype=torch.int32),
            'prompt_speech_feat': torch.zeros(1, 8, 80),
            'prompt_speech_feat_len': torch.tensor([8], dtype=torch.int32),
            'flow_embedding': torch.zeros(1, 192),
        }


def _dummy_callable():
    return None


@pytest.fixture(autouse=True)
def _register_stub_module():
    _LLM_INIT_CALLS.clear()
    mod_name = '_cosyvoice_test_stubs'
    mod = types.ModuleType(mod_name)
    mod.StubTransformerLM = _StubTransformerLM
    mod.StubQwen2LM = _StubQwen2LM
    mod.StubCosyVoice3LM = _StubCosyVoice3LM
    mod.StubFlowV1 = _StubFlowV1
    mod.StubFlowV2 = _StubFlowV2
    mod.StubFlowV3 = _StubFlowV3
    mod.StubHiFT = _StubHiFT
    mod.StubCausalHiFT = _StubCausalHiFT
    mod.dummy_callable = _dummy_callable
    sys.modules[mod_name] = mod
    try:
        yield mod_name
    finally:
        sys.modules.pop(mod_name, None)
        _LLM_INIT_CALLS.clear()


def _create_model_dir(tmp_path, version, create_llm_pt=True, llm_hidden=16):
    model_dir = tmp_path / 'model_v{}'.format(version)
    model_dir.mkdir(parents=True, exist_ok=True)
    mod = '_cosyvoice_test_stubs'

    if version == 1:
        yaml_name = 'cosyvoice.yaml'
        yaml_text = (
            'sample_rate: 22050\n'
            'allowed_special: all\n'
            'get_tokenizer: !name:{mod}.dummy_callable\n'
            'feat_extractor: !name:{mod}.dummy_callable\n'
            'llm: !new:{mod}.StubTransformerLM\n'
            '    hidden: {hidden}\n'
            'flow: !new:{mod}.StubFlowV1\n'
            'hift: !new:{mod}.StubHiFT\n'
            '    samples_per_frame: 256\n'
        ).format(mod=mod, hidden=llm_hidden)
        llm_obj = _StubTransformerLM(hidden=llm_hidden)
        flow_obj = _StubFlowV1()
        hift_obj = _StubHiFT(samples_per_frame=256)
    elif version == 2:
        yaml_name = 'cosyvoice2.yaml'
        yaml_text = (
            'sample_rate: 24000\n'
            'allowed_special: all\n'
            'qwen_pretrain_path: ""\n'
            'get_tokenizer: !name:{mod}.dummy_callable\n'
            'feat_extractor: !name:{mod}.dummy_callable\n'
            'llm: !new:{mod}.StubQwen2LM\n'
            '    pretrain_path: !ref <qwen_pretrain_path>\n'
            '    hidden: {hidden}\n'
            'flow: !new:{mod}.StubFlowV2\n'
            'hift: !new:{mod}.StubHiFT\n'
            '    samples_per_frame: 480\n'
        ).format(mod=mod, hidden=llm_hidden)
        llm_obj = _StubQwen2LM(hidden=llm_hidden)
        flow_obj = _StubFlowV2()
        hift_obj = _StubHiFT(samples_per_frame=480)
    else:
        yaml_name = 'cosyvoice3.yaml'
        yaml_text = (
            'sample_rate: 24000\n'
            'allowed_special: all\n'
            'qwen_pretrain_path: ""\n'
            'get_tokenizer: !name:{mod}.dummy_callable\n'
            'feat_extractor: !name:{mod}.dummy_callable\n'
            'llm: !new:{mod}.StubCosyVoice3LM\n'
            '    pretrain_path: !ref <qwen_pretrain_path>\n'
            '    hidden: {hidden}\n'
            'flow: !new:{mod}.StubFlowV3\n'
            'hift: !new:{mod}.StubCausalHiFT\n'
            '    samples_per_frame: 480\n'
        ).format(mod=mod, hidden=llm_hidden)
        llm_obj = _StubCosyVoice3LM(hidden=llm_hidden)
        flow_obj = _StubFlowV3()
        hift_obj = _StubCausalHiFT(samples_per_frame=480)

    (model_dir / yaml_name).write_text(yaml_text)
    if create_llm_pt:
        torch.save(llm_obj.state_dict(), str(model_dir / 'llm.pt'))
    torch.save(flow_obj.state_dict(), str(model_dir / 'flow.pt'))
    torch.save(hift_obj.state_dict(), str(model_dir / 'hift.pt'))
    _LLM_INIT_CALLS.clear()
    return str(model_dir)


def test_get_model_type_with_and_without_llm():
    assert get_model_type({'llm': _StubTransformerLM(), 'flow': _StubFlowV1(), 'hift': _StubHiFT()}) is CosyVoiceModel
    assert get_model_type({'llm': _StubQwen2LM(), 'flow': _StubFlowV2(), 'hift': _StubHiFT()}) is CosyVoice2Model
    assert get_model_type({'llm': _StubCosyVoice3LM(), 'flow': _StubFlowV3(), 'hift': _StubCausalHiFT()}) is CosyVoice3Model

    # llm=None or omitted still resolves each version unambiguously via flow + hift
    assert get_model_type({'llm': None, 'flow': _StubFlowV1(), 'hift': _StubHiFT()}) is CosyVoiceModel
    assert get_model_type({'llm': None, 'flow': _StubFlowV2(), 'hift': _StubHiFT()}) is CosyVoice2Model
    assert get_model_type({'llm': None, 'flow': _StubFlowV3(), 'hift': _StubCausalHiFT()}) is CosyVoice3Model
    assert get_model_type({'flow': _StubFlowV2(), 'hift': _StubHiFT()}) is CosyVoice2Model

    # Mismatched LLM or flow/hift still raises TypeError
    with pytest.raises(TypeError, match='No valid model type found'):
        get_model_type({'llm': _StubTransformerLM(), 'flow': _StubFlowV2(), 'hift': _StubHiFT()})
    with pytest.raises(TypeError, match='No valid model type found'):
        get_model_type({'llm': _StubQwen2LM(), 'flow': _StubFlowV3(), 'hift': _StubCausalHiFT()})
    with pytest.raises(TypeError, match='No valid model type found'):
        get_model_type({'llm': object(), 'flow': _StubFlowV1(), 'hift': _StubHiFT()})
    with pytest.raises(TypeError, match='No valid model type found'):
        get_model_type({'llm': None, 'flow': nn.Identity(), 'hift': _StubHiFT()})


@pytest.mark.parametrize('version,expected_cls,expected_model_cls', [
    (1, CosyVoice, CosyVoiceModel),
    (2, CosyVoice2, CosyVoice2Model),
    (3, CosyVoice3, CosyVoice3Model),
])
def test_automodel_load_llm_false_skips_llm_instantiation_and_weights(tmp_path, version, expected_cls, expected_model_cls):
    # Deliberately omit llm.pt to prove it is never opened or required when load_llm=False
    model_dir = _create_model_dir(tmp_path, version, create_llm_pt=False)
    assert not os.path.exists(os.path.join(model_dir, 'llm.pt'))

    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd):
        cv = AutoModel(model_dir=model_dir, load_llm=False)

    assert isinstance(cv, expected_cls)
    assert isinstance(cv.model, expected_model_cls)
    assert cv.load_llm is False
    assert cv.model.llm is None
    assert _LLM_INIT_CALLS == []
    assert cv.model.flow.training is False
    assert cv.model.hift.training is False


@pytest.mark.parametrize('version', [1, 2, 3])
def test_inference_vc_bit_exact_parity_and_streaming(tmp_path, version):
    model_dir = _create_model_dir(tmp_path, version, create_llm_pt=True)

    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd):
        cv_with_llm = AutoModel(model_dir=model_dir, load_llm=True)
        assert cv_with_llm.model.llm is not None
        assert len(_LLM_INIT_CALLS) == 1

        _LLM_INIT_CALLS.clear()
        cv_no_llm = AutoModel(model_dir=model_dir, load_llm=False)
        assert cv_no_llm.model.llm is None
        assert _LLM_INIT_CALLS == []

    # Non-streaming inference_vc: bit-exact identical output
    out_with_llm = list(cv_with_llm.inference_vc('src.wav', 'prompt.wav', stream=False))
    out_no_llm = list(cv_no_llm.inference_vc('src.wav', 'prompt.wav', stream=False))
    assert len(out_with_llm) == 1 and len(out_no_llm) == 1
    assert torch.equal(out_with_llm[0]['tts_speech'], out_no_llm[0]['tts_speech'])

    # Speed adjustment works without LLM
    out_speed = list(cv_no_llm.inference_vc('src.wav', 'prompt.wav', stream=False, speed=1.25))
    assert len(out_speed) == 1
    assert out_speed[0]['tts_speech'].shape[1] < out_no_llm[0]['tts_speech'].shape[1]

    # Streaming inference_vc works without LLM and cleans up session state
    out_stream = list(cv_no_llm.inference_vc('src.wav', 'prompt.wav', stream=True))
    assert len(out_stream) >= 1
    assert all(chunk['tts_speech'].ndim == 2 for chunk in out_stream)
    assert cv_no_llm.model.tts_speech_token_dict == {}
    assert cv_no_llm.model.llm_end_dict == {}
    assert cv_no_llm.model.hift_cache_dict == {}


@pytest.mark.parametrize('version', [1, 2, 3])
def test_llm_dependent_methods_raise_clear_runtime_error(tmp_path, version):
    model_dir = _create_model_dir(tmp_path, version, create_llm_pt=False)
    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd):
        cv = AutoModel(model_dir=model_dir, load_llm=False)

    with pytest.raises(RuntimeError, match='inference_sft.*load_llm=False'):
        list(cv.inference_sft('hello', 'spk1'))
    with pytest.raises(RuntimeError, match='inference_zero_shot.*load_llm=False'):
        list(cv.inference_zero_shot('hello', 'prompt', 'prompt.wav'))
    with pytest.raises(RuntimeError, match='inference_cross_lingual.*load_llm=False'):
        list(cv.inference_cross_lingual('hello', 'prompt.wav'))

    if version == 1:
        with pytest.raises(RuntimeError, match='inference_instruct.*load_llm=False'):
            list(cv.inference_instruct('hello', 'spk1', 'happy'))
    else:
        with pytest.raises(AssertionError, match='only implemented for CosyVoice'):
            list(cv.inference_instruct('hello', 'spk1', 'happy'))
        with pytest.raises(RuntimeError, match='inference_instruct2.*load_llm=False'):
            list(cv.inference_instruct2('hello', 'happy', 'prompt.wav'))

    # Frontend text normalization should not even have been invoked before raising
    assert cv.frontend.text_normalize_called is False

    # Direct model.tts() without source_speech_token fails immediately (both stream=False and stream=True, no hang/leak)
    for stream in (False, True):
        with pytest.raises(RuntimeError, match='load_llm=False'):
            list(cv.model.tts(text=torch.tensor([[1, 2]], dtype=torch.int32), stream=stream))
        assert cv.model.tts_speech_token_dict == {}
        assert cv.model.llm_end_dict == {}

    # Direct model.llm_job() fails with clear RuntimeError
    with pytest.raises(RuntimeError, match='load_llm=False'):
        cv.model.llm_job(torch.zeros(1, 2, dtype=torch.int32), torch.zeros(1, 0, dtype=torch.int32),
                         torch.zeros(1, 0, dtype=torch.int32), torch.zeros(0, 192), 'test-uuid')


@pytest.mark.parametrize('version', [1, 2, 3])
def test_default_load_llm_true_tts_path_unchanged(tmp_path, version):
    model_dir = _create_model_dir(tmp_path, version, create_llm_pt=True)
    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd):
        cv = AutoModel(model_dir=model_dir)

    assert cv.load_llm is True
    assert cv.model.llm is not None

    out = list(cv.inference_sft('hello', 'spk1', stream=False))
    assert len(out) == 1 and out[0]['tts_speech'].shape[1] > 0

    out_zs = list(cv.inference_zero_shot('hello', 'prompt', 'prompt.wav', stream=False))
    assert len(out_zs) == 1 and out_zs[0]['tts_speech'].shape[1] > 0

    out_cl = list(cv.inference_cross_lingual('hello', 'prompt.wav', stream=False))
    assert len(out_cl) == 1 and out_cl[0]['tts_speech'].shape[1] > 0

    if version == 1:
        out_inst = list(cv.inference_instruct('hello', 'spk1', 'happy', stream=False))
        assert len(out_inst) == 1 and out_inst[0]['tts_speech'].shape[1] > 0
    else:
        out_inst2 = list(cv.inference_instruct2('hello', 'happy', 'prompt.wav', stream=False))
        assert len(out_inst2) == 1 and out_inst2[0]['tts_speech'].shape[1] > 0


@pytest.mark.parametrize('cls,version', [(CosyVoice2, 2), (CosyVoice3, 3)])
def test_load_vllm_with_load_llm_false_rejected(tmp_path, cls, version):
    model_dir = _create_model_dir(tmp_path, version, create_llm_pt=False)
    with pytest.raises(ValueError, match='load_vllm=True cannot be used when load_llm=False'):
        cls(model_dir, load_vllm=True, load_llm=False)

    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd):
        cv = cls(model_dir, load_llm=False)
    with pytest.raises(RuntimeError, match='load_llm=False'):
        cv.model.load_vllm(os.path.join(model_dir, 'vllm'))


def test_load_jit_and_load_trt_interactions_with_load_llm_false(tmp_path):
    model_dir_v1 = _create_model_dir(tmp_path, 1, create_llm_pt=False)
    model_dir_v2 = _create_model_dir(tmp_path, 2, create_llm_pt=False)
    model_dir_v3 = _create_model_dir(tmp_path, 3, create_llm_pt=False)
    jit_paths = []
    real_torch_load = torch.load

    def fake_jit_load(path, map_location=None):
        jit_paths.append(path)
        return nn.Identity()

    def cpu_torch_load(path, map_location=None, **kwargs):
        return real_torch_load(path, map_location='cpu', **kwargs)

    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd), \
         patch('torch.cuda.is_available', return_value=True), \
         patch('torch.cuda.Stream', return_value=MagicMock()), \
         patch('torch.cuda.stream', return_value=MagicMock()), \
         patch('torch.nn.Module.to', lambda self, *a, **kw: self), \
         patch('torch.load', side_effect=cpu_torch_load), \
         patch('torch.jit.load', side_effect=fake_jit_load, create=True), \
         patch.object(CosyVoiceModel, 'load_trt') as mock_load_trt:
        cv1 = CosyVoice(model_dir_v1, load_jit=True, load_trt=True, fp16=True, load_llm=False)
        cv2 = CosyVoice2(model_dir_v2, load_jit=True, load_trt=True, fp16=True, load_llm=False)
        cv3 = CosyVoice3(model_dir_v3, load_trt=True, fp16=True, load_llm=False)

    assert cv1.model.llm is None
    assert cv2.model.llm is None
    assert cv3.model.llm is None
    # Only flow.encoder JIT graphs should be loaded; LLM JIT graphs must be skipped
    assert len(jit_paths) == 2
    assert all(p.endswith('flow.encoder.fp16.zip') for p in jit_paths)
    assert mock_load_trt.call_count == 3


def test_model_load_direct_handles_none_llm_or_none_path(tmp_path):
    model_dir = _create_model_dir(tmp_path, 1, create_llm_pt=False)
    flow_pt = os.path.join(model_dir, 'flow.pt')
    hift_pt = os.path.join(model_dir, 'hift.pt')
    missing_llm_pt = os.path.join(model_dir, 'llm.pt')

    # llm=None with a non-existent llm_model path still succeeds
    m1 = CosyVoiceModel(None, _StubFlowV1(), _StubHiFT(), fp16=False)
    m1.load(missing_llm_pt, flow_pt, hift_pt)
    assert m1.llm is None

    # llm provided with llm_model=None skips loading llm.pt
    m2 = CosyVoiceModel(_StubTransformerLM(), _StubFlowV1(), _StubHiFT(), fp16=False)
    m2.load(None, flow_pt, hift_pt)
    assert m2.llm is not None


def test_memory_savings_when_load_llm_false(tmp_path):
    # Allocate a 4096x4096 (~64 MiB FP32) linear layer inside the stub LLM
    model_dir = _create_model_dir(tmp_path, 2, create_llm_pt=True, llm_hidden=4096)

    with patch('cosyvoice.cli.cosyvoice.CosyVoiceFrontEnd', _StubFrontEnd):
        cv_full = AutoModel(model_dir=model_dir, load_llm=True)
        cv_vc = AutoModel(model_dir=model_dir, load_llm=False)

    def _param_bytes(model):
        total = 0
        for mod in (model.llm, model.flow, model.hift):
            if mod is not None:
                total += sum(p.numel() * p.element_size() for p in mod.parameters())
        return total

    full_bytes = _param_bytes(cv_full.model)
    vc_bytes = _param_bytes(cv_vc.model)
    saved_bytes = full_bytes - vc_bytes
    assert saved_bytes >= 64 * 1024 * 1024
    assert vc_bytes < 1024
