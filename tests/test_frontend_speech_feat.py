"""Prompt mel features must be computed at the model sample rate (22050 Hz for CosyVoice-300M)."""
from functools import partial

import numpy as np
import pytest
import torch
import torchaudio

from cosyvoice.cli.frontend import CosyVoiceFrontEnd
from cosyvoice.utils.file_utils import load_wav

N_FFT = 1024
HOP_SIZE = 256


def feat_extractor(speech, sampling_rate):
    # stand-in for matcha.utils.audio.mel_spectrogram configured for `sampling_rate`
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sampling_rate, n_fft=N_FFT, hop_length=HOP_SIZE,
                                               n_mels=80, center=False)
    return mel(speech)


def build_frontend(sample_rate):
    frontend = object.__new__(CosyVoiceFrontEnd)
    frontend.feat_extractor = partial(feat_extractor, sampling_rate=sample_rate)
    frontend.device = torch.device('cpu')
    # only the mel path is under test, stub the onnx/tokenizer based extractors
    frontend._extract_text_token = lambda text: (torch.zeros(1, 0, dtype=torch.int32), torch.tensor([0], dtype=torch.int32))
    frontend._extract_speech_token = lambda wav: (torch.zeros(1, 1000, dtype=torch.int32), torch.tensor([1000], dtype=torch.int32))
    frontend._extract_spk_embedding = lambda wav: torch.zeros(1, 192)
    return frontend


@pytest.mark.parametrize('sample_rate', [22050, 24000])
def test_extract_speech_feat_uses_model_sample_rate(tmp_path, sample_rate):
    path = str(tmp_path / 'prompt.wav')
    t = torch.arange(3 * 16000) / 16000
    torchaudio.save(path, (0.5 * torch.sin(2 * np.pi * 440 * t)).unsqueeze(0), 16000)

    model_input = build_frontend(sample_rate).frontend_zero_shot('', '', path, sample_rate, '')
    speech_feat, speech_feat_len = model_input['prompt_speech_feat'], model_input['prompt_speech_feat_len']

    expected = feat_extractor(load_wav(path, sample_rate), sample_rate).squeeze(dim=0).transpose(0, 1)
    if sample_rate == 24000:
        # cosyvoice2/3 trim the prompt mel to an even number of frames (2 frames per speech token)
        expected = expected[:expected.shape[0] // 2 * 2]
    assert speech_feat.shape == (1, expected.shape[0], 80)
    assert speech_feat_len.tolist() == [expected.shape[0]]
    assert torch.allclose(speech_feat[0], expected)
