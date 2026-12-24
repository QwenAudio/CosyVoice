"""Dataset() with gan=True (hifigan training) must build batches from a parquet list."""
import io
from functools import partial

import numpy as np
import pandas as pd
import torch
import torchaudio

from cosyvoice.dataset import processor
from cosyvoice.dataset.dataset import Dataset

SAMPLE_RATE = 24000
HOP_SIZE = 480


class DummyTokenizer:
    def encode(self, text, allowed_special=None):
        return [ord(c) % 100 for c in text]


def feat_extractor(speech):
    num_frames = speech.shape[1] // HOP_SIZE
    frames = speech[:, :num_frames * HOP_SIZE].reshape(1, num_frames, HOP_SIZE)
    return frames.abs().mean(dim=-1, keepdim=True).repeat(1, 1, 80).transpose(1, 2)


def write_data_list(tmp_path):
    t = torch.arange(SAMPLE_RATE) / SAMPLE_RATE
    wav = (0.1 * torch.sin(2 * np.pi * 220 * t)).unsqueeze(0)
    buf = io.BytesIO()
    torchaudio.save(buf, wav, SAMPLE_RATE, format='wav')
    df = pd.DataFrame({'utt': ['utt1'], 'text': ['hello world'], 'audio_data': [buf.getvalue()],
                       'speech_token': [[1, 2, 3] * 10], 'utt_embedding': [[0.1] * 192], 'spk_embedding': [[0.1] * 192]})
    parquet = tmp_path / 'data.parquet'
    df.to_parquet(parquet)
    data_list = tmp_path / 'data.list'
    data_list.write_text('{}\n'.format(parquet))
    return str(data_list)


def gan_pipeline():
    # same stages as data_pipeline_gan in examples/libritts/cosyvoice3/conf/cosyvoice3.yaml
    return [
        partial(processor.parquet_opener),
        partial(processor.tokenize, get_tokenizer=DummyTokenizer, allowed_special='all'),
        partial(processor.filter, max_length=6000, min_length=10, token_max_length=200, token_min_length=1),
        partial(processor.resample, resample_rate=SAMPLE_RATE),
        partial(processor.truncate, truncate_length=24960),
        partial(processor.compute_fbank, feat_extractor=feat_extractor, num_frames=960),
        partial(processor.compute_f0, sample_rate=SAMPLE_RATE, hop_size=HOP_SIZE),
        partial(processor.parse_embedding, normalize=True),
        partial(processor.batch, batch_type='static', batch_size=1),
        partial(processor.padding, use_spk_embedding=False),
    ]


def test_gan_dataset_yields_batch(tmp_path):
    dataset = Dataset(write_data_list(tmp_path), data_pipeline=gan_pipeline(), mode='train', gan=True,
                      shuffle=False, partition=False)
    batch = next(iter(dataset))
    assert batch['utts'] == ['utt1']
    assert batch['speech'].shape == (1, 24960)
    assert batch['speech_feat'].shape == (1, 24960 // HOP_SIZE, 80)
    assert batch['pitch_feat'].shape == (1, 24960 // HOP_SIZE)
