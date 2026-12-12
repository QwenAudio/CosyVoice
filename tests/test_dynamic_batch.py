import torch

from cosyvoice.dataset.processor import dynamic_batch


def test_oversized_first_sample_does_not_emit_empty_batch():
    samples = [{'speech_feat': torch.zeros(n, 1)} for n in (6, 2, 2)]
    batches = list(dynamic_batch(samples, max_frames_in_batch=5))

    assert [[s['speech_feat'].size(0) for s in batch] for batch in batches] == [[6], [2, 2]]
