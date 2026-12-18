import torch

from cosyvoice.utils.mask import subsequent_chunk_mask, subsequent_chunk_mask_deprecated


def test_left_chunk_limit_with_partial_final_chunk():
    for left_chunks in (-1, 0, 1):
        mask = subsequent_chunk_mask(7, 3, left_chunks)
        expected = subsequent_chunk_mask_deprecated(7, 3, left_chunks)
        assert torch.equal(mask, expected)
