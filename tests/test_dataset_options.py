import tempfile
import unittest
from functools import partial
from pathlib import Path

from cosyvoice.dataset.dataset import Dataset


def read(rows, mode):
    yield from rows


def compute_fbank(rows, mode, token_mel_ratio):
    for row in rows:
        yield dict(row, ratio=token_mel_ratio)


def padding(rows, mode, gan=False, dpo=False):
    for row in rows:
        yield row["ratio"], gan, dpo


class PipelineTests(unittest.TestCase):
    def test_reusing_pipeline_does_not_leak_gan_settings(self):
        pipeline = [partial(read), partial(compute_fbank, token_mel_ratio=2), partial(padding)]
        original = list(pipeline)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "files.list"
            manifest.write_text("one.parquet\n", encoding="utf-8")
            gan = Dataset(manifest, pipeline, gan=True, dpo=True)
            regular = Dataset(manifest, pipeline, mode="dev")
            self.assertEqual(list(gan), [(0, True, True)])
            self.assertEqual(list(regular), [(2, False, False)])
        self.assertEqual(pipeline, original)
