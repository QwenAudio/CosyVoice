import tempfile
import unittest
from pathlib import Path

from cosyvoice.dataset.dataset import Dataset, DistributedSampler
from cosyvoice.utils.file_utils import read_json_lists


class DatasetListTests(unittest.TestCase):
    def test_skip_blank_paths_without_splitting_names(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shards.list"
            path.write_text("\nfirst shard\n   \nsecond\n\n", encoding="utf-8")
            dataset = Dataset(path, [], shuffle=False)
            self.assertEqual([row["src"] for row in dataset], ["first shard", "second"])

    def test_empty_shards_work_with_or_without_partitioning(self):
        for partition in (False, True):
            sampler = DistributedSampler(partition=partition)
            sampler.world_size = 2
            sampler.num_workers = 3
            self.assertEqual(sampler.sample([]), [])

    def test_json_lists_do_not_open_an_empty_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "files.list"
            data = Path(folder) / "example file.json"
            data.write_text('{"key": 1}', encoding="utf-8")
            path.write_text(f"\n{data}\n \n", encoding="utf-8")
            self.assertEqual(read_json_lists(path), {"key": 1})
