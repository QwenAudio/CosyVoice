import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cosyvoice.dataset.processor import parquet_opener


class ParquetIndexTests(unittest.TestCase):
    def test_shard_with_saved_index_keeps_every_batch_in_file_order(self):
        names = [f"utt-{i}" for i in range(131)]
        frame = pd.DataFrame({"utt": names}, index=pd.Index(range(500, 631), name="row_id"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.parquet"
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=True), path)
            rows = list(parquet_opener([{"src": str(path), "rank": 2}]))
        self.assertEqual([row["utt"] for row in rows], names)
        self.assertTrue(all(row["rank"] == 2 for row in rows))
