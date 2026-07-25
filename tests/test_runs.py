import json
import unittest

import torch

from visual_v0.backend.runs import RunStore


class RunStoreTests(unittest.TestCase):
    def test_run_records_events_and_replays_in_order(self):
        store = RunStore(max_runs=2)
        record = store.begin({"seed": 42}, {"model": "test"})
        store.append(record, "start", {"run_id": record.id})
        store.append(record, "done", {"text": "ok"})
        store.finish(record)

        self.assertEqual(record.status, "complete")
        self.assertEqual(
            list(store.replay(record.id)),
            [
                ("start", {"run_id": record.id}),
                ("done", {"text": "ok"}),
            ],
        )

    def test_full_logits_are_compressed_and_sliceable(self):
        store = RunStore()
        record = store.begin({}, {})
        store.append_logits(record, torch.tensor([[1.0, 2.0, 3.0]]))
        result = store.logit_slice(record.id, step=0, offset=1, limit=2)
        self.assertEqual(result["values"], [2.0, 3.0])
        self.assertEqual(result["shape"], [1, 3])

    def test_export_contains_replay_events_and_logit_blobs(self):
        store = RunStore()
        record = store.begin({}, {})
        store.append(record, "done", {"text": "完成"})
        store.append_logits(record, torch.tensor([[1.0]]))
        exported = json.loads(store.export_json(record.id))
        self.assertEqual(exported["events"][0]["payload"]["text"], "完成")
        self.assertEqual(len(exported["full_logits_zlib_base64"]), 1)


if __name__ == "__main__":
    unittest.main()
