import json
import unittest
from pathlib import Path

import torch

from visual_v0.backend.inference import (
    attention_summaries,
    sample_next_token,
    sse,
    summaries_at_position,
    trace_at_position,
)
from visual_v0.backend.schemas import GenerateRequest, Message
from visual_v0.backend.tracer import tensor_series_summary, tensor_summary


class VisualizerTests(unittest.TestCase):
    def test_tensor_summary_uses_last_sequence_position(self):
        tensor = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        summary = tensor_summary(tensor, sample_size=2)
        self.assertEqual(summary["shape"], [1, 2, 2])
        self.assertEqual(summary["sample"], [3.0, 4.0])
        self.assertAlmostEqual(summary["mean"], 3.5)

    def test_tensor_series_summary_keeps_each_prefill_position(self):
        tensor = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        summary = tensor_series_summary(
            tensor, max_tokens=2, sample_size=2
        )
        self.assertEqual(summary["total_tokens"], 3)
        self.assertEqual(summary["start_index"], 1)
        self.assertEqual(len(summary["tokens"]), 2)
        self.assertEqual(summary["tokens"][0]["sample"], [3.0, 4.0])
        self.assertEqual(summary["tokens"][1]["sample"], [5.0, 6.0])

    def test_head_tensor_summary_uses_sequence_axis_not_head_axis(self):
        tensor = torch.arange(1, 1 + 1 * 3 * 2 * 2, dtype=torch.float32)
        tensor = tensor.reshape(1, 3, 2, 2)
        summary = tensor_summary(tensor, sample_size=4)
        self.assertEqual(summary["shape"], [1, 3, 2, 2])
        self.assertEqual(summary["sample"], [9.0, 10.0, 11.0, 12.0])

        series = tensor_series_summary(tensor, max_tokens=3, sample_size=2)
        self.assertEqual(series["total_tokens"], 3)
        self.assertEqual(len(series["tokens"]), 3)

    def test_greedy_sampling_returns_highest_logit_and_flat_candidates(self):
        logits = torch.tensor([[0.1, 4.0, 1.0, -2.0, 0.5]])
        token, candidates = sample_next_token(logits, temperature=0.0, top_p=0.8)
        self.assertEqual(token.shape, (1, 1))
        self.assertEqual(token.item(), 1)
        self.assertEqual(candidates[0]["id"], 1)
        self.assertIsInstance(candidates[0]["probability"], float)

    def test_sse_preserves_unicode_json(self):
        event = sse("token", {"text": "你好"})
        self.assertTrue(event.startswith("event: token\n"))
        data_line = event.splitlines()[1].removeprefix("data: ")
        self.assertEqual(json.loads(data_line), {"text": "你好"})

    def test_trace_at_position_selects_requested_prefill_token(self):
        layers = [
            {
                "layer": 0,
                "modules": {
                    "residual_in": {
                        "tokens": [{"rms": 1.0}, {"rms": 2.0}]
                    }
                },
            }
        ]
        self.assertEqual(
            trace_at_position(layers, -1),
            [
                {
                    "layer": 0,
                    "modules": {"residual_in": {"rms": 2.0}},
                }
            ],
        )

    def test_output_summaries_select_prefill_position(self):
        modules = {
            "final_norm": {
                "tokens": [{"rms": 1.0}, {"rms": 2.0}]
            }
        }
        self.assertEqual(
            summaries_at_position(modules, -1),
            {"final_norm": {"rms": 2.0}},
        )

    def test_attention_summary_keeps_top_source_and_head_entropy(self):
        attention = torch.tensor(
            [
                [
                    [[0.8, 0.2], [0.1, 0.9]],
                    [[0.6, 0.4], [0.3, 0.7]],
                ]
            ]
        )
        summary = attention_summaries((attention,), series=True)
        second = summary[0]["tokens"][1]
        self.assertEqual(second["query_position"], 1)
        self.assertEqual(second["top_sources"][0]["position"], 1)
        self.assertEqual(len(second["head_entropy"]), 2)

    def test_decode_attention_uses_absolute_query_position(self):
        attention = torch.tensor([[[[0.1, 0.2, 0.7]]]])
        summary = attention_summaries((attention,), series=False)
        token = summary[0]["tokens"][0]
        self.assertEqual(token["query_position"], 2)
        self.assertEqual(token["key_value_length"], 3)

    def test_static_app_files_exist(self):
        root = Path(__file__).resolve().parents[1] / "visual_v0" / "frontend"
        for name in (
            "index.html",
            "styles.css",
            "js/app.js",
            "js/api.js",
            "js/graph.js",
            "js/modelGraph.js",
            "js/state.js",
            "js/timeline.js",
        ):
            self.assertTrue((root / name).is_file(), name)

    def test_layer_network_uses_svg_and_mathml(self):
        root = Path(__file__).resolve().parents[1] / "visual_v0" / "frontend"
        html = (root / "index.html").read_text(encoding="utf-8")
        graph = (root / "js" / "graph.js").read_text(encoding="utf-8")
        self.assertRegex(html, r"<svg\s+id=\"networkCanvas\"")
        self.assertNotRegex(html, r"<canvas\s+id=\"networkCanvas\"")
        self.assertIn("<math>", graph)
        self.assertIn('id: "q_norm"', graph)
        self.assertIn('id: "k_norm"', graph)
        self.assertIn('id: "gqa"', graph)
        self.assertIn('id: "head_concat"', graph)
        self.assertIn("class=\"graph-port\"", graph)
        self.assertIn('marker-end="url(#graph-arrow-', graph)

    def test_generation_defaults_are_batch_review_safe(self):
        request = GenerateRequest(
            messages=[Message(role="user", content="你好")]
        )
        self.assertEqual(request.max_new_tokens, 2048)
        self.assertFalse(request.record_full_logits)

        root = Path(__file__).resolve().parents[1] / "visual_v0" / "frontend"
        html = (root / "index.html").read_text(encoding="utf-8")
        app = (root / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="maxTokensInput"', html)
        self.assertIn('value="2048"', html)
        self.assertIn("state.tokens = [...prefillTokens, ...decodeTokens]", app)

    def test_planned_workspace_modes_open_explanations(self):
        root = Path(__file__).resolve().parents[1] / "visual_v0" / "frontend"
        html = (root / "index.html").read_text(encoding="utf-8")
        app = (root / "js" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="workspaceDialog"', html)
        for mode in ("compare", "causal", "research"):
            self.assertIn(f'data-workspace-mode="{mode}"', html)
            self.assertIn(f"{mode}:", app)
        self.assertNotIn('data-workspace-mode="compare" disabled', html)


if __name__ == "__main__":
    unittest.main()
