import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rsiiqa.config import BASELINE, Candidate, load_study
from rsiiqa.data import COLUMNS, _handcrafted, _patches, load_manifest, prepare_koniq, prepare_vqa
from rsiiqa.demo import setup_demo
from rsiiqa.evaluate import finalize, metrics
from rsiiqa.io import read_json, write_json, write_rows
from rsiiqa.literature import _inspect_repo, parse_arxiv, search_papers
from rsiiqa.train import Paused, _forward, _gradient
from rsiiqa.workflow import _plan_llm, _validate_plan, run_study


FEED = b"""<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2401.00001v2</id><title>Video quality assessment with patches</title>
    <summary>We pool sampled video patches with a quality prediction head.</summary></entry>
  <entry><id>http://arxiv.org/abs/2401.00001v1</id><title>Video quality assessment with patches</title>
    <summary>We pool sampled video patches with a quality prediction head.</summary></entry>
  <entry><id>http://arxiv.org/abs/2401.00002v1</id><title>Visual Question Answering</title>
    <summary>A benchmark of visual questions and answers.</summary></entry>
</feed>"""


class ResearchTests(unittest.TestCase):
    def test_modality_filter_deduplication_and_version(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            write_json(config, {"question": "Video quality?", "modality": "video",
                                "manifest": "unused.csv", "research": {"providers": ["arxiv"],
                                "queries": ["video quality assessment"]}})
            self.assertEqual(len(parse_arxiv(FEED)), 3)
            with patch("rsiiqa.literature.request_bytes", return_value=FEED):
                papers, searches = search_papers(load_study(config))
            self.assertEqual([item["id"] for item in papers], ["arxiv:2401.00001", "arxiv:2207.02595"])
            self.assertTrue(papers[0]["url"].endswith("v2"))
            self.assertEqual(searches[0]["returned"], 3)

    def test_code_inspection_pins_commit_and_line(self):
        sha, tree = "a" * 40, "b" * 40
        with patch("rsiiqa.literature.request_bytes", side_effect=[
            json.dumps([{"sha": sha, "commit": {"tree": {"sha": tree}}}]).encode(),
            json.dumps({"tree": [{"path": "model/head.py", "type": "blob", "size": 120}]}).encode(),
            b"# Quality predictor\nclass QualityHead:\n    pass\n",
        ]):
            modules = _inspect_repo("example", "quality")
        self.assertEqual(modules[0]["name"], "QualityHead")
        self.assertTrue(modules[0]["evidence"].endswith(f"/{sha}/model/head.py#L2"))

    def test_planner_payload_has_validation_and_rejects_unknown_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            write_json(config, {"question": "Quality?", "modality": "image", "manifest": "unused.csv",
                                "research": {"planner": "llm", "model": "mock-model"}})
            evidence = {"papers": [{"id": "paper", "title": "Quality", "abstract": "Patch pooling."}]}
            available = [Candidate("valid", "attention")]
            baseline = {"candidate": "mean", "status": "succeeded", "metrics": {"srocc": 0.5},
                        "test_labels": "/private/label-path", "predictions": "/private/predictions"}
            payload = {"candidate": "valid", "evidence": ["paper"], "reason": "Test learned weights."}
            response = {"choices": [{"message": {"content": json.dumps(payload)}}]}
            with patch("rsiiqa.workflow.request_bytes", return_value=json.dumps(response).encode()) as request:
                self.assertEqual(_plan_llm(load_study(config), evidence, baseline, [], available), payload)
            self.assertNotIn(b"/private", request.call_args.kwargs["data"])
            with self.assertRaisesRegex(ValueError, "experimental scope"):
                _validate_plan({**payload, "candidate": "unknown"}, available, evidence["papers"])


class DataAndTrainingTests(unittest.TestCase):
    def test_invalid_splits_and_hidden_test_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            for index in range(6):
                path = root / f"{index}.npy"
                np.save(path, np.full((4, 2), index))
                paths.append(path.name)
            manifest = root / "manifest.csv"
            rows = [(str(i), path, ("train", "val", "test")[i // 2], f"g{i}", i if i < 4 else "")
                    for i, path in enumerate(paths)]
            write_rows(manifest, COLUMNS, rows)
            self.assertIsNone(load_manifest(manifest)["test"][0].mos)
            write_rows(manifest, COLUMNS, rows[:4] + [("4", paths[4], "test", "g4", 4), rows[-1]])
            with self.assertRaisesRegex(ValueError, "Test MOS"):
                load_manifest(manifest)
            write_rows(manifest, COLUMNS, rows[:4] + [("4", paths[4], "test", "g0", ""), rows[-1]])
            with self.assertRaisesRegex(ValueError, "Data leakage"):
                load_manifest(manifest)

    def test_prepare_metadata_and_patch_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(6):
                (root / f"{index}.jpg").write_text(str(index))
                (root / f"{index}.mp4").write_text(str(index))
            meta = root / "koniq.csv"
            write_rows(meta, ("image_name", "MOS", "set"),
                       ((f"{i}.jpg", i, ("training", "validation", "test")[i // 2]) for i in range(6)))
            manifest, labels = prepare_koniq(meta, root, root / "koniq")
            self.assertEqual(len(load_manifest(manifest)["train"]), 2)
            self.assertIn("4.jpg,4.0", labels.read_text())
            meta = root / "vqa.csv"
            write_rows(meta, ("video", "mos", "split", "group_id"),
                       ((f"{i}.mp4", i, ("train", "val", "test")[i // 2], str(i)) for i in range(6)))
            manifest, _ = prepare_vqa(meta, root, root / "vqa")
            self.assertEqual(len(load_manifest(manifest)["test"]), 2)
            patch_features = _handcrafted(_patches(np.zeros((12, 18, 3), dtype=np.uint8), 32))
            self.assertEqual(patch_features.shape, (4, 12))

    def test_attention_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(7)
        data, targets = rng.normal(size=(5, 4, 3)), rng.normal(size=5)
        weights, gate = rng.normal(size=3), rng.normal(size=3)
        candidate = Candidate("attention", "attention", 0.07)
        _, _, actual = _gradient(data, targets, weights, 0.2, gate, candidate)

        def loss(parameters):
            prediction, _, _ = _forward(data, weights, 0.2, parameters, True)
            return np.square(prediction - targets).mean() + candidate.gate_l2 * (parameters @ parameters)

        delta = 1e-5 * np.eye(len(gate))
        expected = np.array([(loss(gate + step) - loss(gate - step)) / 2e-5 for step in delta])
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
        np.testing.assert_equal(_gradient(data, targets, weights, 0.2, gate, BASELINE)[2], 0)

    def test_ranks_preserve_ties_and_detect_constant_scores(self):
        self.assertAlmostEqual(metrics([1, 1, 3, 4], [4, 4, 2, 1])["srocc"], -1)
        self.assertIsNone(metrics([1, 2], [3, 3])["srocc"])

    def test_end_to_end_resume_and_independent_finalization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = setup_demo(root / "input", "image")
            study = load_study(config)
            interrupted = root / "resumed"
            with self.assertRaises(Paused):
                run_study(interrupted, study, pause_after=2)
            self.assertFalse((interrupted / "ready.json").exists())
            with np.load(interrupted / "runs/pilot-mean-42/checkpoint.npz") as checkpoint:
                self.assertEqual(int(checkpoint["epoch"]), 2)
            ready = run_study(interrupted, study)
            direct = root / "direct"
            direct_ready = run_study(direct, study)
            self.assertEqual(ready["selected"], direct_ready["selected"])
            self.assertEqual(ready["selected"], "attention")
            self.assertEqual([run["sha256"] for run in ready["runs"]],
                             [run["sha256"] for run in direct_ready["runs"]])
            self.assertEqual(run_study(interrupted, study), ready)
            self.assertFalse((interrupted / "final_report.json").exists())
            labels = root / "input/test_labels.csv"
            report = finalize(interrupted, labels)
            self.assertEqual(finalize(interrupted, labels), report)
            self.assertEqual(len(report["paired_deltas"]), 3)
            self.assertGreater(report["delta_summary"]["srocc"]["mean"], 0.1)
            self.assertEqual(len(read_json(interrupted / "frozen.json")["plans"]), 2)
            predictions = interrupted / ready["runs"][0]["predictions"]
            predictions.write_text("id,score\ntampered,0\n")
            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                finalize(interrupted, labels)


if __name__ == "__main__":
    unittest.main()
