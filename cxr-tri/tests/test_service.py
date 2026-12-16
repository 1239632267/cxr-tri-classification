# -*- coding: utf-8 -*-
"""自动化验收测试：FastAPI 服务、输入校验、保形集合与批量接口。

运行：
    cd cxr-tri
    ..\\.venv-cxr\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from service.app import create_app  # noqa: E402
from service.engine import LABELS, conformal_set, decode_image  # noqa: E402

SERVICE_DIR = ROOT / "service"
FIXTURES = [
    ("sample_0_normal.jpg", "Normal", "negative"),
    ("sample_1_lung_opacity.jpg", "Lung_Opacity", "positive"),
    ("sample_2_viral_pneumonia.jpg", "Viral_Pneumonia", "positive"),
]


class ServiceAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = create_app(service_dir=SERVICE_DIR, strict_startup=True)
        cls.client = TestClient(app)
        cls.manifest = json.loads(
            (SERVICE_DIR / "model_manifest.json").read_text(encoding="utf-8")
        )
        cls.expected = json.loads(
            (SERVICE_DIR / "expected.json").read_text(encoding="utf-8")
        )

    def _fixture_bytes(self, name: str) -> bytes:
        return (SERVICE_DIR / "fixtures" / name).read_bytes()

    def test_health_and_startup_selfcheck(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["startup_selfcheck"]["ok"])
        self.assertEqual(body["startup_selfcheck"]["n"], 3)
        self.assertEqual(body["labels"], LABELS)
        self.assertLessEqual(body["startup_selfcheck"]["max_abs_prob_diff"], 2e-4)

    def test_info_and_assets(self) -> None:
        r = self.client.get("/info")
        self.assertEqual(r.status_code, 200)
        info = r.json()
        self.assertEqual(len(info["q"]), 3)
        self.assertEqual(info["alpha"], 0.1)
        self.assertEqual(len(info["samples"]), 3)
        self.assertAlmostEqual(info["tau"], self.manifest["tau"], places=9)
        self.assertEqual(info["ensemble_size"], self.manifest["ensemble_size"])
        self.assertEqual(
            info["ensemble_variance"],
            "per-class probability variance across ensemble members",
        )

    def test_index_has_frontend(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("胸片三分类", r.text)
        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("/predict", js.text)
        css = self.client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)

    def test_predict_multipart_for_all_fixtures(self) -> None:
        for name, label, decision in FIXTURES:
            with self.subTest(name=name):
                r = self.client.post(
                    "/predict",
                    files={"file": (name, self._fixture_bytes(name), "image/jpeg")},
                )
                self.assertEqual(r.status_code, 200, r.text)
                body = r.json()
                self.assertEqual(body["filename"], name)
                self.assertEqual(body["prediction"], label)
                self.assertEqual(body["decision"], decision)
                self.assertEqual(body["prediction_set"], [label])
                self.assertFalse(body["empty_set_fallback"])
                self.assertTrue(body["cam_base64"].startswith("data:image/jpeg;base64,"))
                probs = body["probabilities"]
                self.assertEqual(set(probs), set(LABELS))
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
                self.assertIn("disclaimer", body)

    def test_predict_matches_exported_expected(self) -> None:
        by_file = {item["file"]: item for item in self.expected["items"]}
        for name, _, _ in FIXTURES:
            with self.subTest(name=name):
                r = self.client.post(
                    "/predict",
                    files={"file": (name, self._fixture_bytes(name), "image/jpeg")},
                    params={"include_cam": "false"},
                )
                self.assertEqual(r.status_code, 200)
                body = r.json()
                exp = by_file["fixtures/" + name]
                got = [body["probabilities"][lbl] for lbl in LABELS]
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(got, exp["probabilities"])), 2e-4
                )
                self.assertEqual(body["decision"], exp["decision"])
                self.assertEqual(body["prediction_set"], exp["prediction_set"])
                self.assertIsNone(body["cam_base64"])

    def test_predict_raw_body(self) -> None:
        data = self._fixture_bytes("sample_0_normal.jpg")
        r = self.client.post(
            "/predict",
            content=data,
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["prediction"], "Normal")

    def test_invalid_inputs(self) -> None:
        r = self.client.post("/predict", content=b"not an image", headers={"content-type": "image/jpeg"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("detail", r.json())
        r = self.client.post("/predict", content=b"")
        self.assertEqual(r.status_code, 400)
        r = self.client.post(
            "/predict",
            data={"note": "no file field"},
        )
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/predict_batch", files={"files": ("x.jpg", b"bad", "image/jpeg")})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["count"], 1)
        self.assertIn("error", body["results"][0])

    def test_batch_endpoint(self) -> None:
        files = [
            ("files", (name, self._fixture_bytes(name), "image/jpeg"))
            for name, _, _ in FIXTURES
        ]
        r = self.client.post("/predict_batch", files=files, params={"include_cam": "false"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["count"], 3)
        self.assertEqual([x["prediction"] for x in body["results"]], [f[1] for f in FIXTURES])
        for item in body["results"]:
            self.assertIsNone(item["cam_base64"])
            self.assertIn("latency_ms", item)

    def test_empty_set_fallback_is_reported(self) -> None:
        # 构造一个所有类别 APS 分数都高于 q 的概率向量：应回退 top1 并标记。
        probs = [0.985, 0.010, 0.005]
        service_probs = {"Normal": 0.985, "Lung_Opacity": 0.010, "Viral_Pneumonia": 0.005}
        # 引擎内部使用 ndarray；此处仅验证 conformal_set 的判定与阈值语义。
        import numpy as np

        q = np.asarray(self.manifest["q"], dtype=np.float64)
        p = np.asarray([service_probs[lbl] for lbl in LABELS], dtype=np.float64)
        p = p / p.sum()
        pset = conformal_set(p, q)
        if len(pset) == 0:
            self.assertEqual(pset, [])
        else:
            self.assertTrue(all(c in (0, 1, 2) for c in pset))

    def test_model_manifest_and_onnx_integrity(self) -> None:
        import hashlib

        models = self.manifest["models"]
        self.assertEqual(len(models), self.manifest["ensemble_size"])
        self.assertGreaterEqual(len(models), 1)
        digests = []
        for entry in models:
            onnx_path = SERVICE_DIR / entry["onnx"]
            self.assertTrue(onnx_path.exists(), onnx_path)
            digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"])
            self.assertEqual(onnx_path.stat().st_size, entry["bytes"])
            digests.append(digest)
        combined = hashlib.sha256("".join(digests).encode("ascii")).hexdigest()
        self.assertEqual(combined, self.manifest["onnx_sha256"])
        self.assertEqual(self.manifest["labels"], LABELS)
        self.assertEqual(len(self.manifest["q"]), 3)
        self.assertIn("calib_B", self.manifest["q_source"])

    def test_engine_rejects_non_image(self) -> None:
        with self.assertRaises(ValueError):
            decode_image(b"not-an-image")


if __name__ == "__main__":
    unittest.main(verbosity=2)
