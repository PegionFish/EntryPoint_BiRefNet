"""module.toml 关键字段断言（tomllib，系统 python 可跑）。

验收点：id 与模块目录名一致、category/genre、backends 词表与默认后端、
requirements_by_backend(M2) 四文件齐备、capability matte(image→image)、
模型档声明（id 集合与唯一性、每档来源字段合法性、镜像规则、变体级显存/体积估算）、
target_dir 已被 .gitignore 覆盖。

断言刻意写成**与权重来源无关**的形式：url 只校验 scheme/host 合法与落盘载荷后缀，
sha256 只校验小写 hex 形状，显存/体积只校验取值域与模块级一致性——不硬编码具体
URL 或某次实测数字，以后再换源（HuggingFace ↔ ModelScope ↔ 其它直链）或回填新的
实测值不会再次过时。
"""

import re
import tomllib
import unittest
from pathlib import Path
from urllib.parse import urlparse

MODULE_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = MODULE_DIR / "module.toml"

CATEGORY_ENUM = {"asr", "tts", "denoise", "ocr", "image", "translate", "video", "face", "custom"}
BACKEND_ENUM = {"cuda", "rocm", "openvino", "directml", "vulkan", "cpu"}
IO_ENUM = {"audio", "video", "image", "text", "json", "file"}
SOURCE_ENUM = {"huggingface", "modelscope", "url"}
REPO_SOURCE_ENUM = {"huggingface", "modelscope"}
# 允许的权重直链 host（换源只需在此增补，断言里不硬编码具体 URL）
URL_HOST_ALLOWLIST = {"huggingface.co", "hf-mirror.com", "modelscope.cn"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_ID_RE = re.compile(r"^[^/\s]+/[^/\s]+$")

# 当前清单声明的模型档（增删档位时同步此处）
EXPECTED_MODEL_IDS = {
    "birefnet-general",
    "birefnet-portrait",
    "birefnet-v2-dis5k",
}


class BirefnetManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.models = cls.m["models"]

    def test_identity_and_classification(self):
        mod = self.m["module"]
        # 历史遗留断言 id == "onnx-matting" 已废（那是旧 venv 目录名）：
        # id 必须与模块目录名一致
        self.assertEqual(mod["id"], MODULE_DIR.name)
        self.assertEqual(mod["id"], "birefnet")
        self.assertIn(mod["category"], CATEGORY_ENUM)
        self.assertEqual(mod["category"], "image")
        self.assertEqual(mod["genre"], "matting")

    def test_backends_order_and_default(self):
        compute = self.m["compute"]
        self.assertEqual(compute["backends"], ["cuda", "rocm", "openvino", "cpu"])
        self.assertLessEqual(set(compute["backends"]), BACKEND_ENUM)
        self.assertEqual(compute["default_backend"], "cuda")
        self.assertIn(compute["default_backend"], compute["backends"])

    def test_requirements_by_backend_all_three_files(self):
        rbb = self.m["runtime"]["requirements_by_backend"]
        self.assertEqual(
            rbb,
            {
                "cuda": "requirements-cuda.txt",
                "rocm": "requirements-rocm.txt",
                "openvino": "requirements-openvino.txt",
            },
        )
        for rel in rbb.values():
            self.assertTrue((MODULE_DIR / rel).is_file(), f"missing file: {rel}")
        # cpu 回退 requirements.txt 必须存在
        self.assertTrue((MODULE_DIR / self.m["runtime"]["requirements"]).is_file())

    def test_compute_env_device_injection(self):
        env = self.m["compute"]["env"]
        self.assertEqual(env["cuda"]["CUDA_VISIBLE_DEVICES"], "{device_index}")
        self.assertEqual(env["rocm"]["HIP_VISIBLE_DEVICES"], "{device_index}")
        self.assertEqual(env["openvino"]["OPENVINO_DEVICE"], "{device_name}")

    def test_capability_matte_image_to_image(self):
        caps = {c["name"]: c for c in self.m["interface"]["capabilities"]}
        self.assertIn("matte", caps)
        cap = caps["matte"]
        self.assertIn(cap["input_type"], IO_ENUM)
        self.assertIn(cap["output_type"], IO_ENUM)
        self.assertEqual(cap["input_type"], "image")
        self.assertEqual(cap["output_type"], "image")
        # model 参数说明须覆盖全部已声明模型档（新增档位时防文档漂移）
        desc = cap["params"]["model"]["description"]
        for model_id in EXPECTED_MODEL_IDS:
            with self.subTest(model=model_id):
                self.assertIn(model_id, desc)

    def test_model_ids_unique_and_expected(self):
        ids = [m["id"] for m in self.models]
        self.assertEqual(len(ids), len(set(ids)), "模型 id 必须模块内唯一")
        self.assertEqual(set(ids), EXPECTED_MODEL_IDS)

    def test_model_source_fields_are_wellformed(self):
        for model in self.models:
            with self.subTest(model=model["id"]):
                self.assertIn(model["source"], SOURCE_ENUM)
                self.assertTrue(model["target_dir"])
                if model["source"] in REPO_SOURCE_ENUM:
                    self.assertRegex(model["repo_id"], REPO_ID_RE)
                else:  # source = "url"：单文件直链
                    self.assertNotIn("repo_id", model)
                    parsed = urlparse(model["url"])
                    self.assertEqual(parsed.scheme, "https")
                    self.assertIn(parsed.hostname, URL_HOST_ALLOWLIST)
                    # adapter 消费 *.onnx：直链尾段须是 ONNX 载荷
                    self.assertTrue(
                        parsed.path.endswith(".onnx"),
                        f"url 尾段不是 .onnx: {model['url']}",
                    )

    def test_mirrors_follow_spec_rules(self):
        # MODULE_SPEC §2.4：mirror 源须与主源不同、只允许仓库类来源、repo_id 非空
        for model in self.models:
            for mirror in model.get("mirrors", []):
                with self.subTest(model=model["id"], mirror=mirror.get("repo_id")):
                    self.assertIn(mirror["source"], REPO_SOURCE_ENUM)
                    self.assertNotEqual(mirror["source"], model["source"])
                    self.assertRegex(mirror["repo_id"], REPO_ID_RE)

    def test_sha256_declarations_are_lowercase_hex(self):
        for model in self.models:
            if "sha256" in model:
                with self.subTest(model=model["id"], field="sha256"):
                    self.assertRegex(model["sha256"], SHA256_RE)
            for rel, digest in model.get("sha256s", {}).items():
                with self.subTest(model=model["id"], file=rel):
                    self.assertRegex(digest, SHA256_RE)

    def test_variant_estimates_positive_and_consistent(self):
        compute = self.m["compute"]
        for model in self.models:
            with self.subTest(model=model["id"]):
                if "size_estimate_mb" in model:
                    self.assertGreater(model["size_estimate_mb"], 0)
                if "vram_estimate_mb" in model:
                    self.assertGreaterEqual(
                        model["vram_estimate_mb"], compute["min_vram_mb"]
                    )
        defaults = [m for m in self.models if m.get("default")]
        self.assertEqual(len(defaults), 1, "有且仅有一个默认模型档")
        self.assertEqual(defaults[0]["id"], "birefnet-general")
        # 默认档显存须与模块级估算一致（变体级缺省时回退模块级）
        self.assertEqual(
            defaults[0].get("vram_estimate_mb"), compute["vram_estimate_mb"]
        )

    def test_gitignore_covers_target_dirs(self):
        text = (MODULE_DIR / ".gitignore").read_text(encoding="utf-8")
        for entry in (".venv/", "__pycache__/", "*.pyc"):
            self.assertIn(entry, text)
        for model in self.models:
            with self.subTest(model=model["id"]):
                self.assertIn(f"{model['target_dir']}/", text)


if __name__ == "__main__":
    unittest.main()
