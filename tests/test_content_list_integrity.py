import importlib.util
import sys
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass


def install_lightweight_import_stubs():
    lightrag_module = types.ModuleType("lightrag")
    lightrag_utils = types.ModuleType("lightrag.utils")
    lightrag_utils.logger = FakeLogger()
    lightrag_utils.compute_mdhash_id = lambda value, prefix="": f"{prefix}test"
    sys.modules.setdefault("lightrag", lightrag_module)
    sys.modules.setdefault("lightrag.utils", lightrag_utils)

    raganything_pkg = types.ModuleType("raganything")
    raganything_pkg.__path__ = [str(PROJECT_ROOT / "raganything")]
    sys.modules.setdefault("raganything", raganything_pkg)

    parser_stub = types.ModuleType("raganything.parser")
    parser_stub.MineruParser = object
    parser_stub.MineruExecutionError = RuntimeError
    parser_stub.get_parser = lambda *args, **kwargs: None
    sys.modules.setdefault("raganything.parser", parser_stub)


def load_project_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


install_lightweight_import_stubs()
utils_module = load_project_module(
    "raganything.utils", PROJECT_ROOT / "raganything" / "utils.py"
)
processor_module = load_project_module(
    "raganything.processor", PROJECT_ROOT / "raganything" / "processor.py"
)

ProcessorMixin = processor_module.ProcessorMixin
get_equation_text_and_format = utils_module.get_equation_text_and_format
get_table_body = utils_module.get_table_body
normalize_caption_list = utils_module.normalize_caption_list
separate_content = utils_module.separate_content


def load_audit_module():
    script_path = PROJECT_ROOT / "scripts" / "audit_content_list.py"
    spec = importlib.util.spec_from_file_location("audit_content_list", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["audit_content_list"] = module
    spec.loader.exec_module(module)
    return module


class ContentListIntegrityTests(unittest.TestCase):
    def test_separate_content_preserves_original_content_list_index(self):
        content = [
            {"type": "text", "text": "Before"},
            {"type": "image", "img_path": "/tmp/figure.png"},
            {"type": "text", "text": "After"},
            {"type": "table", "table_body": "| A | B |"},
        ]

        _, multimodal = separate_content(content)

        self.assertEqual([item["_content_list_index"] for item in multimodal], [1, 3])

    def test_table_alias_and_caption_normalization_feed_chunk_template(self):
        processor = ProcessorMixin()
        chunk = processor._apply_chunk_template(
            "table",
            {
                "table_data": [["Method", "Score"], ["RAGAnything", "95.2"]],
                "table_caption": "Performance table",
                "table_footnote": "Synthetic example",
            },
            "The table compares scores.",
        )

        self.assertEqual(get_table_body({"table_data": [["A", "B"]]}), [["A", "B"]])
        self.assertEqual(normalize_caption_list("Performance table"), ["Performance table"])
        self.assertIn("['Method', 'Score']", chunk)
        self.assertIn("Performance table", chunk)
        self.assertIn("Synthetic example", chunk)

    def test_equation_latex_alias_is_not_dropped_from_chunk_template(self):
        processor = ProcessorMixin()
        item = {
            "latex": "E = mc^2",
            "text": "Mass-energy equivalence",
        }

        equation_text, equation_format = get_equation_text_and_format(item)
        chunk = processor._apply_chunk_template("equation", item, "A physics equation.")

        self.assertEqual(equation_text, "E = mc^2\nDescription: Mass-energy equivalence")
        self.assertEqual(equation_format, "LaTeX")
        self.assertIn("E = mc^2", chunk)
        self.assertIn("Mass-energy equivalence", chunk)
        self.assertIn("Format: LaTeX", chunk)

    def test_audit_content_list_flags_placeholder_image_and_context(self):
        audit_module = load_audit_module()
        content_list = [
            {"type": "text", "text": "Intro", "page_idx": 0},
            {
                "type": "image",
                "img_path": "/absolute/path/to/figure.jpg",
                "image_caption": ["Architecture"],
                "page_idx": 5,
            },
        ]
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "content_list.json"
            input_path.write_text(
                audit_module.json.dumps(content_list), encoding="utf-8"
            )

            args = audit_module.parse_args(
                [
                    "--input",
                    str(input_path),
                    "--output-dir",
                    str(temp_path / "audit"),
                    "--context-window",
                    "1",
                ]
            )
            audit = audit_module.build_audit(args)

        self.assertEqual(audit.status, "blocked")
        messages = [finding.message for finding in audit.findings]
        self.assertTrue(any("placeholder" in message for message in messages))
        self.assertTrue(any("No page-window context" in message for message in messages))


if __name__ == "__main__":
    unittest.main()
