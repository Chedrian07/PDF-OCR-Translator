"""Smoke-test the installed CUDA service wheel without initializing a GPU."""

import json
import runpy
import unittest
from importlib.metadata import distribution
from importlib.util import find_spec

import numpy as np

from ocr_wheel import BUILD


class OCRInstallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wheel = distribution("sglang")
        # The SGLang package initializer can require a GPU. Test the installed
        # adapter directly so the image build also works on CPU-only builders.
        cls.codec = runpy.run_path(str(cls.wheel.locate_file("sglang/_ocr_json.py")))

    def test_build_and_dependencies(self):
        self.assertIn(f"Build: {BUILD}", self.wheel.read_text("WHEEL").splitlines())
        for name in ("orjson", "outlines", "diskcache"):
            self.assertIsNone(find_spec(name), name)

    def test_response_and_sorted_keys(self):
        data = {"문서": "첫 쪽 🌊", "array": np.array([3, 4]), 2: np.int64(17)}
        response = self.codec["OCRJSONResponse"](data, status_code=201)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.media_type, "application/json")
        self.assertEqual(json.loads(response.body), {"문서": "첫 쪽 🌊", "array": [3, 4], "2": 17})
        self.assertEqual(self.codec["dumps"]({"z": 1, "a": 2}, order="sorted"), b'{"a":2,"z":1}')

    def test_input_and_validation_errors(self):
        loads = self.codec["loads"]
        for payload in ('{"p":1}', b'{"p":1}', bytearray(b'{"p":1}')):
            self.assertEqual(loads(payload), {"p": 1})
        for invalid in (b'{"p":', b"[NaN]", b'{"p":"\xff"}'):
            with self.assertRaises(json.JSONDecodeError) as exc:
                loads(invalid)
            self.assertIsInstance(exc.exception.pos, int)
            self.assertTrue(exc.exception.msg)


if __name__ == "__main__":
    unittest.main()
