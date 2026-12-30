"""Offline invariants. Never discover GPUs, launch models or open sockets."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from host import read_stream
from report import aggregate, render


class Qualification(unittest.TestCase):
    def test_truncated_sse_is_never_a_result(self):
        for buf in (b'data: [DONE]\n', b'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n'):
            with self.assertRaises(ValueError):
                read_stream(io.BytesIO(buf))

    def test_correlated_sse(self):
        result = read_stream([
            b'data: {"choices":[{"delta":{"tool_calls":[{"id":"sample","index":0}]}}]}',
            b'data: {"choices":[{"finish_reason":"tool_calls","delta":{}}]}',
            b'data: [DONE]',
        ])
        self.assertEqual(result["choices"][0]["message"]["tool_calls"], [{"id": "sample"}])

    def run_file(self, path, draft, mismatch=False, incomplete=False):
        records = [
            dict(event="start", model="qwen4", schema=1, repeats=5, tokens=256, draft=draft,
                 sgt="2026-12-30T00:00:00+08:00", server_sha256="abc", weights="Qwen4-35B-A3B-IQ4.gguf",
                 model_bytes=42, engine_sha256="def", kv_requested="int8", ctx_limit=4096,
                 reserve_mib=4096),
            dict(event="ready", gpu=dict(name="test", capacity_mib=4096, driver="test"),
                 kv="int8", kv_swa=None, source="strata_info"),
            dict(event="tool_pass", stream=False), dict(event="tool_pass", stream=True),
        ]
        for i in range(-1, 5):
            records.append(dict(event="turn", case="code", index=i, warmup=i < 0,
                                prompt_hash=str(i) if not mismatch else "other", seed=None,
                                input_tokens=48, temperature=0, output_tokens=256, offered=10 if draft else 0,
                                accepted=4 if draft else 0, http_s=1,
                                decode_tps=9999 if i == -1 else (200 if draft else 100) + i))
        if not incomplete:
            records.append(dict(event="complete", board_peak_mib=1000, median_cpu_pct=10))
        with path.open("x", encoding="utf8") as stream:
            for row in records:
                print(json.dumps(row), file=stream)
        return path

    def test_no_overclaim(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            a = self.run_file(tmp/"a", False)
            b = self.run_file(tmp/"b", True)
            platform, rows = aggregate([a, b])
            self.assertEqual((rows[0]["plain_tps"], rows[0]["draft_tps"]), (102, 202))
            svg = render(platform, rows)
            ET.fromstring(svg)
            self.assertIn("202.0", svg)
            self.assertNotIn("9999", svg)
            device, single = aggregate([b], draft_only=True)
            self.assertIsNone(single[0]["change_pct"])
            self.assertIsNone(single[0]["plain_tps"])
            self.assertNotIn("CHANGE", render(device, single))
            with self.assertRaises(ValueError):
                aggregate([a], draft_only=True)
            for invalid in ([a], [a, a], [a, self.run_file(tmp/"bad", True, mismatch=True)],
                            [a, self.run_file(tmp/"interrupted", True, incomplete=True)]):
                with self.assertRaises(ValueError):
                    aggregate(invalid)


if __name__ == "__main__":
    unittest.main()
