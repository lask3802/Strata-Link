"""Unit & integration tests for Nemotron Cascade 3 serve support (nemotron3_kind + nemotron3_dialect + server hooks)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend, nemotron3_dialect, nemotron3_kind, server


class Nemotron3KindTests(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(nemotron3_kind.is_nemotron3({"arch": "nemotron3"}))
        self.assertTrue(nemotron3_kind.is_nemotron3({"arch": "nemotron_h_moe"}))
        self.assertTrue(nemotron3_kind.is_nemotron3({"exe": "/opt/bin/strata-nemotron3"}))
        self.assertTrue(nemotron3_kind.is_nemotron3({"exe": "C:\\strata\\strata-nemotron3.exe"}))
        self.assertFalse(nemotron3_kind.is_nemotron3({"arch": "qwen3_next", "exe": "strata-engine"}))

        self.assertTrue(nemotron3_kind.is_nemotron3_model_path("nvidia-Nemotron-Labs-Cascade-3-30B-A3B.Q4_0.gguf"))
        self.assertFalse(nemotron3_kind.is_nemotron3_model_path("Qwen3.8-Flash-Next.gguf"))
        self.assertFalse(nemotron3_kind.is_nemotron3_model_path("NemoChonk-Nano-95B.strata"))

    def test_parse_info_and_stat(self):
        line = "arch=nemotron3 gguf_arch=nemotron_h_moe layers=52 mamba=23 moe=23 attn=6 hidden=2688 vocab=131072 experts=128 topk=6 max_ctx=1048576 images=0 drafter=none"
        info = nemotron3_kind.parse_info(line)
        self.assertEqual(info["arch"], "nemotron3")
        self.assertEqual(info["layers"], "52")
        self.assertEqual(info["vocab"], "131072")

        st = nemotron3_kind.parse_stat("STAT decode_tps=8.42 prefill_tps=15.30 ignored=99")
        self.assertAlmostEqual(st["decode_tps"], 8.42)
        self.assertAlmostEqual(st["prefill_tps"], 15.30)
        self.assertNotIn("ignored", st)

    def test_engine_args_preserves_and_translates_pool_workers(self):
        cfg = {
            "arch": "nemotron3",
            "args": ["--serve", "--model", "/tmp/cascade3.gguf", "--ctx", "8192", "--pool-workers", "12"],
        }
        args = server.engine_args(cfg, announce=False)
        self.assertNotIn("--serve", args)
        self.assertNotIn("--pool-workers", args)
        self.assertIn("--threads", args)
        self.assertEqual(args[args.index("--threads") + 1], "12")

    def test_sampling_keys_and_refuse(self):
        keys = server.StrataEngine.sampling_keys(
            {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "min_p": 0.05, "seed": 7, "repetition_penalty": 1.2},
            nemotron3=True,
        )
        self.assertIn("temperature=0.6", keys)
        self.assertIn("top_p=0.95", keys)
        self.assertIn("top_k=40", keys)
        self.assertIn("min_p=0.05", keys)
        self.assertIn("seed=7", keys)
        self.assertNotIn("repetition_penalty", keys)

        class FakeEng:
            nemotron3_engine = True

        nemotron3_kind.refuse(FakeEng(), {"temperature": 0.6, "min_p": 0.05})
        with self.assertRaises(ValueError):
            nemotron3_kind.refuse(FakeEng(), {"logprobs": True})
        with self.assertRaises(ValueError):
            nemotron3_kind.refuse(FakeEng(), {"repetition_penalty": 1.1})
        with self.assertRaises(ValueError):
            nemotron3_kind.refuse(FakeEng(), {"frequency_penalty": 0.5})


class Nemotron3DialectTests(unittest.TestCase):
    def test_thinking_kwargs(self):
        nemotron3_dialect.set_default("on")
        self.assertTrue(nemotron3_dialect.wants_thinking({}))
        self.assertFalse(nemotron3_dialect.wants_thinking({"enable_thinking": False}))
        self.assertFalse(nemotron3_dialect.wants_thinking({"reasoning_effort": "none"}))
        self.assertTrue(nemotron3_dialect.wants_thinking({"reasoning_effort": "high"}))
        kw = nemotron3_dialect.template_kwargs({"reasoning_effort": "off"})
        self.assertEqual(kw, {"enable_thinking": False, "truncate_history_thinking": True})

    def test_native_output_parser_handles_nemotron_tool_call_and_think(self):
        parser = frontend.OutputParser(thinking=True)
        chunks = [
            "Checking weather.\n</think>\n",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>",
        ]
        reasoning, content, calls = [], [], []
        for ch in chunks:
            for ev in parser.feed(ch):
                if ev.kind == "reasoning":
                    reasoning.append(ev.text)
                elif ev.kind == "content":
                    content.append(ev.text)
                elif ev.kind == "tool_call" and ev.call is not None:
                    calls.append(ev.call)
        for ev in parser.finish():
            if ev.kind == "tool_call" and ev.call is not None:
                calls.append(ev.call)
        self.assertIn("Checking weather.", "".join(reasoning))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Taipei"})

    def test_official_jinja_template_if_available(self):
        tpl_path = Path("/home/lask/hm-work/strata-33fd/chat_template.jinja")
        if not tpl_path.is_file():
            self.skipTest("official chat_template.jinja not downloaded in scratch dir")
        ct = frontend.ChatTemplate(tpl_path)
        msgs = [{"role": "user", "content": "Hello"}]
        r_on = ct.render(msgs, **nemotron3_dialect.template_kwargs({"enable_thinking": True}))
        r_off = ct.render(msgs, **nemotron3_dialect.template_kwargs({"enable_thinking": False}))
        self.assertIn("<|im_start|>user\nHello<|im_end|>", r_on)
        self.assertTrue(r_on.endswith("<|im_start|>assistant\n<think>"))
        self.assertTrue(r_off.endswith("<|im_start|>assistant\n<think></think>"))


if __name__ == "__main__":
    unittest.main()
