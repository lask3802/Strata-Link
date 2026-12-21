"""Unit & integration tests for Nemotron Cascade 3 serve support (nemotron3_kind + nemotron3_dialect + server hooks)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import strata_tokenizer as ST
from serve import frontend, nemotron3_dialect, nemotron3_kind, server


MINI_NEMOTRON_JINJA = """\
{%- set enable_thinking = enable_thinking if enable_thinking is defined else True -%}
{%- for m in messages -%}
{{- '<|im_start|>' ~ m.role ~ '\\n' ~ m.content ~ '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n<think>' if enable_thinking else '<|im_start|>assistant\\n<think></think>' -}}
{%- endif -%}
"""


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

    def test_engine_args_translates_native_and_pool_workers(self):
        cfg = {
            "arch": "nemotron3",
            "args": ["--serve", "--native", "/tmp/cascade3.gguf", "--ctx", "8192", "--batch", "32", "--pool-workers", "12"],
        }
        args = server.engine_args(cfg, announce=False)
        self.assertNotIn("--serve", args)
        self.assertNotIn("--native", args)
        self.assertIn("--model", args)
        self.assertEqual(args[args.index("--model") + 1], "/tmp/cascade3.gguf")
        self.assertNotIn("--pool-workers", args)
        self.assertIn("--threads", args)
        self.assertEqual(args[args.index("--threads") + 1], "12")
        self.assertIn("--batch", args)

    def test_short_flag_m_triggers_shape_tokenizer_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            fake_gguf = td / "custom.gguf"
            fake_gguf.write_bytes(b"GGUF")
            tok_dir = td / "tok"
            called = {}
            orig = ST.extract_dir
            def fake_extract(gguf_path, out_dir):
                called["gguf"] = Path(gguf_path)
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "vocab.json").write_text("{}", encoding="utf-8")
                return {}
            ST.extract_dir = fake_extract
            try:
                ok = server._ensure_shape_tokenizer(
                    {"arch": "nemotron3", "cwd": str(td), "args": ["-m", str(fake_gguf)]},
                    tok_dir,
                )
            finally:
                ST.extract_dir = orig
            self.assertTrue(ok)
            self.assertEqual(called.get("gguf"), fake_gguf)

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


class Nemotron3DialectAndTokenizerTests(unittest.TestCase):
    def test_thinking_kwargs_and_default_off(self):
        nemotron3_dialect.set_default(nemotron3_kind.thinking_default({"thinking": "off"}))
        self.assertFalse(nemotron3_dialect.wants_thinking({}))
        self.assertTrue(nemotron3_dialect.wants_thinking({"enable_thinking": True}))
        nemotron3_dialect.set_default("on")
        self.assertTrue(nemotron3_dialect.wants_thinking({}))
        self.assertFalse(nemotron3_dialect.wants_thinking({"enable_thinking": False}))
        self.assertFalse(nemotron3_dialect.wants_thinking({"reasoning_effort": "none"}))
        self.assertTrue(nemotron3_dialect.wants_thinking({"reasoning_effort": "high"}))
        kw = nemotron3_dialect.template_kwargs({"reasoning_effort": "off"})
        self.assertEqual(kw, {"enable_thinking": False, "truncate_history_thinking": True})

    def test_tekken_pre_tokenizer_and_single_bos(self):
        self.assertEqual(ST.pre_tokenizer_kind("tekken"), "tekken")
        # Build tiny tekken byte-level vocab covering digits, ASCII letters, and special tokens
        vocab_list = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        types = [3, 3, 3, 3, 3, 4, 4]
        for b in range(256):
            tok = ST.BYTE_TO_UNICODE[b]
            if tok not in vocab_list:
                vocab_list.append(tok)
                types.append(1)
        tok = ST.Tokenizer(vocab_list, [], types, pre="tekken", special_ids={"tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 4})
        # Single-digit \p{N} splitting produces 1 token per digit
        pieces = tok._split("17 * 23")
        self.assertEqual(pieces, ["1", "7", " *", " ", "2", "3"])

        with tempfile.TemporaryDirectory() as td:
            tpl_file = Path(td) / "chat_template.jinja"
            tpl_file.write_text(MINI_NEMOTRON_JINJA, encoding="utf-8")
            tpl = frontend.ChatTemplate(tpl_file)

            class FakeEng:
                nemotron3_engine = True
                max_context = 2048
                info = {"images": 0}

            svc = server.Service(FakeEng(), tok, tpl, "nemotron3")
            svc.add_bos_token = True
            svc.bos_id = 1
            ids = svc.encode_prompt([{"role": "user", "content": "hi"}], None, {"enable_thinking": False})
            self.assertEqual(ids[0], 1)
            self.assertEqual(ids.count(1), 1)
            # Image request must fail cleanly with Nemotron3 text-only message
            with self.assertRaises(ValueError) as ctx:
                svc.prepare(
                    [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image", "source": "data:image/png;base64,AA=="}]}],
                    None,
                    {},
                )
            self.assertIn("text-only", str(ctx.exception))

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

    def test_jinja_template_thinking_toggle(self):
        env_tpl = os.environ.get("NEMOTRON3_CHAT_TEMPLATE")
        with tempfile.TemporaryDirectory() as td:
            if env_tpl and Path(env_tpl).is_file():
                tpl_path = Path(env_tpl)
            else:
                tpl_path = Path(td) / "chat_template.jinja"
                tpl_path.write_text(MINI_NEMOTRON_JINJA, encoding="utf-8")
            ct = frontend.ChatTemplate(tpl_path)
            msgs = [{"role": "user", "content": "Hello"}]
            r_on = ct.render(msgs, **nemotron3_dialect.template_kwargs({"enable_thinking": True}))
            r_off = ct.render(msgs, **nemotron3_dialect.template_kwargs({"enable_thinking": False}))
            self.assertIn("<|im_start|>user\nHello<|im_end|>", r_on)
            self.assertTrue(r_on.endswith("<|im_start|>assistant\n<think>"))
            self.assertTrue(r_off.endswith("<|im_start|>assistant\n<think></think>"))


if __name__ == "__main__":
    unittest.main()
