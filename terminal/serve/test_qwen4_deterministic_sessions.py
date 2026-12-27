"""Live CUDA regression for deterministic Qwen4 with implicit prompt-cache settings.

Set STRATA_QWEN4_SESSION_CONFIG to a solo serve JSON with an absolute exe, pack,
native GGUF and expert profile in args. The two processes take turns on one GPU.
Run from terminal with python -m unittest serve.test_qwen4_deterministic_sessions.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine
from serve.split import SplitEngine
from tools.strata_tokenizer import Tokenizer


@unittest.skipUnless(os.getenv("STRATA_QWEN4_SESSION_CONFIG"), "needs a local Qwen4 CUDA pack and engine")
class DeterministicSessions(unittest.TestCase):
    def test_handoff_save_unload_and_cold_followups(self):
        cfg = json.loads(Path(os.environ["STRATA_QWEN4_SESSION_CONFIG"]).read_text())
        args = cfg["args"]
        self.assertNotIn("--prompt-cache", args)
        if "--deterministic" not in args:
            args.append("--deterministic")
        tokenizer = Tokenizer.from_gguf(args[args.index("--native") + 1])

        def encode(text):
            return tokenizer.encode(text, parse_special=True)

        def generate(engine, ids, count=64):
            return [t for t in engine.generate(ids, count, {"temperature": 0}, threading.Event())
                    if t is not None]

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)

        # A single small GPU cannot hold both engines. Release the prefill process
        # after its real SAVE and start the decoder before SplitEngine calls RESTORE.
        class Prefill(StrataEngine):
            def session_file(self, *args, **kwargs):
                try:
                    return super().session_file(*args, **kwargs)
                finally:
                    self.unload()
                    decode.restart(tries=1)

        def start(role, engine_type=StrataEngine, lazy=False):
            engine = engine_type(cfg["exe"], args + ["--conversation-spill-dir", str(work / role)],
                                 cwd=str(work), log=str(work / (role + ".log")), lazy=lazy)
            self.addCleanup(engine.close)
            return engine

        prefill, decode = start("prefill", Prefill), start("decode", lazy=True)
        split = SplitEngine(prefill, decode, min_tokens=32, work_dir=str(work))
        assistant = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        prompt = encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                        "<|im_start|>user\nExplain in two concise sentences why TCP_NODELAY reduces RPC latency."
                        + assistant)
        answer = generate(split, prompt)
        self.assertTrue(answer)
        self.assertEqual((split.stats["handed_over"], split.stats["fallbacks"]), (1, 0))
        self.assertEqual(decode.reused, len(prompt) - 1)

        service = Service(decode, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"),
                          model_name="qwen4")
        service.slot_save_path = str(work)
        for action in ("save", "restore"):
            status, data = service.slot_action("0", action, "answer.bin")
            self.assertEqual(status, 200, data)
        history = prompt + answer
        self.assertTrue(generate(decode, history, 1))
        self.assertGreater(decode.reused, 0)

        branches = []
        for question in ("When is it better to leave Nagle enabled?", "Show a short Python example.",
                         "Explain the tradeoffs in one paragraph."):
            ids = history + encode("\n<|im_start|>user\n" + question + assistant)
            actual = generate(decode, ids)
            self.assertEqual(decode.last["reused"], 0)
            self.assertTrue(actual)
            branches.append((ids, actual))

        service.session_on_unload = True
        self.assertEqual(service.unload(), "unloaded")
        self.assertTrue(service.restore_after_load)
        self.assertTrue(Path(service.restore_after_load).is_file())
        reference = start("reference")
        reference.session_file("restore", str(service.restore_after_load))
        self.assertTrue(generate(reference, ids + actual, 1))
        self.assertGreater(reference.reused, 0)
        for ids, actual in branches:
            self.assertEqual(actual, generate(reference, ids))
            self.assertEqual(reference.last["reused"], 0)
