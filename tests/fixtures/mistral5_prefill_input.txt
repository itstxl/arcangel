import ctypes
import json
import os
import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from server.inkling_server import Engine, Mistral5Parser, Server, Tokenizer, filtered_probs, gguf_assets, load_gguf_template


class Pieces:
    pieces = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "reason", "answer",
              "weather", '{"city": "London"}', "timezone", '{"zone": "Europe/London"}', '{"broken":')

    def token_to_id(self, token):
        return self.pieces.index(token) if token in self.pieces else None

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(self.pieces[token] for token in tokens)


class Mistral5ParserTest(unittest.TestCase):
    def test_text_only_gguf_tool_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text("{{ bos_token }}[INST]{{ messages[0].content }}[/INST]")
            template = load_gguf_template(path, mistral5=True)
        server = SimpleNamespace(mistral5=True, args=SimpleNamespace(reasoning_effort="low"), tmpl=template)
        tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "read both"}]}],
                "tools": [tool]}
        prompt = Server.render(server, body)
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "read"', prompt)
        self.assertTrue(prompt.endswith('[/MODEL_SETTINGS][INST]read both[/INST]'))
        body["messages"].extend([
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": key, "function": {"name": "read", "arguments": json.dumps({"key": key})}}
                for key in ("a", "b")]},
            {"role": "tool", "tool_call_id": "b", "content": "second"},
            {"role": "tool", "tool_call_id": "a", "content": "first"}])
        self.assertEqual(Server.render(server, body), prompt +
                         '[TOOL_CALLS]read[ARGS]{"key": "a"}[TOOL_CALLS]read[ARGS]{"key": "b"}</s>'
                         '[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS]')
        body["tool_choice"] = "none"
        self.assertNotIn("[AVAILABLE_TOOLS]", Server.render(server, body))

    def test_reasoning_and_parallel_calls(self):
        parser = Mistral5Parser(Pieces())
        for token in (0, 4, 1, 5, 2, 6, 3, 7, 2, 8, 3, 9):
            parser.feed(token)
        parser.finish()
        events = parser.take()
        self.assertEqual(events[:2], [("reasoning", "reason"), ("content", "answer")])
        self.assertEqual([k for k, _ in events[2:]], ["tool", "tool"])
        self.assertEqual([c["function"]["name"] for c in parser.tool_calls], ["weather", "timezone"])
        self.assertEqual(json.loads(parser.tool_calls[1]["function"]["arguments"]), {"zone": "Europe/London"})

    def test_min_p_filters_the_lowest_probability_token(self):
        ids, probs = filtered_probs(np.log([0.6, 0.39, 0.01]), 1.0, 1.0, 0, 0.02)
        np.testing.assert_equal(ids, [0, 1])
        np.testing.assert_allclose(probs, np.array([0.6, 0.39]) / 0.99)

    def test_incomplete_call_is_ignored(self):
        parser = Mistral5Parser(Pieces())
        for token in (2, 6, 3, 10):
            parser.feed(token)
        parser.finish()
        self.assertEqual(parser.take(), [])


@unittest.skipUnless(os.environ.get("ARCANGEL_TEST_NANO"), "requires a Nano GGUF and Intel Arc GPU")
class Mistral5EngineTest(unittest.TestCase):
    def open_engine(self, context, chunk):
        path = str(Path(os.environ["ARCANGEL_TEST_NANO"]).resolve())
        lib = Path(os.environ.get("ARCANGEL_TEST_LIB", "build/libinkling.so")).resolve()
        engine = Engine(lib, path, context, chunk, kv_bits=16)
        engine.lib.ink_close.argtypes = [ctypes.c_void_p]
        engine.lib.ink_close.restype = None
        self.addCleanup(engine.lib.ink_close, engine.h)
        self.assertEqual(engine.arch, 2)
        tok = Tokenizer.from_file(str(gguf_assets(path, "mistral5") / "tokenizer.json"))
        return engine, tok

    def test_prefill_and_partial_commit(self):
        engine, tok = self.open_engine(512, 16)
        prompt = '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Reply with just the word: ready[/INST]'
        tokens = tok.encode(prompt, add_special_tokens=False).ids
        engine.prefill(tokens, 0)
        pos = len(tokens)
        engine.check(engine.lib.ink_save(engine.h, 1, pos))
        self.assertTrue(np.isfinite(engine.logits).all())
        base_logits = engine.logits.copy()
        reference = os.environ.get("ARCANGEL_TEST_NANO_REFERENCE")
        if reference:
            reference_dir = Path(reference)
            self.assertEqual(tokens, [int(line) for line in (reference_dir / "tokens.txt").read_text().splitlines()])
            gold = np.fromfile(reference_dir / "s0_logits.bin", dtype=np.float32, offset=32)
            self.assertEqual(int(base_logits.argmax()), int(gold.argmax()))
            def log_probs(logits):
                centered = logits.astype(np.float64) - logits.max()
                return centered - np.log(np.exp(centered).sum())
            expected, actual = log_probs(gold), log_probs(base_logits)
            self.assertLess(float(np.sum(np.exp(expected) * (expected - actual))), 0.03)
        first = int(base_logits.argmax())
        proposal = engine.mtp_draft(first, pos, 2) if engine.has_mtp else [tokens[14], tokens[15]]
        checked = engine.verify([first, *proposal], pos).copy()
        self.assertTrue(np.isfinite(checked).all())
        engine.commit(1)
        engine.step(proposal[0], pos + 1)
        rolled_back = engine.logits.copy()
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), pos)
        engine.step(first, pos)
        engine.step(proposal[0], pos + 1)
        np.testing.assert_allclose(rolled_back, engine.logits, atol=2e-4, rtol=2e-5)

    @unittest.skipUnless(os.environ.get("ARCANGEL_TEST_NANO_LONG"), "requires a long Nano prefill run")
    def test_prefill_sparse_boundary(self):
        engine, tok = self.open_engine(4096, 2048)
        source = Path(__file__).read_text() * 4
        ids = tok.encode("<s>[INST]Review this code.\n" + source, add_special_tokens=False).ids
        # The first 2,048 keys use dense attention. Cross the boundary with a
        # partial tile, then check the same final token on the decode path.
        engine.prefill(ids[:2048], 0)
        engine.check(engine.lib.ink_save(engine.h, 1, 2048))
        engine.prefill(ids[2048:2113], 2048)
        batch = engine.logits.copy()
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), 2048)
        engine.prefill(ids[2048:2112], 2048)
        engine.step(ids[2112], 2112)

        def log_probs(values):
            x = values.astype(np.float64) - values.max()
            return x - np.log(np.exp(x).sum())

        a, b = log_probs(batch), log_probs(engine.logits)
        self.assertLess(float(np.sum(np.exp(a) * (a - b))), 0.03)
