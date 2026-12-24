import ctypes
import json
import os
import unittest
import unittest.mock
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

    def test_no_reasoning_prompt_closes_thinking(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text("{{ bos_token }}[INST]{{ messages[0].content }}[/INST]")
            template = load_gguf_template(path, mistral5=True)
        server = SimpleNamespace(mistral5=True, args=SimpleNamespace(reasoning_effort="none"), tmpl=template)
        prompt = Server.render(server, {"messages": [{"role": "user", "content": "Hello"}]})
        self.assertIn('"reasoning_effort": "low"', prompt)
        self.assertTrue(prompt.endswith('[/INST][THINK][/THINK]'))
        server.args.reasoning_effort = "low"
        self.assertTrue(Server.render(server, {"messages": [{"role": "user", "content": "Hello"}]}).endswith('[/INST]'))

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
    def open_engine(self, context, chunk, skip=False):
        path = str(Path(os.environ["ARCANGEL_TEST_NANO"]).resolve())
        lib = Path(os.environ.get("ARCANGEL_TEST_LIB", "build/libinkling.so")).resolve()
        # The tests count drafts: keep the ones the drafter is unsure of.
        os.environ["ARCANGEL_MISTRAL5_DRAFT_SURE"] = "0"
        # Expert skipping (opt-in) approximates decode and short checks, not prompt processing: the consistency
        # checks route every expert.
        previous = os.environ.get("ARCANGEL_MISTRAL5_SKIP")
        os.environ["ARCANGEL_MISTRAL5_SKIP"] = "300" if skip else "0"
        try:
            engine = Engine(lib, path, context, chunk, kv_bits=16)
        finally:
            if previous is None:
                os.environ.pop("ARCANGEL_MISTRAL5_SKIP", None)
            else:
                os.environ["ARCANGEL_MISTRAL5_SKIP"] = previous
        engine.lib.ink_close.argtypes = [ctypes.c_void_p]
        engine.lib.ink_close.restype = None
        self.addCleanup(engine.lib.ink_close, engine.h)
        self.assertEqual(engine.arch, 2)
        expected = 8 if os.environ.get("ARCANGEL_MISTRAL5_KV8") == "1" else 16
        self.assertEqual(engine.kv_bits, expected)
        if engine.has_mtp and hasattr(engine.lib, "ink_mistral5_kv_bits"):
            expected_mtp = 16 if os.environ.get("ARCANGEL_MISTRAL5_MTP_KV8") == "0" else 8
            self.assertEqual(engine.mtp_kv_bits, expected_mtp)
        tok = Tokenizer.from_file(str(gguf_assets(path, "mistral5") / "tokenizer.json"))
        return engine, tok

    @staticmethod
    def divergence(expected, actual):
        """KL divergence between two rows of logits."""
        def log_probs(values):
            x = values.astype(np.float64) - values.max()
            return x - np.log(np.exp(x).sum())

        a, b = log_probs(expected), log_probs(actual)
        return float(np.sum(np.exp(a) * (a - b)))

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
        if engine.has_mtp:
            # MTP retains the prefix state computed by the batched check. Its arithmetic
            # can differ from two single-token steps, so compare the distributions.
            def log_probs(values):
                x = values.astype(np.float64) - values.max()
                return x - np.log(np.exp(x).sum())
            a, b = log_probs(rolled_back), log_probs(engine.logits)
            self.assertEqual(int(a.argmax()), int(b.argmax()))
            self.assertLess(float(np.sum(np.exp(a) * (a - b))), 0.03)
        else:
            np.testing.assert_allclose(rolled_back, engine.logits, atol=2e-4, rtol=2e-5)

    def test_expert_skipping_decodes(self):
        engine, tok = self.open_engine(512, 64, skip=True)
        tokens = tok.encode('<s>[INST]Write a C function that reverses a string in place.[/INST]', add_special_tokens=False).ids
        engine.prefill(tokens, 0)
        pos, token = len(tokens), int(engine.logits.argmax())
        for _ in range(24):
            engine.step(token, pos)
            self.assertTrue(np.isfinite(engine.logits).all())
            token, pos = int(engine.logits.argmax()), pos + 1
        checked = engine.verify([token, token, token], pos)
        self.assertTrue(np.isfinite(checked).all())

    def test_mtp_batched_prompt_matches_single_steps(self):
        engine, tok = self.open_engine(256, 64)
        if not engine.has_mtp:
            self.skipTest("requires an MTP head")
        tokens = tok.encode('<s>[INST]Reply with one word: ready[/INST]', add_special_tokens=False).ids
        engine.prefill(tokens, 0)
        first = int(engine.logits.argmax())
        batched = engine.mtp_draft(first, len(tokens), 2)
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, engine.SNAP_ZERO)), 0)
        for pos, token in enumerate(tokens):
            engine.step(token, pos)
        self.assertEqual(batched, engine.mtp_draft(first, len(tokens), 2))

    def test_long_greedy_check_partial_commit(self):
        engine, tok = self.open_engine(512, 64)
        if engine.max_greedy_check <= 8:
            self.skipTest("long greedy checks unavailable")
        prompt = '<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]Count from one to forty in words.[/INST]'
        tokens = tok.encode(prompt, add_special_tokens=False).ids
        engine.prefill(tokens, 0)
        pos = len(tokens)
        engine.check(engine.lib.ink_save(engine.h, 1, pos))
        batch = [int(engine.logits.argmax()), *(tokens * 2)[1:24]]
        # Keeping 10 of 24 reruns only the recurrent layers over the prefix. The next step must
        # match a plain prefill of the same tokens.
        self.assertEqual(len(engine.verify_argmax(batch, pos)), 24)
        engine.commit(10)
        engine.step(batch[10], pos + 10)
        replayed = engine.logits.copy()
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), pos)
        engine.prefill(batch[:10], pos)
        engine.step(batch[10], pos + 10)

        def log_probs(values):
            x = values.astype(np.float64) - values.max()
            return x - np.log(np.exp(x).sum())

        a, b = log_probs(engine.logits), log_probs(replayed)
        self.assertEqual(int(a.argmax()), int(b.argmax()))
        self.assertLess(float(np.sum(np.exp(a) * (a - b))), 0.03)

    def test_long_sample_check_partial_commit(self):
        engine, tok = self.open_engine(512, 64)
        if engine.max_sample_check <= 8:
            self.skipTest("long sampled checks unavailable")
        # Code, which the model is sure of: on a repetitive prompt two identical runs drift apart by a KL of 0.08, as
        # experts move between the GPU and the CPU.
        text = (Path(__file__).parent.parent / "server/inkling_server.py").read_text()[15000:18000]
        ids = tok.encode("<s>" + text, add_special_tokens=False).ids
        tokens, batch = ids[:30], ids[30:70]
        engine.prefill(tokens, 0)
        pos = len(tokens)
        engine.check(engine.lib.ink_save(engine.h, 1, pos))
        rows = engine.verify(batch, pos).copy()
        self.assertEqual(rows.shape, (40, engine.n_vocab))
        self.assertTrue(np.isfinite(rows).all())
        engine.commit(19)
        engine.step(batch[19], pos + 19)
        replayed = engine.logits.copy()
        replay_draft = engine.mtp_draft(int(replayed.argmax()), pos + 20, 1) if engine.has_mtp else None
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), pos)
        # Compare with the original full-model replay after the same check.
        previous = os.environ.get("ARCANGEL_MISTRAL5_REPLAY")
        os.environ["ARCANGEL_MISTRAL5_REPLAY"] = "0"
        try:
            engine.verify(batch, pos)
            engine.commit(19)
        finally:
            if previous is None:
                os.environ.pop("ARCANGEL_MISTRAL5_REPLAY", None)
            else:
                os.environ["ARCANGEL_MISTRAL5_REPLAY"] = previous
        engine.step(batch[19], pos + 19)
        self.assertEqual(int(replayed.argmax()), int(engine.logits.argmax()))
        self.assertEqual(int(rows[19].argmax()), int(engine.logits.argmax()))
        if engine.has_mtp:
            self.assertEqual(replay_draft, engine.mtp_draft(int(engine.logits.argmax()), pos + 20, 1))
        reforwarded = engine.logits.copy()
        # The replay must stay as close to token-at-a-time decoding as the full rerun.
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), pos)
        for i in range(20):
            engine.step(batch[i], pos + i)
        def kl(values, other):
            def log_probs(v):
                x = v.astype(np.float64) - v.max()
                return x - np.log(np.exp(x).sum())
            a, b = log_probs(values), log_probs(other)
            return float(np.sum(np.exp(a) * (a - b)))
        self.assertLess(kl(engine.logits, replayed), kl(engine.logits, reforwarded) + 0.01)
        self.assertLess(kl(reforwarded, replayed), 0.01)

    def test_prefill_automatic_chunk(self):
        # The engine picks its own chunk (0), and its buffers must hold a prompt that long.
        engine, tok = self.open_engine(4096, 0)
        self.assertGreater(engine.chunk, 256)
        text = Path(__file__).read_text()
        tokens = tok.encode("<s>" + text, add_special_tokens=False).ids[:1500]
        engine.prefill(tokens, 0)
        whole = engine.logits.copy()
        self.assertTrue(np.isfinite(whole).all())
        self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, engine.SNAP_ZERO)), 0)
        for at in range(0, len(tokens), 200):
            engine.prefill(tokens[at:at + 200], at)
        self.assertLess(self.divergence(whole, engine.logits), 0.1)

    def test_prefill_key_windows(self):
        # Past the workspace limit, attention gathers the selected keys and visits them in windows.
        text = Path(__file__).read_text()
        for kv8, limits in (("0", (3000, 700)), ("1", (700,))):  # one window for some tiles, then several for all
            whole = None
            for limit in (16384, *limits):
                with self.subTest(limit=limit, kv8=kv8), unittest.mock.patch.dict(
                        os.environ, ARCANGEL_MISTRAL5_GEMM_LIMIT=str(limit), ARCANGEL_MISTRAL5_KV8=kv8):
                    engine, tok = self.open_engine(8192, 0)
                    tokens = tok.encode("<s>" + text, add_special_tokens=False).ids[:5000]
                    engine.prefill(tokens, 0)
                    logits = engine.logits.copy()
                    self.doCleanups()  # one engine at a time fits
                    self.assertTrue(np.isfinite(logits).all())
                    if whole is None:
                        whole = logits
                        continue
                    self.assertLess(self.divergence(whole, logits), 0.01)
                    self.assertEqual(whole.argmax(), logits.argmax())

    @unittest.skipUnless(os.environ.get("ARCANGEL_TEST_NANO_LONG"), "requires a long Nano prefill run")
    def test_prefill_chunk_replay(self):
        # Compare consecutive streamed chunks with separately announced chunks.
        # The final short tail also exercises the handoff to ordinary expert visits.
        engine, tok = self.open_engine(512, 192)
        ids = tok.encode("def square(x): return x * x\n" * 64, add_special_tokens=False).ids[:401]
        self.assertEqual(len(ids), 401)
        engine.prefill(ids, 0)
        together = engine.logits.copy()
        self.assertTrue(np.isfinite(together).all())
        engine.check(engine.lib.ink_restore(engine.h, engine.SNAP_ZERO))
        for pos in range(0, len(ids), 192):
            engine.prefill(ids[pos:pos + 192], pos)
        np.testing.assert_allclose(engine.logits, together, atol=2e-4, rtol=2e-5)

    @unittest.skipUnless(os.environ.get("ARCANGEL_TEST_NANO_LONG"), "requires a long Nano prefill run")
    def test_prefill_chunk_parts(self):
        # A chunk above ARCANGEL_MISTRAL5_PART runs its mixers in parts, also in the layers without an FFN.
        logits = []
        for part in ("1536", "512"):
            with unittest.mock.patch.dict(os.environ, {"ARCANGEL_MISTRAL5_PART": part}):
                engine, tok = self.open_engine(2048, 1536)
            ids = tok.encode("def square(x): return x * x\n" * 256, add_special_tokens=False).ids[:1537]
            self.assertEqual(len(ids), 1537)
            engine.prefill(ids[:1536], 0)
            logits.append(engine.logits.copy())
            self.doCleanups()  # one engine at a time fits the card
        whole, parts = logits
        self.assertTrue(np.isfinite(parts).all())
        self.assertEqual(int(whole.argmax()), int(parts.argmax()))
        self.assertLess(self.divergence(whole, parts), 0.03)

    @unittest.skipUnless(os.environ.get("ARCANGEL_TEST_NANO_LONG"), "requires a long Nano prefill run")
    def test_prefill_sparse_boundary(self):
        engine, tok = self.open_engine(4096, 2048)
        # Keep this input fixed when adding tests, so its boundary token does not change.
        fixture = Path(os.environ.get("ARCANGEL_TEST_NANO_BOUNDARY", Path(__file__).parent / "fixtures/mistral5_prefill_input.txt"))
        source = fixture.read_text() * 4
        ids = tok.encode("<s>[INST]Review this code.\n" + source, add_special_tokens=False).ids
        # The first 2,048 keys use dense attention. Cross the boundary with a partial tile, then check the same final
        # token on the decode path. FP16 rounding alone can move one uncertain token a lot: compare the median position.
        engine.prefill(ids[:2048], 0)
        engine.check(engine.lib.ink_save(engine.h, 1, 2048))
        found = []
        for end in range(2068, 2133, 8):
            self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), 2048)
            engine.prefill(ids[2048:end + 1], 2048)
            batch = engine.logits.copy()
            self.assertEqual(engine.check(engine.lib.ink_restore(engine.h, 1)), 2048)
            engine.prefill(ids[2048:end], 2048)
            engine.step(ids[end], end)
            found.append(self.divergence(batch, engine.logits))
        self.assertLess(float(np.median(found)), 0.03, found)
