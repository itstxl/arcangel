"""Dory 2.0 in the server: prompts, tool calls, tokenizer. With DORY2_GGUF (and DORY2_HF, the folder of NVIDIA's
checkpoint) also the tokenizer built from the GGUF against NVIDIA's tokenizer.json."""
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from server.inkling_server import Qwen4Parser, Server, Tokenizer, build_gguf_assets, load_gguf_template

GGUF, HF = os.environ.get("DORY2_GGUF"), os.environ.get("DORY2_HF")
TOOL = {"type": "function", "function": {"name": "weather", "description": "Look it up", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "Where <x> & y"}}, "required": ["city"]}}}


@unittest.skipUnless(GGUF, "DORY2_GGUF is not set")
class Dory2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.dir = tempfile.TemporaryDirectory()
        out = Path(cls.dir.name)
        build_gguf_assets(GGUF, out, "dory2")
        cls.tok = Tokenizer.from_file(str(out / "tokenizer.json"))
        cls.server = SimpleNamespace(mistral5=False, dory2=True, qwen4=False, _tl=SimpleNamespace(),
                                     args=SimpleNamespace(reasoning_effort="low"),
                                     tmpl=load_gguf_template(out / "chat_template.jinja", dory2=True))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def render(self, messages, **body):
        return Server.render(self.server, {"messages": messages, **body})

    def test_thinking(self):
        hi = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
        p = self.render(hi, reasoning_effort="high")
        self.assertTrue(p.endswith("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"), p)
        self.assertTrue(self.server._tl.thinking)
        self.assertIn("Hi\n\n{reasoning effort: efficient}<|im_end|>", self.render(hi))
        for off in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}):
            p = self.render(hi, **off)
            self.assertTrue(p.endswith("Hi<|im_end|>\n<|im_start|>assistant\n<think></think>"), p)
            self.assertFalse(self.server._tl.thinking)
        with self.assertRaises(ValueError):
            self.render([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])

    def test_tools(self):
        call = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Köln", "days": [1, 2]}'}}
        p = self.render([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"},
                         {"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], tools=[TOOL])
        self.assertIn("<description>Where <x> & y</description>", p)
        self.assertIn('<required>["city"]</required>', p)
        self.assertIn("<tool_call>\n<function=weather>\n<parameter=city>\nKöln\n</parameter>\n<parameter=days>\n[1, 2]\n"
                      "</parameter>\n</function>\n</tool_call>\n<|im_end|>", p)
        self.assertIn("<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<|im_end|>", p)
        parser = Qwen4Parser(self.tok, True)
        for t in self.tok.encode("Sure, 東京 it is</think>\n\nOne moment.<tool_call>\n<function=weather>\n<parameter=city>\n"
                                 "Köln\n</parameter>\n</function>\n</tool_call>", add_special_tokens=False).ids:
            parser.feed(t)
        ev = parser.take()
        self.assertEqual("".join(v for k, v in ev if k == "reasoning"), "Sure, 東京 it is")
        self.assertEqual("".join(v for k, v in ev if k == "content"), "One moment.")
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in parser.tool_calls], [{"city": "Köln"}])

    @unittest.skipUnless(HF, "DORY2_HF is not set")
    def test_tokenizer_matches_nvidia(self):
        ref = Tokenizer.from_file(HF + "/tokenizer.json")
        root = Path(__file__).resolve().parent.parent
        texts = [p.read_text(encoding="utf-8") for p in (root / "README.md", root / "src/capi.cpp", root / "server/inkling_server.py")]
        texts += ["Ünïcödé e\u0301 ＡＢＣ 東京タワー привет мир สวัสดี 🎉👩‍👩‍👧 \u200b x", "a\r\n\r\n  b\t\tc   \n\n\n", "HTTPServer camelCase XMLHttp 1234567 3.14",
                  "<|im_start|>user\nhi<|im_end|>\n<think></think><tool_call>", "don't WE'LL it's", "https://a.b/c//d\n/x"]
        for t in texts:
            self.assertEqual(self.tok.encode(t, add_special_tokens=False).ids, ref.encode(t, add_special_tokens=False).ids, t[:60])
            self.assertEqual(self.tok.decode(self.tok.encode(t, add_special_tokens=False).ids, skip_special_tokens=False), t)


if __name__ == "__main__":
    unittest.main()
