"""tools/mistral5_hybrid_gguf.py on a tiny synthetic model: experts renumbered by the profile, router permuted."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:  # gguf-py is optional for the rest of the suite
    gguf = None

TOOL = Path(__file__).resolve().parent.parent / "tools" / "mistral5_hybrid_gguf.py"
EXPERTS, WIDTH = 4, 8


def write_model(path, offset, extra=True):
    w = gguf.GGUFWriter(str(path), "nemochonk")
    w.add_uint32("nemochonk.block_count", 2)
    w.add_uint32("nemochonk.expert_count", EXPERTS)
    w.add_string("general.name", "tiny")
    # Layer 0 is dense, layer 1 has experts; each expert's values identify (file, expert).
    w.add_tensor("blk.0.ffn_up.weight", np.full((WIDTH, WIDTH), offset, np.float32))
    experts = np.stack([np.full((WIDTH, WIDTH), offset + e, np.float32) for e in range(EXPERTS)])
    w.add_tensor("blk.1.ffn_up_exps.weight", experts)
    w.add_tensor("blk.1.ffn_down_exps.weight", experts + 0.5)
    if extra:
        w.add_tensor("blk.1.ffn_gate_inp.weight", np.stack([np.full(WIDTH, e, np.float32) for e in range(EXPERTS)]))
        w.add_tensor("blk.1.exp_probs_b.bias", np.arange(EXPERTS, dtype=np.float32) * 10)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@unittest.skipIf(gguf is None, "needs gguf-py")
class HybridGgufTest(unittest.TestCase):
    def test_renumbered_experts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_model(d / "q4.gguf", 100)
            write_model(d / "cold.gguf", 200, extra=False)
            # Layer 1 routes expert 2 most, then 0, then 1 and 3 (a tie, broken by id).
            (d / "p.routes").write_text("nemochonk-routing-v1 2 4\n7 1 9 1\n")
            subprocess.run([sys.executable, str(TOOL), str(d / "q4.gguf"), str(d / "cold.gguf"), str(d / "p.routes"),
                            str(d / "out.gguf"), "--hot", "2"], check=True, capture_output=True)
            r = gguf.GGUFReader(str(d / "out.gguf"))
            t = {x.name: np.asarray(x.data) for x in r.tensors}
            order = [2, 0, 1, 3]
            self.assertEqual([int(x) for x in r.fields["arcangel.hybrid.expert_ids.1"].contents()], order)
            self.assertEqual([int(x) for x in r.fields["arcangel.routes.1"].contents()], [9, 7, 1, 1])
            self.assertEqual(int(r.fields["arcangel.hybrid.hot_experts"].contents()), 2)
            self.assertEqual(t["blk.1.ffn_up_exps.weight"][:, 0, 0].tolist(), [102, 100])
            self.assertEqual(t["blk.1.ffn_down_exps.weight"][:, 0, 0].tolist(), [102.5, 100.5])
            self.assertEqual(t["blk.1.ffn_up_exps_cold.weight"][:, 0, 0].tolist(), [201, 203])
            self.assertEqual(t["blk.1.ffn_gate_inp.weight"][:, 0].tolist(), order)
            self.assertEqual(t["blk.1.exp_probs_b.bias"].reshape(-1).tolist(), [20, 0, 10, 30])
            self.assertEqual(t["blk.0.ffn_up.weight"][0, 0], 100)
            self.assertNotIn("blk.0.ffn_up_exps_cold.weight", t)


if __name__ == "__main__":
    unittest.main()
