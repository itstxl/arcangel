---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
language:
- en
pipeline_tag: text-generation
library_name: arcangel
tags:
- intel-arc
- intel-gpu
- intel-arc-b580
- battlemage
- arcangel
- gguf
- mixture-of-experts
- code
- quantized
base_model:
- unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
- AtomicChat/NemoChonk-Nano-95B-A7B-GGUF
---

# NemoChonk Nano 95B A7B Preview — ArcAngel Seraph for Intel Arc

**ArcAngel Seraph** is a single-file, mixed-precision coding model for **Intel Arc GPUs** and the **[ArcAngel inference engine](https://github.com/itstxl/arcangel)**. Its Hybrid 179 configuration combines frequently used Q4 experts with smaller IQ2_XXS experts to reduce the model file size while retaining more of Q4's behavior than IQ2_XXS alone in our small initial comparison.

**Engine:** [Download and install ArcAngel](https://github.com/itstxl/arcangel). This file uses an ArcAngel-specific GGUF layout and requires a build that supports the single-file hybrid. Standard GGUF support in other engines does not imply compatibility. See the Nano guide (`docs/mistral5.md`) in the ArcAngel checkout for current setup and the converter.

## Size and coding performance

| Model | Model file size | Share of Q4 size | HumanEval pass@1 | HumanEval+ pass@1 |
| --- | ---: | ---: | ---: | ---: |
| Unsloth UD-Q4_K_XL | 49.7 GiB | 100% | 95.1% | 90.9% |
| ArcAngel Seraph (Hybrid 179) | 34.9 GiB | **70.2%** | 95.7% | 90.9% |

Hybrid 179 saves approximately **14.8 GiB (29.8%)** of model-file storage compared with Q4. These figures describe weights on disk, not total VRAM or system RAM required at runtime.

On this benchmark, Seraph matched Q4 on HumanEval+ and passed one more HumanEval task. One task is about 0.61 percentage points; the difference on HumanEval is too small to establish a quality advantage, and neither result establishes general coding accuracy.

Both runs used EvalPlus HumanEval's 164 Python tasks, one greedy sample per task, low reasoning effort, a 6,144-token output limit, an 8,192-token context, 16-bit KV cache and copy drafting on an Intel Arc B580. Four Seraph responses and three Q4 responses reached the output limit. A truncated response is not necessarily a failed test. HumanEval+ adds tests to the base tasks; results vary with prompts, decoding, quantization, runtime settings and workload. See the benchmark guide (`docs/benchmarks.md`) in the ArcAngel checkout for methodology.

In a separate teacher-forced check on four coding prompts (512 token positions), hybrid agreed with an earlier Q4 reference on the most likely next token at 87.3% of positions. **That is token agreement, not 87.3% task accuracy or a percentage of Q4 accuracy.** The reference used a different engine configuration, so treat it as a limited diagnostic.

## Model and hardware

NemoChonk Nano is a 95B-parameter mixture-of-experts preview with approximately 7B active parameters per token. For each layer, this hybrid retains the 179 most frequently routed experts from Unsloth's Q4 file and takes the remaining 333 from AtomicChat's IQ2_XXS file. Other tensors come from Q4. The selected experts are fixed when the file is built, using an embedded routing profile; the source quantized weights are copied without re-quantization.

The single-file layout was tested with ArcAngel on an **Intel Arc B580 (12 GB)** and 31 GiB system RAM. ArcAngel uses GPU memory, system RAM and SSD storage for inference; requirements and speed depend on context length, cache settings and workload. Other Intel Arc cards have not been verified for this file. This is a text-only preview; see the engine guide for supported features and limitations.

## Getting started

1. Install [ArcAngel](https://github.com/itstxl/arcangel) and use a version that supports the single-file hybrid.
2. Download the hybrid GGUF from this repository. No additional Q4 or IQ2_XXS model file is needed for inference.
3. Follow the single-file hybrid instructions in the Nano guide (`docs/mistral5.md`) in the ArcAngel checkout. Run `./install.sh --model mistral5 --setup nano-hybrid` to download and install Seraph, or add `--model /path/to/Seraph.gguf` to use an existing copy.

## Sources and license

Derived from [Unsloth's NemoChonk Nano Q4 GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) and [AtomicChat's IQ2_XXS GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF). The source weights reference the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/LICENSE.md). The full license and attribution notice are included in [LICENSE.md](LICENSE.md). The license requires a separate commercial license for certain large organizations and Model-as-a-Service operators; see the license for details.
