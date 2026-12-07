---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE
base_model: Qwen/Qwen3.5-4B
base_model_relation: finetune
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - agent
  - tool-calling
  - function-calling
  - reinforcement-learning
  - grpo
---

# Qwen3.5-4B-agent-grpo

A reinforcement-learning fine-tune of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) that makes it a better
**local agent**: more reliable tool calls, better use of memory, fewer calls to tools that do not apply, and much shorter
reasoning. Full bf16 weights, same architecture, chat template and tool-call format as the base model.

It is **not** better at everything. **It reasons about 40% less than the base model**, which helps when the token budget is
limited and hurts on hard maths and hard coding problems when the budget is large. See the trade-off below before choosing it.

## At a glance

| | Qwen3.5-4B | This model | Change |
|---|---|---|---|
| BFCL-v4 overall | 56.87 | **62.28** | +5.4 |
| Using memory (BFCL-v4 agentic) | 50.32 | **59.35** | +9.0 |
| Multi-turn tool use (BFCL-v4) | 43.00 | **46.50** | +3.5 |
| Not calling tools that do not apply (BFCL-v4 hallucination) | 76.97 | **81.58** | +4.6 |
| Instruction following (IFEval) | 88.0 | 88.0 | none |
| Knowledge (MMLU-Pro) | 78.4 | 78.8 | within noise |
| Answers longer than 32,768 tokens on hard coding problems | 43% | **11%** | much shorter reasoning |

- Better with tools, and the largest gain is in remembering and reusing information across a session.
- No loss in instruction following or general knowledge.
- Faster answers: it reasons about 40% less, so it finishes where the base model runs out of tokens.
- The price: hard maths and hard coding are worse when the token budget is large (details below).

## Results

All numbers are ours, measured with the same protocol for both models: thinking on, official chat template, the sampling
settings of the base model card (temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5), bf16, vLLM. One training seed.

Bold marks the better model only where the difference is larger than run-to-run noise.

### Agent benchmarks

| Benchmark | Qwen3.5-4B | This model |
|---|---|---|
| BFCL-v4 overall | 56.87 | **62.28** |
| BFCL-v4 agentic (memory) | 50.32 | **59.35** |
| BFCL-v4 multi-turn | 43.00 | **46.50** |
| BFCL-v4 single-turn, non-live | 82.86 | **84.64** |
| BFCL-v4 single-turn, live | 78.61 | **79.72** |
| BFCL-v4 hallucination (irrelevance) | 76.97 | **81.58** |
| tau2-bench pass^1 (278 tasks) | 66.2 | 68.0 |

Paired on the 4,906 BFCL-v4 items, the gain is +3.2 points (95% interval +2.2 to +4.2). The tau2-bench difference is within
noise (+1.8, interval -3.6 to +7.2). The BFCL memory categories vary a lot from run to run.

### General benchmarks

| Benchmark | Max new tokens | Qwen3.5-4B | This model |
|---|---|---|---|
| IFEval, prompt-level strict (two runs) | 32,768 | 88.0 / 88.4 | 88.0 / 87.1 |
| MMLU-Pro | 32,768 | 78.4 | 78.8 |
| GPQA-Diamond (two runs) | 32,768 | 79.3 / 77.8 | 76.8 / 75.8 |
| AIME 2025, 4 samples per problem (two runs) | 32,768 | 51.7 / 51.7 | **69.2 / 61.7** |
| AIME 2025, 8 samples per problem | 61,440 | **75.8** | 60.8 |
| AIME 2026, 8 samples per problem | 61,440 | **78.8** | 68.3 |
| LiveCodeBench v6, 4 samples per problem | 61,440 | **56.4** | 51.3 |
| LiveCodeBench v6, counting only answers within 32,768 tokens | 61,440 | 49.0 | 51.1 |

### The trade-off: shorter reasoning

The base model often needs more than 32,768 tokens on hard problems: 43% of its LiveCodeBench answers and 48% of its AIME
answers go past that length. This model does so in about 11% of cases (median reasoning on LiveCodeBench: 15.5k tokens
against 26.7k).

- With a budget of about 32k tokens or less, which is the usual case for a local agent, this model is equal or better.
- With a budget of about 60k tokens, the base model is clearly better on competition maths and on hard coding problems.

The last LiveCodeBench row is recomputed from the 61,440-token run by counting longer answers as failures; it is not a
separate run.

## Training

- Method: GRPO with [verl](https://github.com/volcengine/verl) 0.9.1. LoRA (rank 32, alpha 64) on all linear layers of the
  language model; the vision tower is untouched. Rewards are binary and depend on the outcome only.
- Checkpoint: step 50 of the run. Later steps gained nothing more on agent benchmarks and lost instruction following
  (IFEval 83.7 at step 121).
- Base revision: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

### Training tasks

Seven environments. A wrong tool-call format or a call to a tool that is not offered ends the episode with reward 0.

| Environment | What the model does | How it is scored | Source |
|---|---|---|---|
| Calendar | Proposes a schedule after a multi-turn chat | Constraint checker | [nvidia/Nemotron-RL-agent-calendar_scheduling](https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-calendar_scheduling) (CC-BY-4.0) |
| Workplace assistant | Multi-step work with 27 tools | Final state against the reference | [nvidia/Nemotron-RL-agent-workplace_assistant](https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-workplace_assistant) (CC-BY-4.0) |
| Workplace assistant with a user | Same tasks with a detail withheld: it has to ask a simulated user | Final state; writing before asking scores 0 | Derived from the workplace tasks; the user is played by Qwen3.8-27B |
| Search | Multi-hop questions with `search` and `open_page` on a closed local index | Answer match | Questions and logged results from [nvidia/Nemotron-SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2) (CC-BY-4.0) |
| Maths | Single-turn problems | Verified final answer | [r0b0tlab/qwen3.8-max-distillation-50k](https://huggingface.co/datasets/r0b0tlab/qwen3.8-max-distillation-50k), [logic65/whittle-distill-qwen3.8-27b](https://huggingface.co/datasets/logic65/whittle-distill-qwen3.8-27b) (problems and reference answers only) |
| Multiple choice | Single-turn science and common-sense questions | Answer letter | SciQ, CommonsenseQA, QASC, ARC, OpenBookQA, as packaged in r0b0tlab/qwen3.8-max-distillation-50k |
| Open answers | Single-turn STEM, logic, factual, structured-output, code and maths prompts | Rubric judge (Qwen3.8-27B) against a reference answer | [faunix/Qwen3.8-27B-Distillation-40K](https://huggingface.co/datasets/faunix/Qwen3.8-27B-Distillation-40K), [MaxDevv/Qwen3.8-27B-Distill-1M-3.12B-Tokens](https://huggingface.co/datasets/MaxDevv/Qwen3.8-27B-Distill-1M-3.12B-Tokens) (prompts and references only) |

- The training mix started with about 1,000 tasks and was widened to 7,000 during the run. Tasks were chosen with rollouts
  of the base model, preferring those it solves only some of the time.
- Roughly two thirds of the mix are tool-use tasks (calendar, the two workplace environments, search); the rest are
  single-turn anchors meant to keep general ability.
- Decontamination: task texts were checked against BFCL-v4, tau-bench, GPQA, IFEval and MMLU-Pro with n-gram overlap, and
  matching rows were removed. AIME and LiveCodeBench were not part of this check.

## Usage

Use it exactly like Qwen3.5-4B: same chat template, same tool-call format, same recommended sampling settings.

```bash
vllm serve sirCamp/Qwen3.5-4B-agent-grpo --max-model-len 65536 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

Check the parser flags against the base model card for your vLLM version.

The LoRA adapter alone is in `lora_adapter/`, for use with PEFT on top of the base revision above:

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "sirCamp/Qwen3.5-4B-agent-grpo", subfolder="lora_adapter")
```

The numbers on this card were measured on the merged weights.

## Limitations

- Evaluated on text tasks only. The vision tower is unchanged, but image and video inputs were not re-evaluated.
- Hard maths and hard coding with a large token budget are worse than the base model (see above).
- In hands-on use as a terminal and web-search agent it sometimes answers from search snippets without opening the source,
  and can report a multi-step task as done without checking the result. Verify file changes it claims to have made.
- One training seed; small differences in the tables are within run-to-run noise.

## License

Apache-2.0, the same as the base model.
