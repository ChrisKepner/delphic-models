Qwen3.5 4B agent model for Delphic, 4-bit MLX.

- Source: [sirCamp/Qwen3.5-4B-agent-grpo](https://huggingface.co/sirCamp/Qwen3.5-4B-agent-grpo), a GRPO fine-tune of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) for tool-calling agents. Licensed Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0); its model card is attached as MODEL_CARD.md.
- Converted with mlx-vlm 0.8.3: 4-bit affine quantization, group size 64 (the same settings and weight layout as mlx-community/Qwen3.5-4B-4bit; the vision tower is kept unquantized). Weights split into two files, then into pieces.
- Changes from the source: quantization and file splitting only.

The Delphic iOS app downloads these assets directly from this folder (`gitraw:ChrisKepner/delphic-models@main/qwen3.5-4b-agent-4bit`): `manifest.json` lists each file, its pieces (big files are split under 50 MB, GitHub's file limit being 100 MB) and its SHA-256. To rebuild a file by hand: `cat model-00001-of-00002.safetensors.part* > model-00001-of-00002.safetensors`..
