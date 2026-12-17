# Ornith 1.5 35B-A3B's MTP head (bf16, Hugging Face layout, "mtp." keys) ->
# the standalone 4-bit layout of mlx-community/Qwen3.6-35B-A3B-MTP-4bit.
# Usage: python convert.py mtp-bf16.safetensors model.safetensors   (mlx 0.32.5, CPU)
import sys
import mlx.core as mx

src, out = sys.argv[1], sys.argv[2]
w = {k[len("mtp."):]: v for k, v in mx.load(src).items() if k.startswith("mtp.")}
pre, experts, o = "layers.0.mlp.", 256, {}
if pre + "experts.gate_up_proj" in w:  # fused layout (Qwen's own checkpoint)
    gu = w.pop(pre + "experts.gate_up_proj"); half = gu.shape[1] // 2
    o[pre + "switch_mlp.gate_proj.weight"] = gu[:, :half]
    o[pre + "switch_mlp.up_proj.weight"] = gu[:, half:]
    o[pre + "switch_mlp.down_proj.weight"] = w.pop(pre + "experts.down_proj")
else:  # one tensor per expert (Ornith's checkpoint)
    for p in ["gate_proj", "up_proj", "down_proj"]:
        o[pre + f"switch_mlp.{p}.weight"] = mx.stack([w.pop(pre + f"experts.{e}.{p}.weight") for e in range(experts)])
o.update(w)
# Qwen3.5's RMSNorm scales by (1 + weight); MLX's stores 1 + weight.
for k in list(o):
    if "norm" in k and o[k].ndim == 1:
        o[k] = (o[k].astype(mx.float32) + 1).astype(o[k].dtype)
final = {}
for k, v in o.items():
    if k.endswith(".weight") and v.ndim >= 2:
        q, s, b = mx.quantize(v, group_size=64, bits=4)
        base = k[: -len(".weight")]
        final[k], final[base + ".scales"], final[base + ".biases"] = q, s, b
    else:
        final[k] = v
mx.save_safetensors(out, final, metadata={"format": "mlx"})
print("wrote", out, len(final), "tensors")
