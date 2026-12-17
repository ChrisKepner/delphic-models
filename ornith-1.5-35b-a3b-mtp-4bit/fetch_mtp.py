# Ornith's MTP tensors (785, all in the last shard) from its official checkpoint, pinned to a commit,
# fetched with HTTP ranges into one safetensors file. Usage: python fetch_mtp.py mtp-bf16.safetensors
import json, struct, subprocess, sys, os
url = "https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/resolve/10fbf86fed7ecee4a061f8b499a618f46001cac1/model-00016-of-00016.safetensors"
out = sys.argv[1]; tmp = out + ".parts"; os.makedirs(tmp, exist_ok=True)
def get(a, b, path):
    for _ in range(6):
        r = subprocess.run(["curl", "-s", "-L", "--fail", "-m", "3600", "-r", f"{a}-{b}", url, "-o", path])
        if r.returncode == 0 and os.path.getsize(path) == b - a + 1: return
    raise SystemExit(f"failed {a}-{b}")
get(0, 7, tmp + "/h8"); n = struct.unpack("<Q", open(tmp + "/h8", "rb").read())[0]
get(8, 8 + n - 1, tmp + "/hdr"); h = json.loads(open(tmp + "/hdr", "rb").read()); h.pop("__metadata__", None)
ts = sorted(((k, v) for k, v in h.items() if k.startswith("mtp.")), key=lambda kv: kv[1]["data_offsets"][0])
print(len(ts), "tensors")
# merge contiguous runs (≤ 256 MB each)
runs = []
for k, v in ts:
    a, b = v["data_offsets"]
    if runs and runs[-1][1] == a and b - runs[-1][0] <= 256 << 20: runs[-1][1] = b; runs[-1][2].append((k, v))
    else: runs.append([a, b, [(k, v)]])
print(len(runs), "ranges")
data = {}
for i, (a, b, items) in enumerate(runs):
    p = f"{tmp}/r{i}"
    if not (os.path.exists(p) and os.path.getsize(p) == b - a): get(8 + n + a, 8 + n + b - 1, p)
    buf = open(p, "rb").read()
    for k, v in items:
        x, y = v["data_offsets"]; data[k] = buf[x - a:y - a]
    print("range", i, (b - a) >> 20, "MB", flush=True)
header, off = {}, 0
for k in sorted(data):
    v = h[k]; header[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + len(data[k])]}; off += len(data[k])
hb = json.dumps(header).encode(); hb += b" " * ((8 - len(hb) % 8) % 8)
with open(out, "wb") as o:
    o.write(struct.pack("<Q", len(hb))); o.write(hb)
    for k in sorted(data): o.write(data[k])
print("wrote", out, os.path.getsize(out) >> 20, "MB")
