"""fp8_block_linear vs a bf16 matmul at the CP layer's gate / o_proj shapes (1024 rows), one core."""
import time
import torch
import torch_neuronx  # noqa: F401
from hy4pf.glm_kernels.fp8_block_linear import run_fp8_block_linear

dev = torch.device("neuron", 0)
for (k, n) in ((6144, 4096), (4096, 6144)):
    x = (torch.randn(1024, k) * 0.1).to(torch.bfloat16).to(dev)
    w = (torch.randn(k, n) * 20).clamp(-200, 200).to(torch.float8_e4m3fn).to(dev)
    s = (torch.rand(k // 128, n // 128) * 1e-3).to(dev)
    wb = (torch.randn(k, n) * 0.02).to(torch.bfloat16).to(dev)
    for name, fn, args in (("fp8_block_linear", lambda x, w, s: run_fp8_block_linear(x, w, s), (x, w, s)),
                           ("bf16 matmul", lambda x, wb: x @ wb, (x, wb)),
                           ("fp8_block_linear x4 calls", lambda x, w, s: torch.cat([run_fp8_block_linear(x[i * 256:(i + 1) * 256], w, s) for i in range(4)]), (x, w, s))):
        f = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        f(*args).cpu()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            f(*args)[:1, :8].cpu()
            ts.append((time.perf_counter() - t0) * 1e3)
        print(f"{k}->{n} {name}: min {min(ts):.2f} ms (wall incl ~1 ms launch)", flush=True)
