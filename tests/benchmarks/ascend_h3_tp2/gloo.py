"""Run selected production methods and tests without the vLLM runtime."""
from __future__ import annotations
import sys
import ast
import tempfile
from pathlib import Path
from types import ModuleType
import torch
from torch import nn
from torch import distributed as dist
import torch.multiprocessing as mp

root = Path(sys.argv[1]).resolve()
d = root / "vllm_omni/diffusion"
h = d / "models/minimax_h3"


def load():
    m = ModuleType("standalone_h3")
    sys.modules[m.__name__] = m
    scope = vars(m)
    exec("from dataclasses import dataclass\nfrom torch import nn\nimport torch", scope)
    exec((d / "cache/exact_projection_cache.py").read_text(), scope)
    scope.update(ColumnParallelLinear=nn.Linear, get_tp_group=lambda: None,
                 BaseLayerWithLoRA=type("LoRA", (), {}), _BF16_DTYPE=torch.bfloat16,
                 check_request_cancellation=lambda: None, h3=m)
    for name, classes in [
        ("adaln_cache.py", {"MiniMaxH3RuntimeAdalnCache": {"__init__"}}),
        ("minimax_h3_blocks.py", {"MiniMaxH3DiTArchConfig": None, "MiniMaxH3DiTBlock": {"forward"},
          "MiniMaxH3AdalnProj": {"_project_many", "_prepare_weight_stager", "_project", "forward"}}),
        ("minimax_h3_transformer.py", {"MiniMaxH3AdalnStep": None,
                                       "MiniMaxH3DiTModel": {"batch_image_adaln"}}),
    ]:
        tree = ast.parse((h / name).read_text())
        tree.body = [c for c in tree.body if isinstance(c, ast.ClassDef) and c.name in classes]
        for cls in tree.body:
            if classes[cls.name] is not None:
                cls.body = [fn for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name in classes[cls.name]]
        exec(compile(tree, name, "exec"), scope)
    test = ast.parse((root / "tests/diffusion/models/minimax_h3/test_image_batch_adaln.py").read_text())
    test.body = [s for s in test.body if isinstance(s, (ast.ClassDef, ast.FunctionDef)) or
                 (isinstance(s, ast.ImportFrom) and s.module in ("types", "unittest.mock"))]
    exec(compile(test, "test_image_batch_adaln.py", "exec"), scope)
    return m


def worker(rank, url):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        torch.manual_seed(157)
        m = load()
        class TP:
            calls = 0
            @staticmethod
            def all_reduce(x):
                TP.calls += 1
                dist.all_reduce(x)
                return x
        class Column(nn.Linear):
            calls = 0
            def forward(self, x):
                Column.calls += 1
                part = super().forward(x)
                outputs = [torch.empty_like(part) for _ in range(2)]
                dist.all_gather(outputs, part.contiguous())
                return torch.cat(outputs, -1), None
        m.get_tp_group = lambda: TP
        m.ColumnParallelLinear = Column
        model = m._model()
        ref = []
        with torch.no_grad():
            for block in model.blocks:
                dense = block.adaln_proj.linear
                ref.append(dense)
                proj = Column(4, 72, dtype=torch.bfloat16)
                proj.weight.copy_(dense.weight.chunk(2)[rank])
                proj.bias.copy_(dense.bias.chunk(2)[rank])
                block.adaln_proj.linear = proj
            ts = m._timesteps()
            if rank == 1:
                hook = model.blocks[1].register_forward_hook(lambda *_: None)
            assert model.batch_image_adaln(ts) == ()
            assert not Column.calls
            if rank == 1:
                hook.remove()
            plans = model.batch_image_adaln(ts)
            assert len(plans) == 6 and Column.calls == 3 and TP.calls == 2
            for i, plan in enumerate(plans):
                for j, layer in enumerate(ref):
                    dense = layer(nn.functional.silu(model.time_embedder(ts[i])).bfloat16())[0]
                    got = torch.cat(plan.block_modulations[j], -1).view(1, -1)
                    torch.testing.assert_close(got, dense, rtol=0.02, atol=0.005)
            for t in ts:
                for block in model.blocks:
                    block.adaln_proj(model.time_embedder(t))
            assert Column.calls == 3 + 18
            print(f"Rank {rank}: asymmetric hook veto OK, 18 vs 3 projection gathers + 1 vote, 18 dense references OK")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.manual_seed(157)
    m = load()
    m.test_image_adaln_batched_rows()
    m.test_image_adaln_falls_back_before_projection()
    print("Two extracted tests passed. PyTorch", torch.__version__)
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(Path(tmp, "rendezvous").as_uri(),), nprocs=2, join=True)
    print("CPU/Gloo with stand-in TP linear only. This small check does not load HCCL or a model.")
