"""Extract a type-only compatibility declaration from a local vLLM v0.35.0 checkout."""
import ast
import hashlib
import sys
from pathlib import Path

src = Path(sys.argv[1]) / "vllm/v1/kv_cache_interface.py"
text = src.read_text()
node, = (c for c in ast.parse(text).body if isinstance(c, ast.ClassDef) and c.name == "KVCacheLayerConfig")
body = "\n".join(text.splitlines()[node.decorator_list[0].lineno - 1 : node.end_lineno])
preamble = """from __future__ import annotations
from dataclasses import dataclass,field
import vllm.v1.kv_cache_interface as kv
"""
suffix = 'if not hasattr(kv,"KVCacheLayerConfig"): kv.KVCacheLayerConfig=KVCacheLayerConfig\n'
recorded = "a615371125e5ecf88c9941274f9e5dfb7e9bc243ac67073b208e25d112a10384"
for space in ("\n", "\n\n", "\n\n\n"):
    payload = preamble + body + space + suffix
    if hashlib.sha256(payload.encode()).hexdigest() == recorded:
        with Path("compat.py").open("x") as out:
            out.write(payload)
        break
else:
    raise RuntimeError("The declaration differs from the recorded harness. Check the vLLM source tag.")
