"""PIDSMaker: building and evaluating provenance-based and network intrusion detection systems."""

import os
import sys

# Since torch 2.13, some eager CUDA ops (e.g. `bmm` of outer products) are routed to kernels
# compiled at first use by Triton, which needs a C compiler and the Python headers and is not
# deterministic. Keep the ATen kernels, as in previous torch versions. torch reads this variable
# once, when it is imported.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")


def _disable_native_jit_kernels():
    """When torch was imported before PIDSMaker (e.g. `import torch` first in a script or a
    test), its JIT kernels are already registered: deregister them, as the variable would have
    (the kernels of the `native` DSL are registered either way)."""
    if os.environ.get("TORCH_DISABLE_NATIVE_JIT") != "1" or "torch" not in sys.modules:
        return
    try:
        from torch._native import registry
    except ImportError:  # torch < 2.13
        return
    try:
        dsls = {node.dsl_name for nodes in registry._graphs.values() for node in nodes} - {"native"}
        if dsls:
            registry.deregister_op_overrides(disable_dsl_names=sorted(dsls))
    except Exception:  # noqa: BLE001  private API of torch: keep its kernels if it changed
        pass


_disable_native_jit_kernels()
