"""PIDSMaker: building and evaluating provenance-based and network intrusion detection systems."""

import os

# Since torch 2.13, some eager CUDA ops (e.g. `bmm` of outer products, `scatter_add`, `topk`)
# are routed to Triton kernels compiled at first use, which needs a C compiler and is not
# deterministic. Keep the ATen kernels, as in previous torch versions. Must be set before the
# first such op (the flag is read once).
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
