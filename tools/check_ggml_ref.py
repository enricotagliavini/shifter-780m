# Cross-check of src/ggml_ref.hpp against gguf-py's reference dequantizers.
#   build/test_ggml_kernels --dump DIR && python3 tools/check_ggml_ref.py DIR
import sys, glob, os
import numpy as np
from gguf import quants, GGMLQuantizationType
bad = 0
for blk in sorted(glob.glob(os.path.join(sys.argv[1], '*.blocks'))):
    name = os.path.basename(blk)[:-7]
    qt = GGMLQuantizationType[name]
    raw = np.fromfile(blk, dtype=np.uint8)
    ref = np.fromfile(blk[:-7] + '.f32', dtype=np.float32)
    try:
        got = quants.dequantize(raw, qt).astype(np.float32).ravel()
    except NotImplementedError:
        print(f'{name:8s} gguf-py has no dequantizer'); continue
    err = float(np.max(np.abs(got - ref))) / (float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))) + 1e-30)
    ok = got.shape == ref.shape and err < 1e-5
    bad += not ok
    print(f'{name:8s} max rel diff {err:.2e} {"OK" if ok else "FAIL"}')
print('all OK' if not bad else f'{bad} FAILED')
sys.exit(1 if bad else 0)
