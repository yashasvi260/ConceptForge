import numpy as np

def to_bf16(x):
    """Round float32 values to bfloat16 (keep the top 16 bits, round to nearest, ties to even), returned as float32."""
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    bias = ((bits >> 16) & 1) + 0x7FFF          # round to nearest; ties go to the even neighbour
    out = ((bits + bias) & 0xFFFF0000).astype(np.uint32)
    return out.view(np.float32)

def to_fp16(x):
    """Round to IEEE half precision, returned as float32."""
    with np.errstate(over="ignore"):
        return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)

print(to_bf16([1.0 + 2 ** -8, 3.14159265, 70000.0]), to_fp16([1.0 + 2 ** -8, 3.14159265, 70000.0]))
