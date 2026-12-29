"""Fused four-stream residual update. Inputs are BF16, arithmetic is FP32."""
import triton
import triton.language as tl

@triton.jit
def _post(S, Out, Post, Res, D: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * N + tl.arange(0,N)
    base = S + r*4*D + c
    x0 = tl.load(base).to(tl.float32)
    x1 = tl.load(base+D).to(tl.float32)
    x2 = tl.load(base+2*D).to(tl.float32)
    x3 = tl.load(base+3*D).to(tl.float32)
    out = tl.load(Out+r*D+c).to(tl.float32)
    for i in tl.static_range(4):
        w = Res+r*16+i*4
        value = tl.load(w).to(tl.float32)*x0
        value += tl.load(w+1).to(tl.float32)*x1
        second = tl.load(w+2).to(tl.float32)*x2
        second += tl.load(w+3).to(tl.float32)*x3
        value += second
        value += tl.load(Post+r*4+i).to(tl.float32)*out
        tl.store(base+i*D,value)


def update(s,out,post,res):
    import torch
    if (s.shape[1:]!=(4,6144) or out.shape!=(len(s),6144) or post.shape!=(len(s),4)
            or res.shape!=(len(s),4,4) or any(x.dtype!=torch.bfloat16 or not x.is_contiguous()
                                               for x in (s,out,post,res))):
        raise ValueError('Unexpected residual layout')
    _post[(len(s),6)](s,out,post,res,6144,1024,num_warps=4)
