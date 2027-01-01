"""本地 QTIP 移植。基于 Hearmeman24/HmAI 75fc074、mesmerlord/ComfyUI-MAGI2Wrapper
（MAGI Model Community License v1.0，非商用）及 FlashInfer 的 sm120_d512 布局（Apache-2.0）。
保留本地 QTIP 码本、尺度和原始路由，按批展开后交给 HmAI 两趟计算。
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from . import hm_dense as dense, hm_kernels as kn, hm_attention as attention
from .lowbit4090 import Q
from .mixed_layout import FMT
from .unpack import _e4m3
from .weights import rotate

@triton.jit
def _row_decode(Q,R,C,L,Y,S,K:tl.constexpr,Quant:tl.constexpr):
    # 一次读一个打包字节，生成四个 BF16 权重。每个程序负责一行。
    row=tl.program_id(0)
    j=tl.arange(0,K//4)
    p=Q+row*(K//4)+j
    b=tl.load(p).to(tl.int32)
    a=tl.load(p-1,mask=j>0,other=0).to(tl.int32)
    e=((a&3)<<8)|(a&240)|(b&15)
    o=((a&48)<<4)|((b&15)<<4)|(b>>4)
    idx=tl.interleave(e,o)
    gain=_e4m3(tl.load(R+row*(K//64)+tl.arange(0,K//2)//32))*tl.load(C+row).to(tl.float32)
    left=(tl.load(L+idx*2)*gain).to(tl.bfloat16)
    right=(tl.load(L+idx*2+1)*gain).to(tl.bfloat16)
    v=tl.interleave(left,right)
    col=row*K+tl.arange(0,K)
    if Quant:
        x=v.to(tl.float32)
        scale=tl.maximum(tl.max(tl.abs(x),0),1.e-20)/127.
        tl.store(Y+col,libdevice.rint(x/scale).to(tl.int8))
        tl.store(S+row,scale)
    else:
        tl.store(Y+col,v)

def decode_rows(parts,quant=False):
    q,r,c,l=parts
    k=q.shape[-1]*4
    assert k in (512,2048) and l.shape==(1024,2) and c.shape==q.shape[:2]
    assert r.shape==(*c.shape,k//64) and all(t.is_contiguous() and t.device==q.device for t in parts)
    assert q.numel()*4<2**31
    out=q.new_empty((*c.shape,k),dtype=torch.int8 if quant else torch.bfloat16)
    scale=c.new_empty(c.shape,dtype=torch.float32) if quant else None
    _row_decode[(c.numel(),)](q,r.view(torch.uint8),c,l,out,scale,k,quant,num_warps=4)
    return (out,scale) if quant else out

class TwoPass(kn.Fused):
    def __init__(self,mode):
        super().__init__(mode=mode,predecode=True,rows=16384,bm=64,bh=64,bn=128,
                         stages=(2,2),split=mode=='int8',lanes=1,fused_route=False)
    def prepare(self,x):
        if self.mode=='bf16':
            self.h=kn.h16(x.device)
            return rotate(x),None
        return super().prepare(x)
    def weights(self,gs,ds):
        def expand(parts):
            if self.mode == "int8":
                return decode_rows(parts, True)
            w = decode_rows(parts)
            return w, w.new_ones(w.shape[:2], dtype=torch.float32)
        g,sg=expand(gs)
        d,sd=expand(ds)
        return g,sg,d,sd

def experts(mode, moe, options, interrupt, reader, src, out, routing, bias):
    if reader.gate.fmt == reader.down.fmt == FMT:
        if (mode != "int8" or src.shape[1:] != (16, 512) or not reader.down.output_gain
                or (moe.num_heads, moe.num_experts, moe.top_k, moe.d_head) != (16, 256, 8, 512)):
            raise ValueError("Mixed experts require MAGI fast INT8 and validated down gains")
        from .mixed_kernels import Fast
        eng = Fast(reader.down.output_gain, fast=getattr(reader.pipe, "fast77", False),
                   fused_gate=getattr(reader.pipe, "fused_gate77", False))
        return kn.finish(eng,moe,options,interrupt,reader,kn.begin(eng,moe,src,routing,bias),out)
    if reader.gate.fmt != Q or reader.down.fmt != Q or src.shape[1:] != (16, 512):
        raise ValueError("The accelerated engine requires MAGI-2 QTIP 2-bit experts")
    eng=TwoPass(mode)
    return kn.finish(eng,moe,options,interrupt,reader,kn.begin(eng,moe,src,routing,bias),out)

def glue():
    return dense.Glue(keep16=('split',),exact=False,stages=2,ffn_rows=8192)

def mlp(gl,module,x,ctx,options,interrupt,staging):
    if not hasattr(module,'moe_mlp'):
        return gl.mlp(None,None,module,x,ctx)
    from .stream import _experts
    sizes=ctx.sizes
    a=gl.norm_rotate(x,module.pre_norm,sizes,both=True,keep=x if gl.adapter is not None else None)
    src=gl.project(module.split_linear,a,sizes,x.new_empty(len(x),8192),exact=True)
    if gl.adapter is None:
        gl.ffn(module.shared_gate_up_proj,module.shared_down_proj,a,sizes,x)
    else:
        gl.shared_dmd2(module, a, sizes, x)
    gl.ffn(module.modality_gate_up_proj,module.modality_down_proj,a,sizes,x,add=True)
    del a
    y=_experts(module.moe_mlp,src,options,interrupt,staging)
    return gl.project(module.merge_linear,gl.rotate(y,sizes),sizes,x,add=True)
