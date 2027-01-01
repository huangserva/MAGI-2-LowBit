# 77+ / Q1.5 mixed reader. Reuses HmAI (Hearmeman24, 75fc074) and mesmerlord
# routing via hm_kernels, including the FlashInfer sm120_d512 layout (Apache-2.0).
# MAGI Model Community License v1.0, non-commercial. See NOTICE and THIRD_PARTY_LICENSES.md.
"""Mixed MAGI experts. Independent row decoder and two-pass INT8 path.
Gate output RHT is undone before SwiGLU. Gains apply in _second before routing.
"""
from functools import lru_cache
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import hm_kernels as kn
from .unpack import _e4m3

@lru_cache(None)
def sign(dev,seed):
    g=torch.Generator(device='cpu').manual_seed(seed)
    return (torch.randint(0,2,(4096,),generator=g,dtype=torch.int8)*2-1).to(dev,dtype=torch.float32)

@triton.jit
def _values(Q1,Q15,Q2,R,B1,B15,B2,t,u,K:tl.constexpr):
    if t==1:
        p=Q15+u//16*3
        v=(tl.load(p-1,mask=u%K>=16,other=0).to(tl.uint32)<<24)|(tl.load(p).to(tl.uint32)<<16)|(tl.load(p+1).to(tl.uint32)<<8)|tl.load(p+2).to(tl.uint32)
        edge=((v>>(21-3*((u%16)//2)))&2047).to(tl.int32)
        val=tl.load(B15+2*edge+u%2)
    elif t==2:
        p=Q2+u//4
        cur=tl.load(p).to(tl.int32)
        prev=tl.load(p-1,mask=u%K>=4,other=0).to(tl.int32)
        lo=((prev&3)<<8)|(prev&240)|(cur&15)
        hi=((prev&48)<<4)|((cur&15)<<4)|(cur>>4)
        val=tl.load(B2+2*tl.where(u%4<2,lo,hi)+u%2)
    else:
        p=Q1+u//8
        v=tl.load(p).to(tl.int32)|(tl.load(p-1,mask=u%K>=8,other=0).to(tl.int32)<<8)
        v|=(tl.load(p-2,mask=u%K>=16,other=0).to(tl.int32)&3)<<16
        edge=(v>>(6-2*((u%8)//2)))&4095
        val=tl.load(B1+2*edge+u%2)
    return val


@triton.jit(do_not_specialize=['L1','L15','L2'])
def _row(Q1,Q15,Q2,R1,R15,R,Id,Slot,C,B1,B15,B2,Y,S,L1,L15,L2,N:tl.constexpr,K:tl.constexpr,G1:tl.constexpr,G15:tl.constexpr,G2:tl.constexpr,Quant:tl.constexpr):
    row=tl.program_id(0)
    e=row//N
    t=tl.load(Id+e).to(tl.int32)
    slot=tl.load(Slot+e).to(tl.int32)-tl.where(t==0,L1,tl.where(t==1,L15,L2))
    i=row*K+tl.arange(0,K)
    u=(i+(slot-e)*N*K).to(tl.uint32)
    val=_values(Q1,Q15,Q2,R,B1,B15,B2,t,u,K)
    gain=tl.load(C+row).to(tl.float32)+tl.zeros((K,),tl.float32)
    if G1!=K:
        if t==0:gain*=_e4m3(tl.load(R1+u//G1))
    if G15!=K:
        if t==1:gain*=_e4m3(tl.load(R15+u//G15))
    if G2!=K:
        if t==2:gain*=_e4m3(tl.load(R+u//G2))
    val=val*gain
    v=val.to(tl.bfloat16)
    if Quant:
        w=v.to(tl.float32)
        scale=tl.maximum(tl.max(tl.abs(w),0),1.e-20)/127.
        tl.store(Y+i,libdevice.rint(w/scale).to(tl.int8))
        tl.store(S+row,scale)
    else:tl.store(Y+i,v)

def rowdecode(data,quant=False):
    c=data[8];n=c.shape[1];lo,meta=data[-1];k=meta[0]
    if c.numel()*k>=2**31:raise ValueError('split expert batch')
    y=c.new_empty((*c.shape,k),dtype=torch.int8 if quant else torch.bfloat16)
    s=c.new_empty(c.shape,dtype=torch.float32) if quant else None
    _row[(c.numel(),)](*data[:-1],y,s,*lo,n,*meta,quant,num_warps=2 if k==512 else 4)
    return (y,s) if quant else y

@triton.jit
def _restore(P,S,H,A,Sc,N,R:tl.constexpr,I8:tl.constexpr):
    pid=tl.program_id(0)
    row=pid//8*R+tl.arange(0,R)
    col=pid%8*256+tl.arange(0,256)
    p=row[:,None]*4096+col[None,:]
    g=kn._rot256(tl.load(P+p,mask=row[:,None]<N,other=0.).to(tl.float16),H,R)
    u=kn._rot256(tl.load(P+p+2048,mask=row[:,None]<N,other=0.).to(tl.float16),H,R)
    z=g.to(tl.float32)*tl.load(S+col)[None,:]
    up=u.to(tl.float32)*tl.load(S+col+2048)[None,:]
    z=tl.minimum(z,7.)
    up=tl.clamp(up,-7.,7.)
    hid=(z*tl.sigmoid(1.702*z)*(up+1.)).to(tl.float16)
    v=kn._rot256(hid,H,R).to(tl.float32)
    if I8:
        scale=tl.maximum(tl.max(tl.abs(v),1),1.e-20)*(1./127.)
        tl.store(Sc+row*8+pid%8,scale,mask=row<N)
        v=libdevice.rint(v/scale[:,None]).to(tl.int8)
    tl.store(A+row[:,None]*2048+col[None,:],v,mask=row[:,None]<N)

@triton.jit
def _gate_block(pid, total, C:tl.constexpr, GROUP:tl.constexpr):
    # Transpose complete GROUP x C rectangles of independent output blocks.
    # The short final rectangle keeps the original linear mapping.
    linear=pid
    if GROUP>1:
        width:tl.constexpr=GROUP*C
        offset=pid%width
        base=pid-offset
        reordered=base+(offset%GROUP)*C+offset//GROUP
        linear=tl.where(base+width<=total,reordered,pid)
    return linear//C,linear%C

@triton.jit
def _gate8(X,SX,Order,W,Sc,T,a,Pair,Stride:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GROUP:tl.constexpr=1):
    tile,col=_gate_block(tl.program_id(0),tl.num_programs(0),4096//BN,GROUP)
    cols=col*BN+tl.arange(0,BN)
    tab=T+(a+tile)*3
    rows=tl.load(tab)+tl.arange(0,BM)
    valid=rows<tl.load(tab+1)
    tok=(tl.load(Order+rows,mask=valid,other=0)>>3).to(tl.int64)
    i=tl.load(tab+2)*4096+cols
    k=tl.arange(0,BK)
    A=X+tok[:,None]*Stride+k[None,:]
    B=W+i[:,None]*512+k[None,:]
    g=kn._gemm(A,valid,SX+tok*(Stride//512),B,BM,BN,512,BK,512,"int8",False,True)*tl.load(Sc+i)[None,:]
    r=tile*BM+tl.arange(0,BM)
    tl.store(Pair+r[:,None]*4096+cols[None,:],g.to(tl.float16))

@triton.jit
def _gate_restore8(X,SX,Order,W,Sc,T,a,S,H,A,Scale,Stride:tl.constexpr,R:tl.constexpr,BK:tl.constexpr,I8:tl.constexpr,GROUP:tl.constexpr):
    # Tile rows still padded to 64 as in the public plan. Each program
    # produces a complete set of 256 gate and 256 matching up values.
    pid=tl.program_id(0)
    t,c=_gate_block(pid,tl.num_programs(0),8,GROUP)
    start=t*R
    tab=T+(a+start//64)*3
    ri=tl.arange(0,R)
    rows=tl.load(tab)+start%64+ri
    live=rows<tl.load(tab+1)
    tok=(tl.load(Order+rows,mask=live,other=0)>>3).to(tl.int64)
    k=tl.arange(0,BK)
    x=X+tok[:,None]*Stride+k[None,:]
    scale=SX+tok*(Stride//512)
    cols=c*256+tl.arange(0,256)
    off=tl.load(tab+2)*4096+cols
    wi=W+off[:,None]*512+k[None,:]
    gate=kn._gemm(x,live,scale,wi,R,256,512,BK,512,"int8",False,True)*tl.load(Sc+off)[None,:]
    g=kn._rot256(gate.to(tl.float16),H,R)
    up=kn._gemm(x,live,scale,wi+2048*512,R,256,512,BK,512,"int8",False,True)*tl.load(Sc+off+2048)[None,:]
    u=kn._rot256(up.to(tl.float16),H,R)
    z=g.to(tl.float32)*tl.load(S+cols)[None,:]
    y=u.to(tl.float32)*tl.load(S+cols+2048)[None,:]
    z=tl.minimum(z,7.)
    y=tl.clamp(y,-7.,7.)
    hidden=(z*tl.sigmoid(1.702*z)*(y+1.)).to(tl.float16)
    v=kn._rot256(hidden,H,R).to(tl.float32)
    row=start+ri
    if I8:
        q=tl.maximum(tl.max(tl.abs(v),1),1.e-20)*(1./127.)
        tl.store(Scale+row*8+c,q)
        v=libdevice.rint(v/q[:,None]).to(tl.int8)
    tl.store(A+row[:,None]*2048+cols[None,:],v)

def schedule(fast=True):
    # Only the order and number of independent output blocks change.
    return (4096,8) if fast else (16384,1)


class Fast(kn.Fused):
    def __init__(self,alpha,fast=True):
        rows,self.gate_group=schedule(fast)
        super().__init__(mode="int8",predecode=True,rows=rows,bm=64,bh=64,bn=128,
                         stages=(2,2),split=True,lanes=1,fused_route=False)
        self.alpha=alpha
        # Opt in per Fast instance. Keep --expert-legacy on the two-launch path.
        self.fused_gate=fast and os.getenv("MAGI77_FUSED_GATE", "0")=="1"

    def weights(self,gs,ds):
        self.tiers=ds[6]
        return (*rowdecode(gs,True),*rowdecode(ds,True))

    def batch(self,X,SX,h,order,weight,gs,ds,table,t0,t1):
        gate,gsc,down,dsc=self.weights(gs,ds)
        if not self.fused_gate and not hasattr(self,'raw'):self.raw=X.new_empty((self.rows,4096),dtype=torch.float16)
        slots=self.slots[0]
        hid,sh,_=self.lane[0]
        step=self.rows//self.bm
        for a in range(t0,t1,step):
            n=min(step,t1-a)
            if self.fused_gate:
                _gate_restore8[(n*16,)](X[:,h*512:],SX[:,h:],order,gate,gsc,table,a,
                    sign(X.device,54321),self.h,hid,sh,X.shape[1],32,64,True,self.gate_group,
                    num_warps=8,num_stages=2)
            else:
                _gate8[(n*32,)](X[:,h*512:],SX[:,h:],order,gate,gsc,table,a,self.raw,X.shape[1],self.bm,128,64,self.gate_group,num_warps=4,num_stages=2)
                _restore[(n*self.bm//16*8,)](self.raw,sign(X.device,54321),self.h,hid,sh,n*self.bm,16,True,num_warps=4)
            kn._second[(n*(512//self.bn),)](hid,sh,down,dsc,order,weight,table,a,slots,
                2048,512,8,512,self.bm,self.bn,self.bk2,self.sb2,self.mode2,False,False,self.tiers,*self.alpha,
                num_warps=4,num_stages=2)
