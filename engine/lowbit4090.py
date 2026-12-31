"""Independent rotated-basis MAGI decoder. Reference formats: LatentFlow grids.py.
Gate/up and down use the same activation rotations as the INT4 path.
"""
import json
from types import SimpleNamespace
import torch
import triton
import triton.language as tl
from .unpack import _e4m3
from .shard4090 import Handle
from . import mixed_layout as mixed

B='binary_ldlq_1bit'
Q='qtip_tcq_2bit'
E='quip_e8p_2bit'
FORMATS={B:('weight','weight_s_rel','weight_s_channel'),
         Q:('weight','weight_s_rel','weight_s_channel','weight_codebook_qtip'),
         E:('weight_idx','weight_s_rel','weight_s_channel','weight_codebook_e8p','weight_signs')}

@triton.jit
def _expand(Code, Scale, Channel, Book, Signs, Out, K:tl.constexpr, Mode:tl.constexpr, T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    row=i//K
    gain=_e4m3(tl.load(Scale+i//64))*tl.load(Channel+row).to(tl.float32)
    if Mode==2:
        # State consists of the previous nibble and two bits of its predecessor.
        j=i//4
        byte=tl.load(Code+j).to(tl.int32)
        prev=tl.load(Code+j-1,mask=j%(K//4)!=0,other=0).to(tl.int32)
        even=((prev&3)<<8)|(prev&240)|(byte&15)
        odd=((prev&48)<<4)|((byte&15)<<4)|(byte>>4)
        edge=tl.where(i%4<2,even,odd)
        val=tl.load(Book+2*edge+i%2)
    else:
        byte=tl.load(Code+i//8).to(tl.int32)
        if Mode==1:
            val=tl.where(((byte>>(i%8))&1)!=0,1.,-1.)
        else:
            sign=tl.load(Signs+i//8).to(tl.int32)
            mag=tl.load(Book+8*byte+i%8)
            val=tl.where(((sign>>(i%8))&1)!=0,-mag,mag)
    tl.store(Out+i,gain*val)

def decode(fmt,data):
    q,r,c,*extra=data
    k=q.shape[-1]*(4 if fmt==Q else 8)
    if k%64 or any(not x.is_contiguous() for x in data):
        raise ValueError('unsupported packed layout')
    out=torch.empty((*q.shape[:-1],k),device=q.device,dtype=torch.bfloat16)
    book=extra[0] if extra else c
    signs=extra[1] if fmt==E else q
    t=1024 if out.numel()%1024==0 else 64
    _expand[(out.numel()//t,)](q,r.view(torch.uint8),c,book,signs,out,k,{B:1,Q:2,E:3}[fmt],t)
    return out

class Shard(Handle):
    def __init__(self):
        super().__init__()
        self.alpha=None
        self.mixed_banks={}

    def bank(self,prefix,shape):
        if prefix in self.mixed_banks:return self.mixed_banks[prefix]
        cfg=json.loads(bytes(self.values[prefix+'.comfy_quant'].tolist()))
        fmt=cfg['format']
        if fmt==mixed.FMT:
            result=mixed.bank(self.values,prefix,shape,cfg,self.alpha)
            self.mixed_banks[prefix]=result
            return result
        if fmt not in FORMATS:raise ValueError(f'Unknown expert format {fmt}')
        p=[self.values[prefix+'.'+s] for s in FORMATS[fmt]]
        e,n,k=shape
        if not (cfg.get('convrot_groupsize',256)==256 and cfg.get('group_size',64)==64 and
                cfg.get('num_experts',e)==e and p[0].shape==(e,n,k//(4 if fmt==Q else 8)) and
                p[0].dtype==torch.uint8 and p[1].shape==(e,n,k//64) and p[1].dtype==torch.float8_e4m3fn
                and p[2].dtype in (torch.float32,torch.float16) and p[2].shape==(e,n)):
            raise ValueError(f'Invalid {prefix} {cfg}')
        if fmt!=B and (p[3].shape!=((1024,2) if fmt==Q else (256,8)) or p[3].dtype!=torch.float32):
            raise ValueError('Invalid codebook')
        if fmt==E and (p[4].shape!=p[0].shape or p[4].dtype!=torch.uint8):
            raise ValueError('Invalid sign bits')
        return SimpleNamespace(fmt=fmt,parts=p,rotated=True)

class Reader:
    def __init__(self,pipe,gate,down):
        self.pipe,self.layer,self.pool=pipe,pipe.current,True
        self.gate,self.down=gate,down
    def __enter__(self):return self
    def __exit__(self,*exc):return False
    def _issue(self,span):
        a,b=span
        with torch.cuda.stream(self.pipe.stream):
            if self.gate.fmt==mixed.FMT:
                pair=[mixed.issue(bank,a,b,self.pipe.device) for bank in (self.gate,self.down)]
                return pair,self.pipe.stream.record_event()
            pair=[[t if j==3 else t[a:b].to(self.pipe.device,non_blocking=True)
                   for j,t in enumerate(bank.parts)] for bank in (self.gate,self.down)]
            return pair,self.pipe.stream.record_event()
    def batches(self,spans):
        current=torch.cuda.current_stream(self.pipe.device)
        ticket=self._issue(spans[0]) if spans else None
        for j in range(len(spans)):
            pair,event=ticket
            current.wait_event(event)
            for bank in pair:
                for t in bank:
                    if isinstance(t,torch.Tensor):t.record_stream(current)
            if j+1<len(spans):ticket=self._issue(spans[j+1])
            yield pair

class Resident:
    def __init__(self,device):
        self.device=device
        self.handles={}
        self.stream=torch.cuda.Stream(device=device)
        self.expected={}
        self.watch=None
        self.current=None
        self.ready=False
    def reader(self,gate,down):
        return Reader(self,gate,down)
    def begin(self,*args):
        if not self.ready:raise RuntimeError('unsealed resident model')
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
    def finish(self,step=None):
        self.stream.synchronize()
        if self.watch is not None and self.watch.fd>=0:self.watch.collect(step)
    def clear(self):self.finish()

def load_resident(files,device,gpu_gib=40,host_gib=87):
    from .loader4090 import load_resident as load
    return load(files,device,gpu_gib,host_gib)
