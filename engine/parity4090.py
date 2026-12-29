"""Slow validation only: interleave two independent, full 16-step trajectories.

The reference package is an unmodified git archive of 4ce06d8. Use no cache
on that side, preserving the routing path (per-head for the four GPU-resident
MoE layers, pipelined otherwise). Each trajectory feeds back its own latents.
"""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
import torch
from . import timing4090 as trace


class Captured(Exception):
    pass


def measure(left,right):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError('Reference shape or dtype changed')
    if torch.equal(left.view(torch.int16),right.view(torch.int16)):
        return dict(equal=True, cosine=1., max_abs=0., different=0)
    pieces=[]
    for x,y in zip(left.split(256),right.split(256)):
        a,b=x.float(),y.float()
        pieces.append(torch.stack([(a*a).sum(dtype=torch.float64),
                                   (b*b).sum(dtype=torch.float64),
                                   (a*b).sum(dtype=torch.float64),
                                   (a-b).abs().max(), (a!=b).sum()]))
    parts=torch.stack(pieces)
    xx,yy,xy,_,n=parts.sum(0).tolist()
    return dict(equal=False,cosine=xy/(xx*yy)**.5,
                max_abs=parts[:,3].max().item(),different=int(n))


class Pair:
    def __init__(self,root,model,seq,video,audio,device):
        path=Path(__file__).resolve().parents[2]/'reference'/'backend'/'__init__.py'
        spec=importlib.util.spec_from_file_location('magi_reference',path)
        package=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=package
        spec.loader.exec_module(package)
        from magi_reference import stream, weights
        self.stream=stream
        self.model=stream.StreamingTransformer(root,weights.Swap(16,512,True,True),
                                               device,lambda:None,model.interrupt,files=model.files)
        self.seq=seq
        self.video=video.clone()
        self.audio=audio.clone()
        self.hidden=None

    def before(self,times,t):
        def capture(hidden,rope,ctx):
            self.hidden,self.rope,self.ctx=hidden,rope,ctx
            raise Captured
        self.model._run_layers=capture
        try:
            self.seq.forward(self.model,self.video,times,self.audio,t)
        except Captured:
            return
        raise RuntimeError('Reference capture failed')

    def layer(self,i,hidden):
        ref=self.model
        # The original fully GPU-cached layers selected _heads instead of
        # _heads_pipelined. Disable staging there to preserve that code path.
        opts=replace(ref.options,prefetch=not (2<=i<6))
        self.stream.run_layer(ref.files[i+1],i,self.hidden,self.rope,self.ctx,ref.cfg,
                              opts,ref.interrupt,staging=ref._staging)
        trace.emit('parity',step=trace.number,layer=i,**measure(self.hidden,hidden))

    def after(self,times,t,dv,da):
        def resume(hidden,rope,ctx):
            hidden.copy_(self.hidden)
            self.hidden=self.rope=self.ctx=None
        self.model._run_layers=resume
        v,u=self.seq.forward(self.model,self.video,times,self.audio,t)
        self.video.sub_(v*dv)
        self.audio.sub_(u*da)
