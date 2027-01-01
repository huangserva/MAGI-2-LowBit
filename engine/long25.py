"""Opt-in 77+ single-request T2V, 8 steps. MAGI Community License, non-commercial.
Uses the existing local MAGI kernels and weights. No additional quantization.
See 1bit/README.md for source credits, geometry, event ownership and bounds.
"""
from types import SimpleNamespace
import math
import torch
import torch.nn.functional as F
from . import stream, hm_q2, hm_dense, hm_kernels, hm_attention, post4090, loader4090, sparse25
from . import magi2 as m

ROWS = 16384
MAX = 189 * 1590 + 1299 + 4096
GIB = 1 << 30


def partitions(sizes, step=ROWS):
    """(global slice, per-kind counts). Preserve modality IDs even on a single-kind slice."""
    total = sum(sizes)
    for lo in range(0, total, step):
        hi = min(total, lo + step)
        offsets, counts = 0, []
        for size in sizes:
            counts.append(max(0, min(hi, offsets + size) - max(lo, offsets)))
            offsets += size
        assert sum(counts) == hi - lo
        yield slice(lo, hi), counts


class Store:
    """Interleave 5 host slices with 14 resident slices. Two independent DMA lanes.
    Each host range always uses the same FIFO lane for both directions, all passes.
    A ready event protects each read. A consumed event protects each write.
    """
    def __init__(self, sizes, dev):
        self.cuts = list(partitions(sizes))
        self.dev = dev
        self.local = {}
        self.host = {}
        self.buf = []
        self.dma = []
        n = sum(sizes)
        if not 0 < n <= MAX or len(self.cuts) > 19:
            raise ValueError("长片残差行数超限")
        dtype = torch.bfloat16
        count = sum(sl.stop - sl.start for sl, _ in self.cuts[::4])
        alloc = 1 << (count * 49152 - 1).bit_length()
        assert alloc <= 4 * GIB
        loader4090.protect(alloc)
        self.pool = torch.empty(count, 4, 6144, dtype=dtype, device='cpu', pin_memory=True)
        cursor = 0
        for i, (sl, _) in enumerate(self.cuts):
            length = sl.stop - sl.start
            if i % 4:
                self.local[i] = torch.empty(length, 4, 6144, dtype=dtype, device=dev)
            else:
                self.host[i] = self.pool[cursor:cursor + length]
                cursor += length
        for _ in range(2):
            self.buf.append(torch.empty(ROWS, 4, 6144, dtype=dtype, device=dev))
            lane = torch.cuda.Stream(device=dev)
            lane.wait_stream(torch.cuda.current_stream(dev))
            self.dma.append(lane)
        print('SLICE_STORE', n, 'host_rows', count, 'pool_max', alloc, 'gpu_rows', n-count, flush=True)

    def walk(self, read=True, write=True):
        main = torch.cuda.current_stream(self.dev)
        ready = {}
        def queue(i):
            if i not in self.host:
                return
            lane = i // 4 % 2
            st = self.dma[lane]
            dst = self.buf[lane][:len(self.host[i])]
            with torch.cuda.stream(st):
                if read:
                    dst.copy_(self.host[i], non_blocking=True)
                ready[i] = dst, st, st.record_event()
        queue(0)
        for i, (sl, sizes) in enumerate(self.cuts):
            if i in self.local:
                yield sl, sizes, self.local[i]
                continue
            queue(i + 4)
            s, lane, event = ready.pop(i)
            main.wait_event(event)
            yield sl, sizes, s
            lane.wait_stream(main)
            if write:
                with torch.cuda.stream(lane):
                    self.host[i].copy_(s, non_blocking=True)

    def close(self):
        for lane in self.dma:
            lane.synchronize()


def embed(model, x, text, features, sl, sizes, s):
    hidden = s.flatten(1)
    base = sl.start
    projection = None
    for part, kind, _ in stream.chunks(sizes, model.options.token_chunk):
        rows = slice(base + part.start, base + part.stop)
        if kind == m.TEXT:
            emb = model.pre.text_embedder
            begin = rows.start - (len(x) - len(text))
            if projection is None:
                projection = emb.weight.to(x.device), emb.bias.to(x.device)
            hidden[part] = F.linear(text[begin:begin + part.stop-part.start].float(), *projection)
        else:
            emb = model.pre.video_embedder if kind == m.VIDEO else model.pre.audio_embedder
            hidden[part] = emb(x[rows, :emb.in_features].float())
        hidden[part, :features.shape[1]] = features[rows]


def extract(model, out, sl, sizes, s):
    for part, kind, _ in stream.chunks(sizes, model.options.token_chunk):
        if kind != m.TEXT:
            proj = model.post.final_linear_video if kind == m.VIDEO else model.post.final_linear_audio
            rows = slice(sl.start + part.start, sl.start + part.stop)
            normed = m.rms_norm(s[part].flatten(1), None, [], 1e-6, torch.float32)
            out[rows, :proj.out_features] = proj(normed).to(out.dtype)


def project_qkv(gl, att, x, sizes, perm, rope, q, k, v, gates):
    # All offsets passed to these kernels are LOCAL to the slice, including RoPE.
    act = gl.norm_rotate(x, att.pre_norm, sizes, keep=x)
    weights = att.linear_g.weight.view(att.linear_g.num_modality, 64, -1)
    for part, kind, _ in stream.chunks(sizes, 8192):
        torch.sigmoid(F.linear(x[part].float(), weights[kind if len(weights)>1 else 0]), out=gates[part])
    raw = gl.project(att.linear_qkv, act, sizes, x.new_empty(len(x), 10240))
    del act
    # QKV and output DMD2 deltas use the same 16384-row boundaries as the residuals.
    if gl.adapter is not None:
        gl.adapter.qkv.add(x, raw)
    for target, norm, offset, heads in ((q, att.q_norm, 0, 64), (k, att.k_norm, 8192, 8), (v, None, 9216, 8)):
        for part, kind, _ in stream.chunks(sizes, ROWS):
            coeff = rope if norm is None else norm.weight.view(norm.num_modality, -1)[kind if norm.num_modality > 1 else 0].contiguous()
            hm_dense._head_finish[((part.stop-part.start)*(heads//8),)](
                raw, coeff, rope, perm, target, part.start, 10240, offset, heads, 48, norm is not None, num_warps=4)


def project_out(gl, att, q, gates, sizes, perm):
    act = gl.rows(len(q), 8192, q.device)
    h = hm_kernels.h16(q.device)
    def transform(lo, hi, kind, mode):
        hm_dense._gate_rotate[(((hi-lo+31)//32)*32,)](
            q, gates, perm, h, act[0 if mode == 'int8' else 2], act[1], lo, hi, 8192, 32, mode, num_warps=4)
    gl.spread(sizes, transform)
    x = gl.project(att.linear_proj, act, sizes, q.new_empty(len(q), 6144))
    if gl.adapter is not None:
        x.addmm_(gl.adapter.proj.gated(q, perm, gates), gl.adapter.proj.b.T)
    return x


def full_core(sage, q, k, v, sinks):
    """Split queries at Sage 128-row boundaries. Each query sees all keys."""
    chunk = 2 * ROWS if len(q) > 4 * ROWS else ROWS
    for start in range(0, len(q), chunk):
        part = q[start:start + chunk]
        values, lse = sage(part, k, v)
        if lse.shape != (1, 64, len(part)):
            raise RuntimeError(f'Expected NHD Sage LSE [1,64,Q], got {lse.shape}')
        norm = lse[0].T.float()
        if hm_attention._state['log2']:
            mean = k.float().mean(0).repeat_interleave(8, 0)
            norm = norm * math.log(2.) + torch.einsum('nhd,hd->nh', part.float(), mean) / math.sqrt(128)
        mass = torch.sigmoid(norm - sinks.float())
        torch.mul(values[0], mass[..., None], out=part)
        del values, lse, mass, norm
    return q


def attention_core(sage, q, k, v, sinks, *, model, layer, video):
    """One bank per layer. Sparse selection always uses global video offsets."""
    pipe = model._staging
    step, n = model.step + 1, len(q)
    if not (0 < video < n <= MAX and k.shape == v.shape == (n, 8, 128)
            and q.shape == (n, 64, 128) and layer == pipe.current
            and pipe.long_layers == (step - 1) * 40 + layer and 1 <= step <= 8):
        raise ValueError('30 秒长片的层序或注意力布局不符')
    pipe.long_layers += 1
    keep = pipe.long_keep
    state = sparse25._current.get()
    if keep == 100 and state is None:
        return full_core(sage, q, k, v, sinks)
    if (keep != 50 or state is None or state['model'] is not model or step != state['step']
            or video != state['video'] or n != state['valid']):
        raise ValueError('长片注意力策略与采样请求不符')
    if not sparse25.eligible(step, layer):
        return full_core(sage, q, k, v, sinks)
    state['layers'].append(layer)
    return sparse25.attend(sage, q, k, v, sinks, n, video, keep, start=0,
                           window=sparse25.WINDOW, log2=hm_attention._state['log2'])


def expert_alias(pipe, moe, bank, options, interrupt):
    """The original Fast.begin routes and rotates every input before Fast.finish
    overwrites any head. Keep a single [N,8192] input/output storage."""
    from .mixed_layout import FMT
    gate, down = moe.source_W_gate_up, moe.source_W_down
    assert gate.fmt == down.fmt == FMT
    src = bank.view(-1,16,512)
    with pipe.reader(gate, down) as reader:
        out = hm_q2.experts('int8', moe, options, interrupt, reader, src, src,
                            moe.router.weight.view(16,256,512), moe.router.expert_bias.view(16,256))
    assert out.data_ptr() == bank.data_ptr()


def split_mlp(gl, mod, x, sizes, bank, shared):
    act = gl.norm_rotate(x, mod.pre_norm, sizes, both=True, keep=x)
    gl.project(mod.split_linear, act, sizes, bank, exact=True)
    gl.shared_dmd2(mod, act, sizes, x)
    gl.ffn(mod.modality_gate_up_proj, mod.modality_down_proj, act, sizes, x, add=True)
    shared.copy_(x)


def next_layer(model, i):
    pipe = model._staging
    pipe.current = i
    with pipe.handles[i] as handle:
        with torch.device('meta'):
            layer = m.TransformerLayer(model.cfg, i)
        stream._load(handle, layer, f'block.layers.{i}.', model._device)
    gl = hm_q2.glue()
    if 2 <= i < 38:
        gl.adapter = pipe.dmd2[i]
        gl.adapter.validate(layer)
    for branch in (layer.mhc_attn, layer.mhc_mlp):
        branch.parts = hm_dense.split_head(branch.proj)
    return layer, gl


@torch.inference_mode()
def sliced(model, x, text, coords, modality, features, valid):
    pipe = model._staging
    n, dev = len(x), x.device
    if (not model.direct or stream.expert_mode!='int8' or not getattr(pipe,'dmd2',None)
        or getattr(pipe,'rolling',None) or model.cfg.num_layers!=40 or model.pre.width!=24576
        or not hm_attention._state.get('strict_story') or not hm_attention._state.get('sage')
        or not (n == valid <= MAX) or model.options.token_chunk != 512):
        raise ValueError('25fps slices require 77+ resident Fast, strict Sage, no padding, DMD2')
    ctx = m.ForwardContext(modality, valid)
    if not torch.equal(ctx.perm, torch.arange(n,device=dev)) or ctx.sizes[2] != len(text):
        raise ValueError('25fps slices require sorted video/audio/text with no references')
    rope = model.pre.rope(coords).float().contiguous()
    if rope.shape != (n,96):
        raise ValueError("长片 RoPE 布局不符")
    indices = torch.arange(ROWS, device=dev, dtype=torch.long)
    bank = x.new_empty(n,8192,dtype=torch.bfloat16)
    q = bank.view(n,64,128)
    gates = x.new_empty(n,64,dtype=torch.float32)
    post, res = bank.new_empty(n,4), bank.new_empty(n,4,4)
    # This smaller array survives until next layer's merge.
    shared = bank.new_empty(n,6144)
    result = x.new_zeros(n, model.post.out_dim)
    pending = None
    store = Store(ctx.sizes, dev)
    try:
        pipe.begin(model.step, model.more)
        for i in range(40):
            model.interrupt()
            layer, gl = next_layer(model,i)
            att, mlp = layer.attention, layer.mlp
            k, v = bank.new_empty(n,8,128), bank.new_empty(n,8,128)
            # Pass A consumes the previous MoE result before replacing those rows by Q.
            for sl, sizes, s in store.walk(read=i>0,write=i==0 or pending is not None):
                if i == 0:
                    embed(model,x,text,features,sl,sizes,s)
                if pending is not None:
                    gl.project(pending, gl.rotate(bank[sl],sizes),sizes,shared[sl],add=True)
                    post4090.update(s,shared[sl],post[sl],res[sl])
                p,r,rows = gl.branch_inputs(layer.mhc_attn,s,sizes)
                post[sl].copy_(p)
                res[sl].copy_(r)
                project_qkv(gl,att,rows,sizes,indices[:len(s)],rope[sl],q[sl],k[sl],v[sl],gates[sl])
                del rows, p, r
            pending = None
            model.interrupt()
            attended = attention_core(hm_attention._state['sage'],q,k,v,att.sinks,model=model,
                                      layer=i,video=ctx.sizes[0])
            assert attended.data_ptr()==bank.data_ptr()
            del k, v, attended
            # Pass B consumes attention before writing the expert input over its own Q.
            for sl,sizes,s in store.walk(write=i!=39):
                y = project_out(gl,att,q[sl],gates[sl],sizes,indices[:len(s)])
                post4090.update(s,y,post[sl],res[sl])
                del y
                p,r,rows = gl.branch_inputs(layer.mhc_mlp,s,sizes)
                if gl.adapter is None:
                    y = gl.mlp(None,None,mlp,rows,SimpleNamespace(sizes=sizes))
                    post4090.update(s,y,p,r)
                    del y
                else:
                    split_mlp(gl,mlp,rows,sizes,bank[sl],shared[sl])
                    post[sl].copy_(p)
                    res[sl].copy_(r)
                del p, r, rows
                if i == 39:
                    extract(model,result,sl,sizes,s)
            if gl.adapter is not None:
                expert_alias(pipe,mlp.moe_mlp,bank,model.options,model.interrupt)
                pending = mlp.merge_linear
            model.on_layer()
        assert pending is None
        pipe.finish(model.step+1)
        model.step += 1
        model.cache.frozen = True
        return result
    finally:
        store.close()


class LongTransformer(stream.StreamingTransformer):
    """Only the session for a validated single 30-second clip uses this path."""
    __call__ = sliced
