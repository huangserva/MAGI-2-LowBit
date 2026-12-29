"""Promote a small direct INT4 test pipeline entirely into pinned memory."""
import os


def make_resident(pipe):
    """Promote the entire disk tier once, then disconnect its file handles.
    For the INT4 probe this can cover selected layers. A smaller packed model
    may use the same lifetime for all layers.
    """
    from .direct4090 import pinned,PAGE,ROWS
    pipe.resident={}
    for idx,h in enumerate(pipe.heads):
        jobs=[]
        size=(256-h.gpu-h.ram)*sum(ROWS)+2*PAGE
        slot=pinned(1<<(size-1).bit_length())
        bank=pipe._read(h,slot,0,h.gpu,256-h.ram,jobs)
        actual=sum(j.result() for j in jobs)
        if abs(actual-size)>0.01*size:
            raise OSError(f'Bad initial read for {pipe.paths[h.layer]} head {h.index}')
        pipe.resident[idx]=bank
    for fd in pipe.fds:os.close(fd)
    pipe.fds.clear()
    pipe.expected=dict.fromkeys(pipe.expected,0)
    pipe.ring.clear()
