"""Process-local guard for Linux resident runs. inotify covers other readers too."""
import ctypes
import os
import json
import resource
import struct
from pathlib import Path

class Watch:
    def __init__(self,paths,*,open_only=False):
        self.fd=-1
        libc=ctypes.CDLL(None,use_errno=True)
        self.fd=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
        if self.fd<0:raise OSError(ctypes.get_errno(),'inotify_init1')
        self.paths={}
        self.identities={}
        self.issue=None
        self.invalid=None
        try:
            for path in paths:
                # 4-bit holds its original O_DIRECT descriptors for every step.
                # It may read, but no alternate loader should reopen a shard.
                mask=0x0020|0x0400|0x0800
                if not open_only:mask|=0x0001
                wd=libc.inotify_add_watch(self.fd,os.fsencode(path),mask)
                if wd<0:raise OSError(ctypes.get_errno(),'inotify_add_watch',os.fspath(path))
                self.paths[wd]=Path(path).name
                st=os.stat(path)
                self.identities[st.st_dev,st.st_ino]=Path(path).name
            if len(self.paths)!=len(paths):raise ValueError('Duplicate resident shard inode')
        except BaseException:
            self.close()
            raise

    def verify(self,step):
        try:
            data=os.read(self.fd,65536)
        except BlockingIOError:
            return
        # A read alarm applies to this clip only. A lost watch invalidates all later clips.
        offset=0
        first=None
        while offset<len(data):
            wd,mask,_,size=struct.unpack_from('iIII',data,offset)
            offset+=16+size
            path=self.paths.get(wd,'watch overflow')
            error=f'Resident model access: step={step} shard={path} event=0x{mask:x}, including external readers'
            if first is None:first=error
            if mask & ~(0x0001|0x0020):self.invalid=error
        if first:raise OSError(first)

    def check_detached(self,stage):
        # Inode identity also covers symlinks, alternate hard links and deleted paths.
        retained=[]
        for row in Path('/proc/self/maps').read_text().splitlines():
            cols=row.split(maxsplit=5)
            if cols[4]=='0':continue
            device=os.makedev(*(int(x,16) for x in cols[3].split(':')))
            name=self.identities.get((device,int(cols[4])))
            if name:retained.append(f'maps:{name}')
        for fd in os.listdir('/proc/self/fd'):
            try:st=os.stat('/proc/self/fd/'+fd)
            except FileNotFoundError:continue  # the iterator's own descriptor is closed
            name=self.identities.get((st.st_dev,st.st_ino))
            if name:retained.append(f'fd:{name}')
        if retained:raise OSError(f'Resident shards still open at {stage}: {sorted(set(retained))}')

    def collect(self,stage):
        # The event may belong to another process. Preserve evidence, never discard output.
        try:self.verify(stage)
        except OSError as exc:
            if self.issue is None:self.issue=str(exc)

    def report(self,stage,begin,end,path,*,rolling=False):
        self.collect(stage)
        try:self.check_detached(stage)
        except OSError as exc:
            if self.issue is None:self.issue=str(exc)
        reads=end[0]-begin[0]
        faults=end[1]-begin[1]
        clean=self.issue is None and reads==0 and faults==0
        result=dict(stage=stage,process_read_bytes=reads,major_faults=faults,
                    shard_watch_clear=self.issue is None,shard_error=self.issue,
                    verdict='零读盘验收通过' if clean else '零读盘验收不通过')
        if rolling:
            result.update(watch_scope="non-rolling shards", verdict="77+ 按步读盘，详见 SSD_STEP" if rolling=="low77" else "长片按步轮换，详见 SSD_STEP")
        data=json.dumps(result,ensure_ascii=False)
        print(data,flush=True)
        tmp=path.with_suffix('.json.tmp')
        tmp.write_text(data+'\n')
        tmp.replace(path)
        self.issue=self.invalid
        return result

    def close(self):
        if self.fd>=0:
            os.close(self.fd)
            self.fd=-1
    def __del__(self):
        self.close()


def process_usage():
    """Process storage bytes and major faults; neither identifies a particular model."""
    fields=dict(row.split(':') for row in Path('/proc/self/io').read_text().splitlines())
    return int(fields['read_bytes']),resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def lock_libraries():
    """Opt-in for a dedicated process only. Kernel releases pages on process exit."""
    libc=ctypes.CDLL(None,use_errno=True)
    count=0
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split()
        if len(fields)<6 or 'r' not in fields[1] or not fields[5].startswith('/'):continue
        if 'x' not in fields[1] and '.so' not in fields[5]:continue
        a,b=[int(v,16) for v in fields[0].split('-')]
        if libc.mlock2(ctypes.c_void_p(a),ctypes.c_size_t(b-a),1)==0:count+=b-a
    return count
