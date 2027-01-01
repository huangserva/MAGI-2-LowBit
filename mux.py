import av,io,numpy as np
from fractions import Fraction
def movie(frames,wave,*,fps=12.5):
 n=len(frames)
 rate=Fraction(fps)
 if (fps,n) not in ((12.5,65),(12.5,189),(25,130),(25,150),(25,186),(25,750)):
  raise ValueError("帧率与帧数不匹配")
 if frames.shape!=(n,480,848,3) or wave.shape!=(int(n*44100/rate),2):
  raise ValueError("视频帧数、画幅或双声道采样数不符")
 dst=io.BytesIO()
 with av.open(dst,mode='w',format='mp4') as out:
  v=out.add_stream('libx264',rate=rate)
  v.width=848;v.height=480;v.pix_fmt='yuv420p'
  v.options={'crf':'16','threads':'4'}
  a=out.add_stream('aac',rate=44100)
  a.layout='stereo';a.bit_rate=192000
  for j,x in enumerate(frames):
   f=av.VideoFrame.from_ndarray(np.ascontiguousarray(x),format='rgb24')
   f.pts=j;f.time_base=1/rate
   for p in v.encode(f):out.mux(p)
  for p in v.encode(None):out.mux(p)
  for j in range(0,len(wave),1024):
   f=av.AudioFrame.from_ndarray(np.ascontiguousarray(wave[j:j+1024].T,dtype='f'),format='fltp',layout='stereo')
   f.pts=j;f.sample_rate=44100;f.time_base=Fraction(1,44100)
   for p in a.encode(f):out.mux(p)
  for p in a.encode(None):out.mux(p)
 return dst.getvalue()
if __name__=='__main__':
 by=movie(np.zeros((65,480,848,3),np.uint8),np.zeros((229320,2),'f'))
 with av.open(io.BytesIO(by)) as src:
  for s in src.streams:print(s.type,s.frames,s.time_base*s.duration)
  print('decode',sum(1 for f in src.decode(video=0)))
