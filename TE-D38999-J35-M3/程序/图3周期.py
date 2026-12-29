"""Estimate drawing periodicity, not product tooth count. Run on the public US10938152B2 PDF.
No patent images are bundled.
"""
import cv2,numpy as np,tempfile,hashlib,subprocess as sp,sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def extract(p):
 with tempfile.TemporaryDirectory() as f:
  dst=Path(f)/'fig'
  sp.run(['pdftoppm','-f','4','-l','4','-singlefile','-scale-to','4500','-png',str(p),str(dst)],check=True)
  I=cv2.imread(str(dst)+'.png',0)
 assert I.shape==(4500,3478)
 n=8192;t=2*np.pi*np.arange(n)/n
 def measure(x0,y0,r,ids):
  x,y=x0+r[:,None]*np.cos(t),y0+r[:,None]*np.sin(t)
  b=1.-cv2.remap(I,x.astype('f'),y.astype('f'),cv2.INTER_LINEAR)/255.
  d=abs(np.fft.rfft(b,axis=1))/n
  return np.mean(d[:,ids],axis=0)
 # Maximise both the two harmonics at the first fit without assuming their count.
 c0=(1582,3287)
 def spectrum(dx,dy):
  u=measure(dx,dy,np.arange(506,529),np.arange(25,70))
  w=measure(dx,dy,np.arange(535,549),np.arange(55,121))
  return u,w
 def read(x,y):
  u,w=spectrum(x,y)
  return (float(u.max()+w.max()),int(25+u.argmax()),int(55+w.argmax()),x,y)
 a=[read(c0[0]+i,c0[1]+j)for i in (-2,-1,0,1,2)for j in (-2,-1,0,1,2)]
 s,t1,t2,x0,y0=max(a)
 u,w=spectrum(x0,y0)
 def top(val,k):return [(int(i)+k,round(float(val[i]),5))for i in np.argsort(val)[-5:][::-1]]
 report=dict(source='https://patentimages.storage.googleapis.com/90/8c/f6/ce3f62a0553520/US10938152.pdf#page=4',
     file_digest=hashlib.sha256(p.read_bytes()).hexdigest(),resolution=I.shape,samples_per_revolution=n,
     centre_px=[x0,y0],inner_band_px=[506,528],outer_band_px=[535,548],
     top_inner=top(u,25),top_outer=top(w,55),centre_trials=len(a),same_mode=sum(1 for q in a if q[1:3]==(t1,t2)),
     hypothesis=dict(teeth_per_row=t1,rows=2,phase_deg=180./t1,combined_order=t2),
     scope='Figure 3 of a DEUTSCH patent, no claimed mapping to a size 25 production unit.')
 assert t1==45 and t2==90 and report['same_mode']>=20
 print(report)
 (root/'验证/来源/双排周期.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':cv2.setNumThreads(1);extract(Path(sys.argv[1]))
