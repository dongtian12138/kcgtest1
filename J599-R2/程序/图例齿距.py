"""Measure Fig. 1a on PDF p11 of CN116243430A. This is an optical example only.
Pass the downloaded document path as argv[1]. No bitmap or drawing is redistributed.
"""
import json,subprocess,tempfile,sys
from pathlib import Path
import cv2,numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
cv2.setNumThreads(1)
out=Path(__file__).resolve().parents[1]/'验证/图像'
def recover(file):
    with tempfile.TemporaryDirectory() as d:
        f=str(Path(d)/'p')
        subprocess.run(['pdftoppm','-gray','-f','11','-scale-to','4600','-singlefile','-png',str(file),f],check=True)
        im=cv2.imread(f+'.png',0)
    assert im.shape==(4600,3251)
    th=np.arange(2304)*np.pi/1152
    q=np.linspace(1.075,1.102,18)[:,None]
    def signal(p):
        cx,cy,h,v,a=p;a=np.deg2rad(a)
        x=cx+q*(np.cos(a)*h*np.cos(th)-np.sin(a)*v*np.sin(th))
        y=cy+q*(np.sin(a)*h*np.cos(th)+np.cos(a)*v*np.sin(th))
        z=cv2.remap(im,x.astype('f'),y.astype('f'),cv2.INTER_LINEAR).mean(0)
        return z-gaussian_filter1d(z,16,mode='wrap')
    def spectrum(p):return np.abs(np.fft.rfft(signal(p)))/1152.
    # Approximate inner rim in drawing coordinates. The toothed edges are
    # slightly higher than the inner edge. One optimization per harmonic.
    p0=np.array([963,705,265.3,381.4,63.88])
    lim=list(zip(p0-[14,19,10,10,2],p0+[14,19,14,10,2]))
    results=[]
    for k in range(57,81):
        r=minimize(lambda p:-spectrum(p)[k],p0,method='Nelder-Mead',bounds=lim,options={'xatol':1.e-3,'maxiter':340})
        z=signal(r.x);peaks=find_peaks(-z,prominence=40,distance=20)[0]
        # Additional independent extrema count at the optimized sampling ellipse.
        steps=np.diff(np.r_[peaks,len(th)+peaks[:1]])*360./len(th)
        results.append(dict(harmonic=k,amplitude=round(float(-r.fun),5),rim=r.x.round(5).tolist(),n_extrema=len(peaks),step_deg_quantiles=np.percentile(steps,[5,50,95]).round(4).tolist()))
    results.sort(key=lambda k:-k['amplitude'])
    data=dict(source='https://patentimages.storage.googleapis.com/a7/a2/57/dd76705f2a91eb/CN116243430A.pdf#page=11',figure='1a',scope='Optical connector reference drawing only. Illustrated detail is not a J599/26FJ35PN measurement or requirement.',fit=results)
    (out/'光纤型参考图周期.json').write_text(json.dumps(data,indent=2))
    print(results[:2])
if __name__=='__main__':recover(sys.argv[1])
