"""Audit actual poses, including the last integrated state. Last row has no subsequent force sample."""
from meshprobe import *
import ctypes as c
def run(name,tree='lining',rebuild=1,N=0,count=0,out=None):
 t0=time.monotonic()
 x=Read(name)
 q=x.log
 fn=c.CDLL(str(Path(os.getenv('AUDIT_LIB',str(source)))/('sheets-'+tree+'.so'))).evaluate
 fn.argtypes=[c.c_void_p]*3+[c.c_size_t,c.c_char_p,c.c_void_p,c.c_int]
 fn.restype=c.c_int
 size=min(len(x.X)+1,N) if N>0 else len(x.X)+1
 z=np.empty((size,6))
 rc=fn(x.m._address,x.d._address,x.X.ctypes.data,size,os.fsencode(mesh),z.ctypes.data,rebuild)
 if rc:raise RuntimeError(rc)
 hit=np.flatnonzero(z[:,0]>0)
 proper=np.flatnonzero(z[:,1]>0)
 bad=proper[z[proper,5]>1.e-7] if rebuild else []
 miss=proper[z[proper,5]>1.e8] if rebuild else []
 q=q.loc[q.tick<size].copy()
 q['touch']=z[q.tick,0]>0
 q['proper']=z[q.tick,1]>0
 q['modeled']=np.where((q.touch.to_numpy()&(rebuild==1))|(rebuild==2),z[q.tick,5],np.nan)
 q['length']=z[q.tick,2]
 q['mismatch']=q.proper&(q.thread_gap>1.e-7)
 q['absent']=q.proper&(q.thread_gap>1.e8)
 w=q[q.touch] if rebuild==1 else q
 delta=(w.thread_gap-w.modeled).abs()
 m=delta.max() if len(delta)>0 else 0.
 # Extra verification with FCL and archived gap at the pre-step pose
 samples=np.unique(np.linspace(0,size-1,count,dtype=int)) if count else np.array([],int)
 if count and len(hit):samples=np.unique(np.r_[samples,hit[np.unique(np.linspace(0,len(hit)-1,count,dtype=int))]])
 plus=sum(x.hit(k)!=(z[k,0]>0)for k in samples)
 a=dict(name=Path(name).name,version=tree,mode=rebuild,poses=len(z),possible=len(hit),proper=len(proper),max_segment_mm=z[:,2].max(),
      proper_positive=(len(bad) if rebuild else None),proper_missing=(len(miss) if rebuild else None),logged=len(q),logged_proper=int(q.proper.sum()),logged_positive=int(q.mismatch.sum()),
      logged_missing=int(q.absent.sum()),logged_unloaded=int((q.proper&(q.thread_normal==0)).sum()),
      gap_delta_mm=m if rebuild else None,verified_FCL=len(samples),FCL_difference=int(plus),elapsed=time.monotonic()-t0)
 if out:
    out=Path(out);out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(str(out)+'.npz',steps=hit,contact=z[hit],fcl=samples)
    q.to_csv(str(out)+'.csv',index=False)
    Path(str(out)+'.json').write_text(json.dumps(a,ensure_ascii=False,indent=2))
 print(Path(name).name,tree,len(z),len(proper),'positive',a['proper_positive'],'missing',a['proper_missing'],'logs contradiction',q.mismatch.sum(),'gap diff',a['gap_delta_mm'],'fcl',plus,'time %.2fs'%a['elapsed'],flush=True)
 return a
if __name__=='__main__':
 run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6])
