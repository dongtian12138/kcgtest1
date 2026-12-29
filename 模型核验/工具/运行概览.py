from 对接台 import *
def readseries(file):
    n=file.stat().st_size//(8*len(cols))
    return np.memmap(file,dtype=float,shape=(n,len(cols)),mode='r').view([(i,float)for i in cols]).reshape(-1)
if __name__=='__main__':
    for f in sorted(TEMP.glob('*.f64')):
        a=readseries(f)
        if not len(a):continue
        print(f.stem, '%.2fs phase %d'%(a['time'][-1],a['phase'][-1]),'Theta D Dmax',*[round(k,3) for k in [a['spin'][-1],a['depth'][-1],a['depth'].max()]],'max Fseal, Fclip, Fstop',*[round(a[k].max(),2) for k in ('Nseal','Nclip','Nstop')], 'err', '%.3g'%a['wrench_err'].max())
