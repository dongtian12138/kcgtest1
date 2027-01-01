"""Offline validation. Use the true axes only after depth-only inference."""
from 同站测轴 import *
from 后盘轴向 import estimate
from 图像独立回读 import img
def assess():
    root=cmodel(scene);sys.path[:0]=[str(root),str(root/'finish')]
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from twin.arm import H_B,B_W
    out=[]
    for folder in sorted((D/scene/'初握相机').glob('*/来源.json')):
        meta=read(folder);j=meta['action'];p,g,o=paths(meta['version'],meta['trial'])
        f=folder.parent/f'band_{j}.npz';empty=p/'pickup/depth.npz'
        assert sha(f)==meta['acquisition']and sha(empty)==meta['empty']
        profile=read(root/'finish/protocol.json')
        conf,=[k for k in profile['inputs'].values() if k['tag']==meta['condition']]
        imgs={k:img(f,k) for k in ['wrist','fixed']}
        est=estimate(img(empty,'fixture'),imgs,CENTER,fit_rim,H_B@B_W,conf['camera'][0])
        # State is available only to this independent diagnostic.
        assert meta['stamp']==sha(D/meta['station'])
        (_,d),_=read_state(p,D/meta['station'],j)
        A=d.body('instrumented_tool').xmat.reshape(3,3)[:,2];S=d.body('socket').xmat.reshape(3,3)[:,2]
        actual=np.cross(A,S)
        z=dict(t=meta['trial'],v=meta['version'],j=j,est=est,actual_normal=A.tolist(),actual_guide=S.tolist(),
               tilt_deg=float(np.rad2deg(np.arccos(np.clip(A@S,-1.,1.)))),registration=sha(folder))
        if 'toward'in est:
            z.update(offset_deg=float(np.degrees(np.linalg.norm(actual-est['toward']))))
            print(z['t'],j,est['valid'],*[round(q,3)for q in (z['tilt_deg'],est['tilt_deg'],z['offset_deg'],est['gap_deg'],est['sigma_deg'])],np.round(np.degrees(actual[:2]),2),np.round(np.degrees(est['toward'][:2]),2))
        else:print(z['t'],j,'unobservable')
        out.append(z)
    write(O/scene/'后盘测轴复核.json',dict(sensor_only=True,controls=False,reader=sha(Path(__file__)),estimator=sha(Path(__file__).with_name('后盘轴向.py')),images=out))
if __name__=='__main__':assert __debug__;assess()
