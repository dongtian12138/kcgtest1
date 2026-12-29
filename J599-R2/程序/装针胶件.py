"""Pin-populated barrier. Introduce the shaft before compressing the insert.
One full cycle, retaining stored energy and contact conditions at every station.
"""
from 轴对称 import *
import hashlib
def process(m,n):
    tag=f'lip_populated{m}_n{n}'
    a=Solid('lip',m,kp=12000.,beta=.25,vol_log=True,socket_metal=True)
    built=root/'构建/FEM'/tag;built.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    a.begin-=.21
    # Pin installation is a separate radial expansion at free axial clearance.
    x=a.x.copy();press=[]
    if (built/'field.npz').exists() and (built/'curve.json').exists() and (built/'install.json').exists():
        with np.load(built/'field.npz',allow_pickle=False)as z:
            assert np.array_equal(a.x,z['initial'])and np.array_equal(a.q,z['cells'])
            x=z['preloaded'].copy()
        press=json.loads((built/'install.json').read_text())
        a.pin_radius=B['pin_d']/2
        x0,d0=a.solve(x,a.begin,maxiter=2)
        assert np.allclose(x,x0,rtol=0,atol=1.e-10)and abs(press[-1][1]-d0['energy_Nmm'])<1.e-10
    else:
        for r in np.linspace(B['lip_hole_unloaded']/2,B['pin_d']/2,11):
            a.pin_radius=r;x,d=a.solve(x,a.begin,maxiter=180)
            assert abs(d['force_N'])<1e-7
            press.append([float(r),d['energy_Nmm'],d['pin_radial_N'],d['pin_radial_pen_mm']])
        (built/'install.json').write_text(json.dumps(press,indent=2))
    reference=x.copy();U0=press[-1][1]
    sig=hashlib.sha256(a.x.tobytes()+reference.tobytes()+str(n).encode()).hexdigest()
    print(tag,'installed',press[-1],'outer_radius',x[a.x[:,1]<B['lip_b'],0].max(),'nose',x[:,1].min(),flush=True)
    for branch in ('curve','unload'):
        out=built/('field.npz'if branch=='curve'else'return.npz')
        result=built/(branch+'.json')
        if out.is_file()and result.is_file():
            x=np.load(out,allow_pickle=False)['coords'][-1];continue
        cache=built/(branch+'_state.npz')
        seq=[];history=[]
        if cache.is_file():
            with np.load(cache,allow_pickle=False)as z:
                assert str(z['sig'])==sig
                seq=json.loads(str(z['seq']));history=list(z['history'].copy());x=history[-1].copy()
        order=np.linspace(a.begin,a.end,n+1)
        if branch=='unload':order=order[::-1]
        for i,D in enumerate(order):
            if i<len(seq):continue
            x,d=a.solve(x,D,maxiter=190)
            d['energy_Nmm']-=U0
            seq.append(d);history.append(x.copy())
            if i%10==0 or i==n:
                tmp=built/'latest.tmp'
                with tmp.open('wb')as f:np.savez(f,sig=np.array(sig),seq=np.array(json.dumps(seq)),history=np.array(history))
                tmp.replace(cache)
                print(tag,branch,i,round(d['force_N'],5),round(d['inner_radius_mm'],5),round(d['min_J'],6),round(time.monotonic()-t0,2),flush=True)
        result.write_text(json.dumps(seq,indent=2))
        np.savez_compressed(out,initial=a.x,preloaded=reference,coords=np.asarray(history),cells=a.q,trace=a.boundary)
        cache.unlink(missing_ok=True)
    print('return to installed shape',np.max(abs(x-reference)),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:
        m,n=map(int,s.split('/'));process(m,n)
