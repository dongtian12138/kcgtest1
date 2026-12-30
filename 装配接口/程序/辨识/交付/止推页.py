"""Build a self-contained visual inspection of two recorded bearing solves.
The browser gets only joint displacements and contact observations."""
from pathlib import Path
import numpy as np,os,math,hashlib,base64,json,argparse
here=Path(__file__).resolve().parent;ad=here.parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def series(root,variant,z):
    a=ad/'验证'/('L定版'if variant else'L整程')/'同窗止推'
    name=z+('_corrected'if variant else'_original');f=a/(name+'.json');s=read(f)
    assert s['branch']==name and s['script']==sha(here.parent/'同窗止推.py')and s['observation_only']
    assert sha(f.with_suffix('.csv'))==s['page']and bool(s['revision']['resolve'])==bool(variant)
    w=root/name
    def matrix(name,width,h):
        p=w/name;assert sha(p)==h
        q=np.fromfile(p,dtype='<f8').reshape(-1,width);assert len(q)==s['steps']and np.isfinite(q).all()
        return q
    p=matrix('thrust.f64',9,s['pressure_sha'])
    m=lambda k,n:matrix(k,n,s['samples'][k]['sha256'])
    x=m('trace.csv.poses',31);a=m('thread.f64',18);u=matrix('2.f64',22,sha(w/'2.f64'))
    assert abs(p[:,0]-x[:,0]).max()<1.e-7 and np.max(abs(p[:,1]-1./7680))<1.e-12
    assert np.max(abs(p[:,3]-80000.*np.maximum(np.abs(x[:,29])-.5,0.)))<1.e-6
    assert (p[:,6]>1.e-5).sum()==s['steps_open_at_1e_7_mm']
    assert np.array_equal(u[:,[19,13,7]].max(0),s['f123_N'])
    force=u[:,[19,13,7]]
    submitted=np.loadtxt(f.with_suffix('.csv'),delimiter=',',skiprows=1)
    assert np.allclose(force[submitted[:,0].astype(int)],submitted[:,-3:],rtol=2.e-11,atol=1.e-12)
    if not variant:
        tag=s['name'];r=root.parent.parent.parent
        directory='辨识双环境'if tag.startswith('TE')else '适配双环境'
        if not (ad/'验证/L定版/同窗显示.json').exists():
            compare=r/directory/(tag+'-meter');signal=compare/'2.f64'
            assert sha(signal)==read(compare/'summary.json')['stages']['finish']['file_sha256']
            origin=np.memmap(signal,'<f8','r').reshape(-1,22)
            assert origin[s['step_start']:s['step_start']+len(u)].tobytes()==u.tobytes()
        else:
            key='TE'if tag.startswith('TE')else'C'
            assert read(ad/'验证/L定版/同窗显示.json')['inputs'][key]['source']['finger_sha']==sha(w/'2.f64')
    angle=np.rad2deg(x[:,30]-x[0,30]);gap=(.5-np.abs(x[:,29]))*1000.
    wave=np.column_stack([p[:,2],p[:,3],p[:,4],p[:,6],gap,angle,a[:,16],a[:,9],*force.T,a[:,10]])
    # Each channel is separately rounded for display only. Metrics use the
    # full-resolution double precision inputs and per-step clocks.
    buf=np.ascontiguousarray(wave.astype('<f4'));raw=buf.tobytes()
    data=base64.b64encode(raw).decode()
    receipt=dict(n=len(wave),finger_sha=sha(w/'2.f64'),file=sha(f),data=hashlib.sha256(raw).hexdigest(),
          error_max=np.max(np.abs(buf-wave),0).tolist(),primary=s['reference'],model=s['source'],pressure=s['pressure_sha'])
    peaks=wave.argmax(0).tolist();peaks[4]=int(gap.argmin())
    return dict(rows=len(wave),data=data,start=p[0,0],end=p[-1,0],peaks=peaks,minimum=wave.min(0).tolist(),maximum=wave.max(0).tolist(),
      final=wave[-1].tolist(),count=s['steps_open_at_1e_7_mm'],delta=s['peak_abs_pressure_error_N'],f=s['f123_N'],
      receipt=receipt),s
def build(orig,corr):
    ledger={};app={}
    for v,name,title in [('C','C_L05_13_13','J599 满针  ·  地面 L05  ·  第 13 号动作'),('TE','TE_L09_58_61','TE 满针  ·  地面 L09  ·  第 58 至 61 号动作')]:
        a,r=series(orig,False,name);b,q=series(corr,True,name)
        assert all(r[k]==q[k]for k in ('reference','from_action','cut_before','station','step_start','protocol','unchanged_controller','unchanged_guard'))
        assert all(y['rows']==y['original_prefix_rows']for y in r['samples'].values())
        assert abs(a['start']-b['start'])<1.e-8 and r['source']!=q['source']
        vinfo=read(ad/'验证/L定版/环境比对.json')['models'][v]
        assert b['receipt']['model']==vinfo['model_sha']
        app[v]=dict(pairs=[a,b],title=title,origin=r['step_start'],station=r['station'],controller=q['unchanged_controller'])
        ledger[v]=dict(source=a['receipt'],revised=b['receipt'],station=r['station'],control=q['unchanged_controller'])
        print(v,r['steps'],q['steps'],r['f123_N'],q['f123_N'],q['peak_abs_pressure_error_N'])
    page=ad/'止推对照.html';template=here/'止推.in';txt=template.read_text();assert txt.count('/*PAIRS*/{}')==1
    page.write_text(txt.replace('/*PAIRS*/{}',json.dumps(app,allow_nan=False,ensure_ascii=False,separators=(',',':'))))
    (ad/'验证/L定版/同窗显示.json').write_text(json.dumps(dict(inputs=ledger,display=sha(page),script=sha(Path(__file__)),layout=sha(template)),ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':
    if not __debug__:raise SystemExit('check mode')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('old',type=Path);p.add_argument('new',type=Path)
    args=p.parse_args();build(args.old.resolve(),args.new.resolve())
