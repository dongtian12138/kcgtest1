"""Read the 3D releases and run the passive bench without the complete robot environment."""
from pathlib import Path
import json,struct,zipfile,sys
p=Path(__file__).resolve().parent
def read(x):return json.loads((p/x).read_text())
def check():
    bodies=read('parts.json');info=read('spec.json')
    assert len(bodies)==28 and sum(r['count']*len(r['xyz'])for r in bodies)==1082
    M={r['name']:r for r in bodies}
    for k in ['P26_pin','P26_lip_full','S20_sleeve','S20_hood','S20_leaf']:
        assert len(M[k]['xyz'])==128 and M[k]['xyz']==M['P26_pin']['xyz']
    assert M['P26_blades']['count']==3 and M['S20_leaf']['count']==2
    assert read('../验证/几何/STEP轮廓直接对比.json')['max_mm']<.0001
    for k,r in read('../验证/几何/总图回读.json').items():
        with (p/'CAD'/(k+'.step')).open('rb')as fp:
            assert b'ISO-10303-21;'in fp.read(30)
            fp.seek(-100,2)
            assert b'END-ISO-10303-21;'in fp.read()
        assert r['valid'] and abs(r['rel_error'])<1.e-6
    with zipfile.ZipFile(p/'CAD/M3_pair.FCStd')as z:
        assert not z.testzip()
        xml=z.read('Document.xml')
        assert all(k.encode()in xml for k in M)
    with (p/'交换/M3_pair.glb').open('rb')as f:
        magic,ver,size,n,b=struct.unpack('<4s4I',f.read(20))
        assert magic==b'glTF'and ver==2 and size==(p/'交换/M3_pair.glb').stat().st_size
        a=json.loads(f.read(n));ids=[q['extras']['geometry']for q in a['nodes']if'mesh'in q]
        assert set(ids)==set(M)and ids.count('P26_pin')==128 and len(ids)==917
    with zipfile.ZipFile(p/'表面/M3_contact.npz')as z:assert not z.testzip()
    print(info['version'],'STEP / FCStd / GLB / surfaces · 1082 solids · 128 pairs')
def motion():
    import numpy as np
    from te38999.dynamics import Setup,experiment,run,Rig,G
    from te38999.detent import state
    dot=state(np.linspace(0.,2*np.pi,721))
    assert min(dot['lift_1_mm'])>0. and min(dot['positive_limit_Nmm'])>0.
    assert min(G.first(z)for z in np.linspace(0,2,47))<7.85<max(G.first(z)for z in np.linspace(0,2,47))
    t,u=experiment(3.);v=run(u,substeps=128);keep=(v.t>3.365)&(v.t<3.6)
    assert v.normal_seat[keep].min()>0 and abs(v.drive[keep]).max()==0 and v.pin_pairs[keep].min()==128
    assert v.D[-1]<=0. and v.D[-1]-v.setback[-1]<=0 and v.pin_pairs[-1]==0
    z=Rig(substeps=128);z.advance(u[:2901]);s=z.advance(u[2900:3501])
    assert np.allclose(s.theta,v.theta[2900:3500],rtol=0,atol=1.e-11)
    print('Zero drive / positive hold / 128 pairs / full exit checked',round(v.t[-1],3))
if __name__=='__main__':
    check()
    if '--motion'in sys.argv:motion()
    print('PASS')
