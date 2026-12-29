"""Read-only release checks. Standard library for files, NumPy + g++ for --motion."""
import csv,json,math,struct,zipfile,sys
from pathlib import Path
src=Path(__file__).resolve().parent;root=src.parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def check(condition,msg):
    if not condition:raise ValueError(msg)
def files():
    spec=read(src/'spec.json');n=spec['contact']['count'];s=spec['shell']
    check(spec['identity']['plug_contacts_installed']==0 and spec['contact']['engaged_pairs']==0,'plug contact state')
    check(s['rear_teeth']==44 and s['grip']['sectors']==8 and s['grip']['n_per_sector']==15,'external surface counts')
    check(spec['thread']['starts']==3 and abs(3*spec['thread']['pitch']-7.62)<1e-9,'lead')
    check(abs(s['flange_end']-s['flange_thickness']-19.98)<1e-9,'flange datum')
    a=read(src/'parts.json');extra=read(src/'备选/插孔.json')
    check(not any(p['name'] in ('P26_pin','P26_pawls','P26_crown_1','S20_leaf')for p in a),'wrong assembly membership')
    pins=read(src/'备选/插针.json')
    c=[p for p in a+extra if p['name']not in ('P26_lip','P26_seal_support')]+pins
    idx={p['name']:p for p in c}
    check(len(idx)==29 and len(idx['P26_pin']['xyz'])==128 and len(idx['S20_leaf']['xyz'])==128 and idx['S20_leaf']['count']==2,'C: complete pair set')
    check('P26_lip_full'in idx and 'P26_lip'not in idx,'C pressed lip')
    mass=read(src/'mass.json')['cad']
    check(abs(mass['plug_total_full']['mass_g']-mass['pins']['mass_g']-mass['plug_total']['mass_g'])<1.e-8,'C mass')
    xy=list(csv.DictReader((src/'contacts.csv').open(encoding='utf-8-sig')))
    check(n==128 and len(xy)==128 and {int(z['id'])for z in xy}==set(range(1,129)),'array identification')
    for ob in a+extra+pins:
        check((src/ob['file']).exists(),'part file '+ob['name'])
        if len(ob['xyz'])==128:
            for i,v in enumerate(ob['xyz']):
                check(math.dist(v,(float(xy[i]['socket_x_mm']),float(xy[i]['socket_y_mm']),0.))<1e-7,'instance position')
    count=lambda arr:sum(len(p['xyz'])*p['count']for p in arr)
    check(count(a)==441 and count(a+extra)==953 and count(c)==1081,'solid counts')
    for tag,N in [('',441),('_socket_metal',953),('_full',1081)]:
        base='J599_pair'+tag
        full=tag=='_full'
        recs=read(root/'验证/几何'/('满针总图回读.json' if full else'总图回读.json'))[base]
        colored=read(root/'验证/几何'/('FreeCAD着色'+tag+'.json'))
        check(recs['valid'] and recs['solids']==N and colored['solids']==N and colored['poses_valid'],'readback report')
        f=src/'CAD'/(base+'.step')
        with f.open('rb')as fp:
            check(b'ISO-10303-21' in fp.read(50),'STEP header')
            fp.seek(-150,2);check(b'END-ISO-10303-21;'in fp.read(),'STEP end')
        with zipfile.ZipFile(src/'CAD'/(base+'.FCStd'))as z:
            check(z.testzip() is None,'FreeCAD CRC')
            xml=z.read('Document.xml')
            check((b'P26_pin'in xml)==full and (b'S20_hood'in xml)==bool(tag),'part names')
        g=src/'交换'/(base+'.glb')
        with g.open('rb')as stream:
            magic,version,size,b,t=struct.unpack('<4s4I',stream.read(20))
            check((magic,version,size,t)==(b'glTF',2,g.stat().st_size,0x4e4f534a),'GLB header')
            j=json.loads(stream.read(b))
            part=[x['extras']['geometry']for x in j['nodes']if 'mesh'in x]
            check(part.count('P26_pin')==(128 if full else 0)and part.count('P26_lip_full')==(128 if full else 0)and part.count('S20_leaf')==(128 if tag else 0),'GLB terminals')
        print(base, N,'solids · STEP, FCStd, GLB')
    with zipfile.ZipFile(src/'表面/J599_contact.npz')as f:check(f.testzip()is None,'collision archive')
    print(spec['version'],n,'positions · nominal thread lead',spec['thread']['lead'],'mm')
def motion():
    import numpy as np
    from j599.dynamics import Setup,run,experiment,Rig,G,S
    from j599.grip import profiles
    from j599.ratchet import depth,lift
    phi,s,r,k=profiles()
    j=int(np.argmin(abs(s-11.5)))
    check(np.count_nonzero((k[j]==3)&(np.roll(k[j],1)!=3))==8,'slots')
    check(np.count_nonzero((k[j]==2)&(np.roll(k[j],1)!=2))==120,'flutes')
    check(G.backlash>0 and min(G.first(a) for a in phi[::30])<7.85<max(G.first(a) for a in phi[::30]),'phase dependence')
    psi=np.linspace(0,2*math.pi/68,67)
    check((depth(phi[:,None])-depth(phi[:,None]+psi)+lift(psi)).min()>-1.e-10,'face gap')
    time,p=experiment(3.)
    for code in "ABC":
        cfg=Setup.for_build(code)
        y=run(p,cfg,substeps=128)
        hold=(y.t>=3.365)&(y.t<3.60)
        check(y.D.max()>=S['shoulder'] and y.D[-1]<=0,'cycle endpoints')
        check(max(abs(y.drive[hold]))<1.e-8 and y.normal_seat[hold].min()>0,'released hold')
        check(y.pin_pairs[hold].min()==(128 if code=='C'else 0) and y.pin_pairs[-1]==0,'pin engagement')
        if code=='C':
            check(y.pin_axial.max()>40 and y.pin_axial.min()<-29 and y.pin_normal.max()>120,'loaded clips')
        else: check(np.max(abs(y.pin_axial))+np.max(abs(y.pin_normal))==0,'force in an empty terminal')
        z=Rig(cfg,substeps=128)
        a=z.advance(p[:1001]);b=z.advance(p[1000:2001])
        check(np.allclose(y.theta[:2000],np.r_[a.theta,b.theta],atol=1.e-10,rtol=0.),'state continuity')
        print(code,'reached shoulder, held, separated; D_max %.5f mm, T_end %.3f s'%(y.D.max(),y.t[-1]))
if __name__=='__main__':
    files()
    if '--motion'in sys.argv:motion()
    print('PASS')
