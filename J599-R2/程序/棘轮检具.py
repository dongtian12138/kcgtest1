"""Nonpenetration of the actual assembly and a positive control that deliberately collides."""
from 几何库 import *
from j599.ratchet import lift, depth, wave_bounds
from 棘轮 import wave
L=config['ratchet'];D=root/'验证/机构';D.mkdir(exist_ok=True)
def envelope():
    # Piecewise linear angular functions attain their extrema at breakpoints.
    n=L['count'];b=L['broad_fraction'];p=2*pi/n
    psi=np.unique(np.r_[np.linspace(0,p,1025),p*b])
    corners=np.array([0,p*b])[:,None]
    t=np.r_[corners+0*psi,corners-psi]
    gap=depth(t)-depth(t+psi)+lift(psi)
    assert np.min(gap)>-5.e-13 and np.max(abs(gap.min(0)))<5.e-13
    f=float(L['wave_high']-L['wave_low']-S['ring_free_travel']-L['height']-L['wave_thickness'])
    assert f>0
    U=S['grip'];corner=math.sqrt(U['pocket_key_r']**2+(U['pocket_key_width']/2)**2)
    m={'phase_nodes':len(psi),'pitch_deg':360./n,'height_mm':L['height'],'mating_climb_deg':360./n*b,'unmating_climb_deg':360./n*(1.-b),
       'min_tooth_gap_mm':float(gap.min()),'max_minimum_gap_mm':float(np.max(gap.min(0))),
       'min_wave_travel_to_flat_mm':f,'min_skirt_to_cap_axial_mm':L['cap_start']-S['ring_end']-S['ring_free_travel'],
       'min_radial_key_mm':L['face_ri']-L['key_top'],'min_bore_step_to_fixed_mm':U['pocket_r']-L['face_ro'],
       'min_lug_side_clearance_mm':(U['pocket_key_width']-L['dog_width'])/2,
       'keyway_outer_corner_mm':corner,
       'thrust_limits_mm':[S['nut_inner_flange'][0]-S['collar_z'][1],S['collar_z'][2]-S['nut_inner_flange'][1]]}
    for k,v in m.items():
        if k.startswith('min_')and 'tooth'not in k:assert v>0,k
    assert np.allclose(m['thrust_limits_mm'],[0,S['ring_free_travel']])
    (D/'端齿全周期.json').write_text(json.dumps(m,indent=2))
    print('analytic',m,flush=True)
def probe():
    rows=[]
    def touch(x,y,a,b,pose,penetrate=False):
        tic=time.time()
        c=a.intersect(b);v=sum(abs(s.Volume())for s in c.Solids())
        row=dict(first=x,second=y,pose=pose,mm3=v,positive_control=penetrate)
        rows.append(row)
        print(x,y,pose,'overlap',round(v,10),round(time.time()-tic,2),'s',flush=True)
        (D/'防松件求交.json').write_text(json.dumps(rows,indent=2))
        assert v>1e-4 if penetrate else v<1.e-6,row
    core=load('P26_housing');fix=load('P26_fixed');rot=load('P26_moving');nut=load('P26_coupling_ring');spring=load('P26_wave')
    touch('housing','fixed',core,fix,'fixed')
    touch('housing','rotor',core,rot,'start')
    touch('housing','spring',core,spring,'start')
    for j,(phase,travel) in enumerate([(0,0),(.395,.52),(.79,1.),(.925,.2)]):
        a=phase*360./L['count'];dy=float(lift(a*pi/180))
        m=rotation(rot,-a).translate((0,0,-dy))
        c=rotation(nut,-a).translate((0,0,travel))
        w=wave(a*pi/180,travel) if j else spring
        pose=f'phase={phase}, travel={travel}mm'
        touch('moving','nut',m,c,pose)
        touch('fixed','nut',fix,c,pose)
        if j==2:
            touch('housing','moving',core,m,pose)
            touch('housing','spring',core,w,pose)
            touch('spring','nut',w,c,pose)
            touch('moving','spring',m,w,pose)
        # At exact coincidence the common flanks are identical open sets. Use
        # an axial release of 2 microns, then a forced 20 micron interference.
        touch('moving','fixed',m.translate((0,0,-.002)),fix,pose+';release=0.002')
        if j in (1,2):touch('moving','fixed',m.translate((0,0,.020)),fix,pose+';forced=0.020',True)
    print('checks',len(rows))
if __name__=='__main__':envelope();probe()
