"""Separate physical hold, raw permission and hits anywhere in an
ungraded pilot. Never modify saved results, model or acceptance logic.
"""
from 进度 import raw, np
from 接触扇区 import get

def audit(v,folder,y,out):
    assert out.get('score',out.get('scored')) is False
    terminal=bool(out.get('held3',out.get('clear3')))
    n=int(out.get('steps',out.get('count')))
    assert len(y)==n and n>0 and y.shape[1]==22
    flange=y[:,[21,15,9]]
    assert np.isfinite(flange).all() and (flange>=0).all()
    steps=np.flatnonzero((flange>0.).any(1))
    assert len(steps)==out.get('fixture',out.get('fixture_steps'))
    wire_size=(folder/'cable_hand.f64').stat().st_size
    assert wire_size%320==0
    hits=folder/'digits.f32.fixture'
    assert hits.stat().st_size%(18*8)==0
    records=raw(hits,18)
    assert bool(len(records))==bool(len(steps))
    plug=y[:,[19,13,7]].max(0)
    peak=plug.copy();max_fx=np.zeros(3)
    if len(steps):
        # Assemble all simultaneous vectors on *each finger*, not
        # magnitudes of independent peaks or different contact sites.
        times=records[:,0].astype(int);fingers=2-records[:,3].astype(int)
        assert (fingers>=0).all() and (fingers<3).all() and np.array_equal(np.unique(times),steps)
        assert abs(y[times,0]-records[:,1]).max()<1.e-8
        indices=np.searchsorted(steps,times)
        normal=np.zeros((len(steps),3));vectors=np.zeros((len(steps),3,3))
        np.add.at(normal,(indices,fingers),records[:,4])
        np.add.at(vectors,(indices,fingers),records[:,15:18])
        assert np.allclose(flange[steps],normal,rtol=1.e-10,atol=1.e-9)
        contact=get(v,folder/'digits.f32',24,4)[steps,15:24].reshape(-1,3,3)[:,::-1].astype(float)
        assert np.max(abs(np.linalg.norm(contact,axis=2)-y[steps][:,[19,13,7]]))<2.e-5
        max_fx=np.linalg.norm(vectors,axis=2).max(0)
        good=np.ones(n,dtype=bool);good[steps]=False
        peak=np.maximum(np.linalg.norm(vectors+contact,axis=2).max(0),y[good][:,[19,13,7]].max(0,initial=0.))
    reasons=[]
    if len(steps):reasons.append('法兰干涉')
    if wire_size:reasons.append('手碰线束')
    flags=[int(r['event'])for r in out['alerts'] if int(r['event'])>0]
    return dict(physical_hold3=terminal,fixture_steps=len(steps),wire_rows=wire_size//320,
        fixture_first_tick=None if not len(steps) else int(steps[0])+1,fixture_max_N=max_fx.tolist(),
        fixture_normal_N=flange.max(0).tolist(),segment_plug_peak_N=plug.tolist(),
        segment_plug_fixture_peak_N=peak.tolist(),veto='、'.join(reasons),alerts_count=len(flags),
        unobstructed=terminal and not reasons)
