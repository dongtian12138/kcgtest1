"""Independent sampled diagnostics. No trajectory-resolved forces are fed to
the controller. Group normal load and axial signed force stay separate."""
from 公用 import *
import numpy as np
from 进度 import raw,lines
def bench(v='P02'):
    import pandas as pd
    p=package(v)/'验证/插芯/C_插芯.csv'
    a=pd.read_csv(p)
    xyz={}
    for k,entry in [('first_spring',a[a.pin_N>0].iloc[0]),('max_spring',a.loc[a.pin_N.idxmax()]),
              ('first_128',a[a.pairs==128].iloc[0]),('first_seal',a[a.seal_N>0].iloc[0]),
              ('first_shield',a[a.shield_N>0].iloc[0]),('nominal',a.iloc[int((a.D_mm-15.0114).abs().argmin())])]:
        xyz[k]=entry.to_dict()
    data=dict(model=sha(published(v)/'model_provenance.json'),method=sha(Path(__file__)),input=sha(p),
              arm='none',speed_mm_s=1.,fixed_coaxial=True,positions=xyz,source=model_tag(v))
    write(O/('五版插芯曲线.json' if fifth(v)else'插芯曲线.json'),data)
    print([(k,round(v['D_mm'],5),round(v['total_N'],2))for k,v in xyz.items()])
    return data
def compute(v,t,save=False):
    p,g,o=paths(v,t)
    f=p/'finish'
    pieces=['t','index','act','item_x','item_y','item_z','item_tx','item_ty','nut_z','spin','play',
       'filter_x','filter_y','filter_z','filter_angle','guide_normal','thread_normal','stop_normal',
       'clip_fz','bore_fz','seal_fz','band_fz','clip_normal','bore_normal','pairs','clip_positions']
    data=lines(f/'trajectory.csv')
    if not data:return
    x={k:np.array([float(r[k])for r in data])for k in pieces}
    d=-x['item_z']
    y=raw(f/'m2_steps.f64',18)
    entries={}
    for name,mask in [('tooth',y[:,9]>0),('first_pin',y[:,13]>0),('all_pins',y[:,13]==128),('seat',y[:,10]>0)]:
        where=np.flatnonzero(mask)
        if len(where):
            z=int(where[0]);entries[name]=dict(step=z,body_mm=float(y[z,16]),thread_N=float(y[z,9]),seat_N=float(y[z,10]),groups=int(y[z,13]))
    def subset(use):
        def maximum(key):
            idx=np.where(use)[0];j=idx[int(np.argmax(abs(x[key][use])))]
            return [float(x[key][j]),float(d[j]),float(x['t'][j]),int(x['index'][j])]
        return dict(pts=int(use.sum()),min_d=float(min(d[use])),max_d=float(max(d[use])),
             max_signed={k:maximum(k)for k in ('clip_fz','bore_fz','seal_fz','band_fz','thread_normal','guide_normal','filter_angle')},
             max_abs_bore=float(abs(x['bore_fz'][use]).max()),max_hypot_mm=float(np.hypot(x['item_x'][use],x['item_y'][use]).max()),
             max_tilt_deg=float(np.rad2deg(np.hypot(x['item_tx'][use],x['item_ty'][use])).max()),
             max_mesh_pairs=int(x['pairs'][use].max()),max_clip_positions=int(x['clip_positions'][use].max()))
    series=[]
    for j in sorted(set(x['index'].astype(int))):
        use=x['index']==j
        if not use.any()or x['act'][use][0]not in (6,5):continue
        a=subset(use);a['action']=int(j)
        series.append(a)
    for a in series[-6:]:
        print('j',a['action'],'D',round(a['min_d'],3),round(a['max_d'],3),'clip,bore,seal,band Z',*[round(a['max_signed'][k][0],1) for k in ['clip_fz','bore_fz','seal_fz','band_fz']],
              'cover',a['max_clip_positions'],'tilt',round(a['max_tilt_deg'],3))
    print(entries)
    if save:
        manifest=read(p/'manifest.json')
        assert sha(f/'trajectory.csv')==manifest['finish/trajectory.csv']
        assert sha(f/'m2_steps.f64')==manifest['finish/m2_steps.f64']
        write(o/'插合力.json',dict(version=v,case=t,source=sha(p/'manifest.json'),reader=sha(Path(__file__)),
             sampled_channels=pieces,records=series,firsts=entries,threaded_steps=len(y),
             coverage=int(y[:,13].max()),range_log=(g/'range.csv').stat().st_size if(g/'range.csv').exists()else 0,
             scope='CSV extrema at retained rows, signed axis components in socket frame, depths in mm, times in s, torques in N mm. Separate dense first events and pin group coverage. Not a controller input.'))
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)==1:bench()
    else:compute(sys.argv[1],sys.argv[2],'save'in sys.argv)
