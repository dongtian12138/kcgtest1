"""Check the deployed coordinate conversion, never issue motion or assign a grade.
Read fixed observations to compare old and new steering entries. Compare the
mechanical implementation, native grader and exact registered control patch."""
from 进度 import *
from 轴系短段 import revised
from 控制身份 import registered
from 交接轴系 import compensate
from scipy.spatial.transform import Rotation
import difflib
def audit(v,parent,measured):
    lock=spec(v);base=spec(parent);earlier=spec(measured)
    assert (lock['promoted']['parent'],lock['mode'])==(parent,'axis_transport')
    proof=read(O/v/('相对'+parent+'.json'))
    assert proof['before']==registered(parent) and proof['after']==registered(v) and proof['before']!=proof['after']
    key='finish/cable_view.py';h=lock['assembly'][key]
    assert set(proof['diff'])=={key,'finish/overlap.o'}
    assert set(proof['matching_sections'])=={'.text','.nv_fatbin'}
    assert lock['settings']==base['settings']and lock['pressure_solver']['assembled']==base['pressure_solver']['assembled']
    assert lock['baseline']==base['baseline'] and lock['bench']==base['bench']
    cfg=lock['promoted']['frame'];assert cfg['applied']==h
    assert cfg['original']==base['assembly'][key]==earlier['assembly'][key]
    assert cfg['header']==sha(O/parent/'轴系自检.json')
    assert read(O/parent/'轴系自检.json')['firmware_proposed']==h
    old=(cmodel(parent)/key).read_text();new=(cmodel(v)/key).read_text()
    assert new==revised(old)
    part=new[new.index('def compensate('):new.index('def capture(')]
    assert not any(k in part for k in ['case','trial.','C_L','C_H','orbit','condition','shell','state.npz','poses.npy'])
    deltas=O/v/('相对'+parent+'交接.diff')
    deltas.write_text(''.join(('\n' if line==' \n' else line) for line in difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=parent+'/'+key,tofile=v+'/'+key,n=3)))
    m=cmodel(v)
    sys.path[:0]=[str(m/'finish'),str(m)]
    import cable_view
    assert Path(cable_view.__file__).resolve()==m/key and sha(Path(cable_view.__file__))==h
    checks=read(O/measured/'交接轴系核对.json')
    rows={}
    for r in checks['cases']:
        t=r['t'];p,g,o=paths(measured,t)
        files=['start/packets.npz','pickup/prefix.json','finish/cable_image.npz','finish/request.json']
        hashes={k:sha(p/k) for k in files}
        if (p/'manifest.json').exists():
            raw=read(p/'manifest.json')
            assert all(raw[k]==hashes[k]for k in hashes)
        with np.load(p/'finish/cable_image.npz')as f:packet={k:f[k]for k in f.files}
        prev=read(p/'finish/request.json')['corridor'];proposed=cable_view.steering_for(packet,p/'start')
        assert {k:x for k,x in prev.items() if k!='parameters'}=={k:x for k,x in proposed.items() if k!='parameters'}
        before=np.asarray(prev['parameters']);after=np.asarray(proposed['parameters'])
        assert np.array_equal(before[:6],after[:6])and np.array_equal(before[8:],after[8:])
        with np.load(p/'start/packets.npz')as f:last=f['samples'][-1]
        assert np.array_equal(-last[6:8],before[6:8])and np.array_equal(after[6:8],compensate(last))
        rotation=Rotation.from_euler('XYZ',last[6:9])*Rotation.from_euler('XYZ',np.r_[after[6:8],0.])
        assert np.linalg.norm(rotation.apply([0.,0.,1.])-[0.,0.,1.])<4.e-15
        rec=dict(input=hashes,delivered_deg=r['measure_deg'],old_deg=np.degrees(before[6:8]).tolist(),
                 applied_deg=np.degrees(after[6:8]).tolist(),unchanged_inputs=len(after)-2)
        # Pilot was bounded on the prior parent's assembly. Its only
        # substituted values are checked against this fresh Python module.
        for f in sorted((O/parent/'轴系短段/axes').glob(t+'_0_*.json')):
            if '-'in f.stem:continue
            doc=read(f);assert doc['policy']['control']==h and not doc['from_tray']and not doc['scored']
            assert np.array_equal(after,doc['policy']['steering'])
            rec['ungraded']=sha(f)
        rows[t]=rec
    write(O/v/'交接输入核对.json',dict(program=lock['root'],parent_program=base['root'],source=sha(Path(__file__)),
        observed_inputs=measured,reference=sha(O/measured/'交接轴系核对.json'),identity=registered(v),component=key,sha=h,
        origin=sha(O/v/'定版.json'),diff=sha(deltas),compare=sha(O/v/('相对'+parent+'.json')),
        assessed=False,none_of_these_are_starts=True,cases=rows))
    print(v,h,len(rows),'archived inputs checked',sum('ungraded'in a for a in rows.values()),'short starts linked')
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
