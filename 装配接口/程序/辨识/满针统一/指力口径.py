"""Three distinct full-resolution force peaks, read-only.
The plug and coupling are included. Flange interaction has a separate
ledger and veto. Printed digits follow the physical F1–F3 mapping.
"""
from 进度 import *
def report(v,t):
    p,g,o=paths(v,t);z=read(o/'整程.json')
    doc=read(g/'summary.json')
    assert sha(p/'result.json')==doc['evidence_sha']==z['record']
    assert doc['measured_steps']==z['steps']and doc['outcome']==z['original']
    assert read(o/'指力.json')['frame']=='F1 F2 F3'
    stages=['transfer','entry','finish']
    fields={'resultant':'resultant_N','normal':'plug_normal_N','point':'one_contact_N','flange':'flange_normal_N'}
    stat=O/v/'记录'/t
    peaks={};which={};blocks={}
    index=D/v/'存储'/t/'清单.json'
    archived=read(index)if index.exists()else{}
    for i,b in enumerate(stages):
        a=doc['stages'][b];k=str(i)+'.f64';f=g/k
        if f.exists():
            digest=sha(f)
            direct=raw(f,22)
            assert len(direct)==a['steps']
            for field,d in fields.items():
                off={'resultant':7,'normal':4,'point':6,'flange':9}[field]
                assert np.array_equal(direct[:,off:off+13:6].max(0),a['detail'][d]['max'])
        else:digest=archived['监测/'+k]['sha']
        assert digest==a['file_sha256']
        blocks[b]=dict(digest=digest,steps=a['steps'],rate_Hz=a['Hz'],normal_time_s=a['times_s'][::-1])
    for k,field in fields.items():
        rows=np.asarray([doc['stages'][b]['detail'][field]['max'][::-1]for b in stages])
        peaks[k]=rows.max(0).tolist()
        which[k]=[stages[i]for i in rows.argmax(0)]
    assert np.allclose(doc['maxima_N'][::-1],peaks['normal'],rtol=0,atol=1e-8)
    assert np.all(np.array(peaks['normal'])>=np.array(peaks['point'])-1e-8)
    if not z['fixture_count']:
        assert not any(peaks['flange']) and np.allclose(z['peak'],peaks['resultant'],atol=1e-5,rtol=1e-6)
    body=sha(cmodel(v)/'physics/digit_meter.hpp')
    write(stat/'指力口径.json',dict(source=sha(Path(__file__)),summary=sha(g/'summary.json'),evidence=sha(stat/'整程.json'),
        meter=body,order=['F1','F2','F3'],native_ids=[2,1,0],physical_steps=z['steps'],channels=blocks,
        maximum_N=peaks,phase=which,notes='Independent per-finger peaks. Normal sums and individual points are on the plug and its coupling. Resultants use the vector sum. Flange loads are kept separate. No pressure or force-sensor calibration is implied.'))
    print(v,t,*[np.round(peaks[k],2)for k in ('resultant','normal','point')])
if __name__=='__main__':
    assert __debug__
    if len(sys.argv)>1:report(*sys.argv[1:])
    else:
        for f in sorted(O.glob('P*/记录/C_L*/整程.json')):
            report(f.parents[2].name,f.parent.name)
