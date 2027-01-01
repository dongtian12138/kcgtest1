"""Read the user's source hand specification. Compare operating-force
scales to synchronous simulated resultants, not an undocumented hard clip.
This secondary analysis does not execute, constrain or grade a rollout."""
from 进度 import *
from 封存 import sample
import zipfile,io,re,xml.etree.ElementTree as XML

def source():
    package=L.parent/'K双环境_实手传动与指根全桥/原始资料/KCG_HandKit_Ubuntu2404.zip'
    member='HandKit/sources/references/R5_manual.docx'
    with zipfile.ZipFile(package)as f:data=f.read(member)
    doc=XML.fromstring(zipfile.ZipFile(io.BytesIO(data)).read('word/document.xml'))
    pars=[''.join(k.text or '' for k in p.findall('.//{*}t')) for p in doc.findall('.//{*}p')]
    i,=[i for i,s in enumerate(pars) if '手指指尖最大操作力'in s]
    n=float(re.search(r'([0-9.]+)\s*N',pars[i]).group(1))
    assert n==15 and hashlib.sha256(data).hexdigest()=='7d0c4e7fc2bd5cb798f8c7f1a0e37ca1ca1b393b71ba828c630adb872f3a52ef'
    return dict(member=member,digest=hashlib.sha256(data).hexdigest(),paragraph_zero=i,nominal_N=n,kind='fingertip_operating_force')

def longest(a,hz):
    edges=np.flatnonzero(np.diff(a.astype('i1'),prepend=0,append=0))
    if not len(edges):return 0.
    return float(max(edges[1::2]-edges[::2])/hz)

def measure(v,t):
    m=source();p,g,o=paths(v,t)
    z=read(o/'整程.json');b=read(o/'指力口径.json')
    h=read(g/'summary.json');assert z['record']==sha(p/'result.json')==h['evidence_sha']
    radius=read(S5/'模型/spec.json')['shell']['ring_out']*.001
    assert radius==.024 and spec(v)['model']=='S5-C'
    stats=[]
    for j,(label,hz)in enumerate([('transfer',1920),('entry',1920),('finish',7680)]):
        a=sample(v,t,'监测/'+str(j)+'.f64',22)
        expected=h['stages'][label]
        assert len(a)==expected['steps']and hashlib.sha256(a).hexdigest()==expected['file_sha256']
        assert np.max(np.abs(a[:,1]*hz-1.))<1e-8
        rows=[]
        for finger in range(3):
            x=np.ascontiguousarray(a[:,19-6*finger]);assert np.all(x>=0.)
            acc=np.cumsum(np.r_[0.,x])
            mv=(acc[hz:]-acc[:-hz])/hz
            peak=int(np.argmax(mv));mask=x>m['nominal_N']
            rows.append(dict(id=finger+1,peak_N=float(x.max()),over_s=float(mask.sum()/hz),longest_over_s=longest(mask,hz),
                 duration_over30_s=float((x>30).sum()/hz),max_mean_one_s_N=float(mv[peak]),from_s=float(a[peak,0])))
        stats.append(dict(name=label,dt=1./hz,n=len(a),resultants=rows))
        del a
    assert sum(i['n']for i in stats)==b['physical_steps']
    over=[sum(i['resultants'][j]['over_s']for i in stats)for j in range(3)]
    assert np.allclose([max(i['resultants'][j]['peak_N']for i in stats)for j in range(3)],b['maximum_N']['resultant'],rtol=0.,atol=1.e-6)
    assert np.allclose([1000*sum(i['resultants'][j]['duration_over30_s']for i in stats)for j in range(3)],z['over30_ms'],atol=.01)
    sync=read(o/'同步力矩与力峰.json')
    assert sync['source']==sha(o/'整程.json')
    mt=sync['torque_max_100']['total_Nm']
    brief=dict(v=v,t=t,source=m,physics=sha(o/'整程.json'),data=sha(o/'指力口径.json'),script=sha(Path(__file__)),
         scored=False,order='F1 F2 F3',nominal_cut_N=m['nominal_N'],over_s=over,stages=stats,
         actual_window_Nm=mt,max_contact_radius_m=radius,
         ideal_single_point_per_finger_N=mt/(3.*radius),ideal_3x15_tangential_Nm=3.*m['nominal_N']*radius,
         assumes_three_single_points_no_couples=True,hardware_qualification=False)
    write(o/'操作力量级.json',brief)
    print(v,t,'over_s',np.round(over,2),'max1s',np.round([i['max_mean_one_s_N']for i in rows],2),'100ms torque',round(mt,3),'ideal',round(brief['ideal_single_point_per_finger_N'],2))
if __name__=='__main__':
    assert __debug__
    for s in sys.argv[1:]:measure(*s.split('/'))
