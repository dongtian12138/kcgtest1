"""Standalone numerical viewer. All force curves derive from the API tables.
The contact section is a saved full-stroke state, never warped to a slider.
"""
from 生成接触 import *
from 增量审核 import overview
def rounded(a,n=6):return np.round(np.asarray(a,dtype=float),n).tolist()
def case(v):
    law=Contact.open(v);z=law.D
    vals=[]
    for j,m in enumerate(z):
        if m<14.54:continue
        f=law.branch(z[:j+1],m)
        vals.append(dict(j=j,force=rounded(f*n),work=round(law.cycle(m)*n,7)))
    sec=next(q for q in json.loads((data/'胶唇反力分解.json').read_text()) if q['tag']==v)
    shape=np.loadtxt(data/('唇口形变_'+v+'.csv'),delimiter=',',skiprows=1)
    pressure=np.loadtxt(data/('唇口压力_'+v+'.csv'),delimiter=',',skiprows=1)
    D=sec['D_mm']
    ss=dict(section=rounded(np.c_[shape[:,2],D-shape[:,3]]),points=rounded(np.c_[pressure[:,0],D-pressure[:,1],n*pressure[:,6]]),
        force=rounded([sec['aggregate_axial_minus_N'],sec['aggregate_axial_plus_N'],sec['aggregate_axial_N']]),D=D)
    hold={};trained={}
    for q in rows(v)[0]:
        j=q['index']
        if q['role']=='leave_out':
            hold[j]=rounded(q['return_path'][:,1]*n)
        else:trained[j]=q['role']
    controls={};fine={}
    for r,a in overview(v)[1]:
        if r['mesh']!=10 or r['stride'] not in (5,.5):continue
        j=int(np.argmin(abs(a[-1,0]-z)))
        (controls if r['stride']==5 else fine)[j]=rounded(np.c_[a[:,0],a[:,2]*n],8)
    rounded_case=None
    f=root/'反肩圆角/尖角与圆角.csv'
    if v=='empty'and f.is_file():
        a=np.loadtxt(f,skiprows=1,delimiter=',')
        assert np.max(abs(a[:,0]-z))<1.e-8
        cp=root/'反肩圆角'
        meta=json.loads((cp/'反力复审.json').read_text())
        D=meta['rounded']['min_return_depth_mm']
        shape=np.loadtxt(cp/'最低点形变.csv',skiprows=1,delimiter=',')
        pr=np.loadtxt(cp/'最低点接触.csv',skiprows=1,delimiter=',')
        split=meta['peak_decomposition_N']
        snap=dict(section=rounded(np.c_[shape[:,2],D-shape[:,3]]),
                  points=rounded(np.c_[pr[:,0],D-pr[:,1],n*pr[:,6]]),
                  force=rounded([split[k]for k in ('negative','positive','signed')]),D=D)
        rounded_case=dict(up=rounded(a[:,1]),down=rounded(a[:,3]),work=round(float(trapz(a[:,1]-a[:,3],a[:,0])),6),
                   at_old=meta['rounded']['at_old_min_depth_N'],snapshot=snap)
    return dict(rounded_control=rounded_case,D=rounded(z,9),L=rounded(law.L*n),trials=vals,hold=hold,train=trained,coarse=controls,finer=fine,snapshot=ss)
def write_html():
    h=(Path(__file__).with_name('检视模板.html')).read_text()
    part=json.dumps({k:case(k)for k in ('empty','socket')},ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (root/'局部换向检具.html').write_text(h.replace('__MODEL_DATA__',part))
if __name__=='__main__':write_html()
