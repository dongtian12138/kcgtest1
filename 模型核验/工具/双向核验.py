"""Compare loaded M2 contact code with the original J599 R1 isolated model."""
from 检具接口 import *
import csv,math
sys.path.insert(0,str(J))
from j599.lock import detent,D
def dump(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def metrics(name,hz,spd,play,v,w):
    a=v; b=-w
    assert len(a)==len(b) and len(a)%96==0 and min(a.min(),b.min())>=0
    def harmonic(x):
        z=abs(np.fft.rfft(x-x.mean()));return int(1+np.argmax(z[1:]))
    return dict(model=name,hz=hz,deg_s=spd,play_mm=play,n=len(a),
         tighten_mean_Nm=a.mean(),loosen_mean_Nm=b.mean(),tighten_min_Nm=a.min(),tighten_max_Nm=a.max(),
         loosen_min_Nm=b.min(),loosen_max_Nm=b.max(),tighten_p95_p05_Nm=np.ptp(np.quantile(a,[.05,.95])),
         loosen_p95_p05_Nm=np.ptp(np.quantile(b,[.05,.95])),tighten_ripple_rms_Nm=a.std(),loosen_ripple_rms_Nm=b.std(),
         symmetry_max_Nm=abs(a-b[::-1]).max(),tighten_energy_J=a.mean()*2*np.pi,loosen_energy_J=b.mean()*2*np.pi,
         tighten_cycles=harmonic(a),loosen_cycles=harmonic(b),repeat_max_Nm=abs(a-np.roll(a,len(a)//96)).max())
def run():
    DATA.mkdir(parents=True,exist_ok=True);probe,m,source=init()
    rows=[];details=[];ledger={}
    def measure(hz=7680,speed=13.,play=0.,n=9600):
        ph=(np.arange(n)+.5)*2*math.pi/n
        x=np.zeros((n*2,5))
        x[:,0]=np.tile(ph,2)
        x[:,1]=np.repeat(np.deg2rad([speed,-speed]),n)
        x[:,2]=play;x[::97,4]=1
        y=probe(x,hz)
        a,b=y[:n,0],y[n:,0]
        assert not y[:,4].any()
        rec=metrics('L-M2',hz,speed,play,a,b)
        details.append(dict(Hz=hz,rate=speed,play=play,N=n,nforward=int(x[:,4].sum()),max_projection_difference_Nm=y[:,5].max(),
            max_forward_difference_Nm=y[:,6].max(),max_forward_delta_rate_rad_s=y[:,8].max(),
            min_mechanical_input_W=y[:,7].min(),contacts_min=int(y[:,3].min()),contacts_max=int(y[:,3].max())))
        rows.append(rec)
        print(hz,speed,play,n,'mean+/-',round(a.mean(),6),round(-b.mean(),6),'min/max',round(a.min(),6),round(a.max(),6),'mirror err',rec['symmetry_max_Nm'],flush=True)
        assert rec['symmetry_max_Nm']<1e-7 and rec['repeat_max_Nm']<1e-7 and y[:,5].max()<1e-9
        return ph,y
    ph,y=measure()
    ref=detent(ph);j1=ref['forward_Nmm']*.001;j2=ref['reverse_Nmm']*.001
    rows.append(metrics('J599-R1',0,0.,0.,j1,j2))
    assert rows[-1]['symmetry_max_Nm']<1e-7
    dump(DATA/'整周阻矩.csv',[dict(角度deg=round(float(np.degrees(t)),7),M2旋紧Nm=u,M2旋松Nm=-v,R1旋紧Nm=s,R1旋松Nm=-r,接触对数=int(k))
          for t,u,v,s,r,k in zip(ph,y[:len(ph),0],y[len(ph):,0],j1,j2,y[:len(ph),3])])
    for hz,rate,play in [(7680,1.2,0.),(7680,30.,0.),(1920,13.,0.),(15360,13.,0.),(7680,13.,.49),(7680,13.,-.49)]:
        measure(hz,rate,play,1920)
    measure(7680,13.,0.,38400)
    for n in (38400,):
        t=(np.arange(n)+.5)*2*math.pi/n;q=detent(t);rows.append(metrics('J599-R1',0,0.,0.,q['forward_Nmm']*.001,q['reverse_Nmm']*.001))
    slides=[]
    for gap in [-.510,-.501,-.500,-.49,0.,.49,.500,.501,.510]:
        x=probe([[0.,0.,gap,0.,1.],[.02,0.,gap,.5,1.],[.02,0.,gap,-.5,1.]])
        slides.append(dict(游隙位置mm=gap,止推点数=int(x[0,4]),静态维持力N=x[0,1],正滑维持力N=x[1,1],反滑维持力N=x[2,1]))
    assert [i['止推点数']for i in slides]==[16,16,0,0,0,0,0,16,16]
    dump(DATA/'轴向独立检具.csv',slides);dump(DATA/'双向统计.csv',rows)
    ledger=dict(source=source.name,sha256=sha(source),mujoco=mj.__version__,
        final_manifest=sha(L/'定稿/源码.json'),header=sha(M/'physics/coupling.hpp'),
        j599_code=sha(J/'j599/lock.py'),j599_params=D,socket=sha(M/'finish/socket.bin'),te_socket=sha(TE/'model/finish/socket.bin'),
        mass_plug_g=1000*(m.body('instrumented_tool').mass[0]+m.body('ring').mass[0]),backup_travel_mm=m.jnt_range[-2].tolist(),
        measurements=details)
    assert ledger['socket']==ledger['te_socket']
    (DATA/'检具来源.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('reaction agreement',max(r['max_forward_difference_Nm']for r in details))
if __name__=='__main__':run()
