"""Compare completed physical strokes at matched depths. No quantity
here can be consumed by control or scoring. Bench values are local dynamic
samples, not static threshold torques, and must not be added to hand loads."""
from 进度 import *
from 封存 import reference_rows
def record(v,t,j,target):
    p,g,o=paths(v,t);d=p/'finish'
    rows=lines(d/'trajectory.csv.forces')
    action=next(z for z in rows if int(z['index'])==j)
    assert int(action['act'])==6
    n=sum(int(z['steps'])for z in rows if 0<=int(z['index'])<j)
    n1=n+int(action['steps'])
    h=reference_rows(v,t,d/'m2_steps.f64',18,n,n1)
    b=reference_rows(v,t,g/'2.f64',22,n,n1)
    assert len(h)==len(b)==n1-n>768
    c=int(np.argmin(np.abs(h[:,16]-target)))
    assert abs(h[c,16]-target)<.00025 and h[c,10]==0 and h[c,13]==128
    u=b[:,8:21:6].sum(1)*.001
    q=np.cumsum(np.r_[0.,u]);torque=(q[768:]-q[:-768])/768
    i=int(torque.argmax())
    return dict(v=v,t=t,action=j,reference=sha(o/'登记.json'),step=n+c+1,
      bodies=hashlib.sha256(memoryview(h)).hexdigest(),timesteps=hashlib.sha256(memoryview(b)).hexdigest(),
      body=h[c,16],thread=h[c,9],shoulder=h[c,10],pairs=int(h[c,13]),seal=h[c,14],
      play=b[c,2],collar_deg=np.degrees(b[c,3]),end=float(action['depth1']),max_stop=h[:,10].max(),
      moment_peak100=torque[i],window_start=n+i+1,peaks=b[:,7:20:6].max(0)[::-1].tolist())
def crossing():
    target=14.6659
    table=[record(v,t,j,target)for v,t,j in [('P55','C_L01',178),('P55','C_L05',193),('P57','C_L13',223)]]
    path=S5/'验证/三维/C_7680.csv'
    a=np.genfromtxt(path,names=True,delimiter=',',encoding='utf-8-sig',usecols=(0,1,5,6,7,11,13,19,46,47,48,49,50,51))
    arr=a[:int(np.flatnonzero(a['shoulder_N']>0.)[0])]
    sample=[]
    for point in (14.639,14.667,14.687,14.721,14.758,14.82,14.95):
        r=arr[int(np.argmin(abs(arr['core_mm']-point)))]
        sample.append({k:float(r[k])for k in a.dtype.names})
    data=dict(target_mm=target,units='mm, deg, N, N m',reader=sha(Path(__file__)),strokes=table,
        nominal_fixture=sha(path),bench=sample,angular_difference_deg=table[1]['collar_deg']-table[2]['collar_deg'],
        same_depth_only=True,scored=False)
    print('recorded',np.round([[q['body'],q['thread'],q['seal'],q['moment_peak100'],q['end']]for q in table],5),
           'angles',data['angular_difference_deg'])
    print('benchmark',np.round([[r['core_mm'],r['input_Nm']]for r in sample],4))
    write(O/'P57/同深度载荷对照.json',data)
if __name__=='__main__':assert __debug__;crossing()
