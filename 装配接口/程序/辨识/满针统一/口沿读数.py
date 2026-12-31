"""Read-only measurement feasibility. Recover the 60-packet rim window
only when its mean, spread and bridge signals match the controller ledger.
An angle estimate below is a diagnostic and never a control input."""
from 进度 import *
def detect(pre):
    s=raw(Path(str(pre)+'.sensing'),14);b=raw(Path(str(pre)+'.allocation'),24)
    m=min(len(s),len(b));s,b=s[:m],b[:m];assert np.array_equal(s[:,0],b[:,0])
    views=lines(Path(str(pre)+'.datum'))
    nrm=np.array([[np.sqrt(.75),-.5],[-np.sqrt(.75),-.5],[0.,1.]])
    records=[]
    for line in views:
        idx=int(line['index']);k=int(line['n'])
        if k!=60 or not int(line['success']):continue
        where=s[:,1]==idx
        if sum(where)<60:continue
        w=s[where];a=b[where];q=w[:,6:9];bend=a[:,7:10]
        flex=137.5*np.maximum(0.,bend)/(162.8*1000.*np.array([.000858086,.000860927,.000858085])*np.array([1840.58246,1062.66549,1840.53945]))
        ht=[19.82,19.26,18.85,18.51,18.23,17.98,17.77,17.58,17.44,17.30,17.17]
        h=np.interp((q+[0.,.0982,0.]-flex-.659)*1000.,np.arange(11),ht)
        samples=np.c_[h.mean(1)+w[:,4],np.ptp(h,axis=1),bend.min(1)]
        target=np.array([float(line[p]) for p in ('observed','spread_mm','minB_Nm')])
        c=np.cumsum(np.vstack([np.zeros(3),samples]),axis=0)
        dist=np.abs((c[k:]-c[:-k])/k-target).max(1)
        j=int(dist.argmin())
        if dist[j]>1e-7:continue
        ang=np.radians(w[j:j+k,10].mean());u=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
        means=h[j:j+k].mean(0)
        grad=(2./3.)*u@nrm.T@(means-means.mean())/23.6
        tilt=np.degrees(np.array([grad[1],-grad[0]]))
        records.append(dict(j=idx,start=int(w[j,0]),end=int(w[j+k-1,0]),spread=target[1],line_avg=means.tolist(),tilt_model=tilt.tolist(),
                 loaded=float(w[j:j+k,2].mean()),phase=float(w[j:j+k,10].mean()),bound=float(dist[j])))
    return records
def compare(pre):
    recs=detect(pre)
    # CSV trajectory is sampled. Use the whole rim action to associate
    # trial age with physical time, never as the source of q or flexion.
    x=lines(pre)
    groups={r['j']:[]for r in recs}
    for r in x:
        j=int(r['index'])
        if j in groups:groups[j].append(r)
    marks=lines(Path(str(pre)+'.datum'))
    for r in recs:
        y=groups[r['j']]
        if len(y)<2:continue
        e=int(next(a['step'] for a in marks if int(a['index'])==r['j']))
        t=float(y[-1]['age'])+(.5*(r['start']+r['end'])-e)/7680.
        a=min(y,key=lambda u:abs(float(u['age'])-t))
        r['item_angles_deg']=np.degrees([float(a[k])for k in ['item_tx','item_ty']]).tolist()
        r['guide_N']=float(a['guide_normal'])
    return recs
if __name__=='__main__':
    for f in ('P54/整程/C_L03/finish/trajectory.csv','P54/试段/supported_axis/C_L03_13_43/记录/trace.csv','P55/整程/C_L01/finish/trajectory.csv','P55/整程/C_L05/finish/trajectory.csv'):
        print(f)
        for k in compare(D/f)[:4]:
            print(k['j'],np.round([*k['tilt_model'],*k['item_angles_deg'],k['guide_N']],3))
