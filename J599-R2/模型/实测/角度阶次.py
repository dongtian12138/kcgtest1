"""Angle-domain diagnostic for measured sleeve angle and measured torque.
Report repeat orders only, never infer an actual ratchet part or apply a new setpoint.
"""
from pathlib import Path
import argparse,csv,json
import numpy as np
def estimate(angle,torque):
    x=np.asarray(angle,dtype=float);y=np.asarray(torque,dtype=float)
    if len(x)<12 or not np.isfinite(x+y).all():raise ValueError('记录行数或有限数值不足')
    phi=np.unwrap(np.deg2rad(x));forward=phi[-1]>=phi[0]
    if not forward:phi=-phi
    backtrack=np.maximum.accumulate(phi)-phi
    span=(phi[-1]-phi[0])/(2*np.pi)
    if span<=0 or backtrack.max()>.025*(phi.max()-phi.min()):
        raise ValueError('请把换向点两边的数据分成不同的 segment，且每段角度应单调推进')
    q,idx=np.unique(phi,return_inverse=True)
    r=np.bincount(idx,weights=y)/np.maximum(1,np.bincount(idx))
    if len(q)<12:raise ValueError('有效转角不足')
    # Disallow orders with fewer than 4 samples per period over any angular gap.
    max_gap=np.diff(q).max();upper=int(min(200.,np.pi/(2*max_gap)))
    lower=max(1,int(np.ceil(4./span)))
    # The old dense-gear search requires four full repeats. A single
    # coupling turn cannot meet this rule for an order-three component.
    # Test that user-specified order separately, without changing the scan.
    if upper<lower and (span*3<2.-1.e-9 or upper<3):
        raise ValueError('角度覆盖或采样无法支持周期核查')
    # Fit simultaneously with a quadratic trend. A trapezoidal angular weight
    # prevents stopped intervals from dominating the frequency fit.
    theta=q-q.mean();t=theta/np.ptp(theta);w=np.sqrt(np.gradient(theta))
    poly=np.column_stack([t*0+1,t,t*t])
    a=np.linalg.lstsq(w[:,None]*poly,w*r,rcond=None)[0]
    res=r-poly@a;power=np.sum((w*res)**2)
    fixed=dict(order=3,origin='handheld observation',covered_cycles=3.*span,estimated=False)
    if span*3>=2.-1.e-9 and max_gap<=np.pi/12+1.e-12 and power>1.e-22:
        design=np.column_stack([poly,np.sin(3.*theta),np.cos(3.*theta)])
        h,residual,rank,sv=np.linalg.lstsq(w[:,None]*design,w*r,rcond=None)
        if rank==5:
            gain=1.-np.sum(((r-design@h)*w)**2)/power
            fixed.update(estimated=True,amplitude_Nm=float(np.linalg.norm(h[-2:])),fraction=float(max(0.,gain)))
    if not fixed['estimated']:fixed['note']='No resolved nonconstant signal or inadequate coverage or sampling'
    ranks=[]
    if power>1.e-22:
        for k in range(lower,upper+1):
            P=np.column_stack([poly,np.sin(k*theta),np.cos(k*theta)])
            h=np.linalg.lstsq(w[:,None]*P,w*r,rcond=None)[0]
            fraction=1.-np.sum(((r-P@h)*w)**2)/power
            ranks.append(dict(repeats_per_rev=k,amplitude_Nm=float(np.linalg.norm(h[-2:])),fraction=float(max(0,fraction))))
        ranks.sort(key=lambda a:-a['fraction'])
    return dict(order_three=fixed,clockwise=bool(forward),distinct_angles=len(q),span_deg=360.*span,max_sample_gap_deg=float(np.degrees(max_gap)),
        rayleigh_width_order=1./span,explored_orders=[lower,upper]if lower<=upper else [],raw_signed_extrema_Nm=[float(r.min()),float(r.max())],
        leading_orders=ranks[:6],scope='Angle harmonics, not a physical tooth identification or a calibrated hardware limit.')
def review(source):
    rows={}
    with source.open(encoding='utf-8-sig')as fp:
        for r in csv.DictReader(fp):
            rows.setdefault(r['segment'],[]).append((float(r['angle_deg']),float(r['torque_Nm'])))
    if not rows:raise ValueError('模板内尚无实测记录')
    result={}
    for k,r in rows.items():
        try:result[k]=estimate(*np.array(r).T)
        except ValueError as problem:result[k]=dict(unresolved=str(problem))
    return result
def check():
    test=[]
    rng=np.random.default_rng(2721)
    for n in (37,44,52,68,73,96):
        for sign in (1.,-1.):
            x=sign*(np.arange(2161)/6.+5.)
            y=.18+.01*np.deg2rad(x)+.03*np.sin(n*np.deg2rad(x)+.8)+.007*rng.standard_normal(len(x))
            r=estimate(x,y)
            winner=r['leading_orders'][0]['repeats_per_rev']
            assert n==winner
            test.append(dict(synthetic=True,order=n,sign=sign,recovered=winner))
    x=np.linspace(0,360,721)
    assert not estimate(x,np.zeros_like(x))['leading_orders']
    for direction in (1.,-1.):
        for n in (3,5):
            phi=direction*x
            y=.2+.05*np.sin(n*np.radians(phi)+.5)+.01*np.radians(phi)
            data=estimate(phi,y)
            hypothesis=data['order_three']
            assert hypothesis['estimated']
            assert 3 not in [q['repeats_per_rev'] for q in data['leading_orders']]
            if n==3:assert abs(hypothesis['amplitude_Nm']-.05)<1.e-9 and hypothesis['fraction']>.99999
            else:assert hypothesis['fraction']<.05 and data['leading_orders'][0]['repeats_per_rev']==n
            test.append(dict(synthetic=True,order=n,sign=direction,order_three_fraction=hypothesis['fraction']))
    assert not estimate(x,np.zeros_like(x))['order_three']['estimated']
    assert not estimate(x[:241],np.sin(x[:241]))['order_three']['estimated']
    return test
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('csv',type=Path,nargs='?');cli.add_argument('--test',action='store_true');cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.test:out=check()
    elif args.csv:out=review(args.csv)
    else:cli.error('pass a CSV file or --test')
    s=json.dumps(out,ensure_ascii=False,indent=2)
    if args.output:
        with args.output.open('x',encoding='utf-8')as f:f.write(s)
    else:print(s)
