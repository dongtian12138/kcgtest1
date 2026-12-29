"""Test a single flange definition against independent plate corner landmarks.
Pixel x/y are in original-image coordinates. The two mated views differ by one wide-slot interval.
"""
from 侧照标定 import *
from scipy.spatial.transform import Rotation
# Front/back corners from diagonal flats, first/last sloping edge and corner chamfer.
points={
 2:[(0,7,2315,558,5),(1,7,2444,567,5),(0,6,2329,669,8),(1,6,2458,678,8),(0,5,2225,2271,6),(1,5,2351,2276,6)],
 3:[(0,0,2146,289,5),(1,0,2244,296,5),(0,7,2187,1209,5),(1,7,2302,1215,5),(0,6,2172,1401,6),(1,6,2286,1405,6)],
 6:[(0,5,1322,753,4),(1,5,1322,790,5),(0,6,1417,874,3),(1,6,1417,921,3),(0,7,1490,889,3),(1,7,1489,940,3)]}
def axes(cam,n,d):
    off,f,o,A,B,C=cam
    T=15.-d if n!=6 else -12.
    R=np.column_stack([C,-B,-A]) if n<5 else np.eye(3)[[1,0,2]]@np.column_stack([C,B,-A])
    t=o+T*A
    return R,t if n<5 else t[[1,0,2]],off if n<5 else off[::-1],f
def residual(v,cams,angle,angle5,clip,detail=False):
    v0=v[17];v1=v[18]
    a=23;b=a-clip
    pts=np.array([[a,b],[b,a],[-b,a],[-a,b],[-a,-b],[-b,-a],[b,-a],[a,-b]])
    result=[];details={}
    for i in (2,3,6):
        turn={2:angle+45.,3:angle,6:angle5}[i]
        R,t,o,f=axes(cams[i],i,v[19 if i==2 else 20])
        Q=R@Rotation.from_euler('z',turn,degrees=True).as_matrix()
        corners=np.array([[*pts[j],-v1 if k else -v0]for k,j,x,y,s in points[i]])
        target=np.array([[x,y]for k,j,x,y,s in points[i]])
        coord=corners@Q.T+t
        uv=o+f*coord[:,:2]/coord[:,2:]
        r=uv-target
        details[i]=r.round(3).tolist()
        result.extend((r/np.array([[s]for k,j,x,y,s in points[i]])).ravel())
    return details if detail else result
def combine(p,mode='all',detail=False):
    x=p[:-3];a,b,c=p[-3:]
    v,cams=parts(x);other=err(x)
    rr=residual(v,cams,a,b,c,detail)
    if detail:return rr
    constrain=[(c-3.18)/.55]
    if mode=='fixed':constrain.extend([(v[17]-19.86)/.005,(v[18]-22.62)/.005])
    return np.r_[rr,other,constrain]
def main():
    r=json.loads((out/'侧照拟合.json').read_text())
    x0=np.r_[[r['fit'][n]for n in names],np.array([r['poses'][str(n)]for n in M]).flatten(),37.,18.,3.2]
    lower=np.full(len(x0),-np.inf);upper=np.full(len(x0),np.inf)
    lower[-3:]=[26.,3.,2.0];upper[-3:]=[44.,32.,4.5]
    records={}
    for mode in ('fixed','all'):
        z=least_squares(lambda x:combine(x,mode),x0,bounds=(lower,upper),loss='soft_l1',x_scale='jac',max_nfev=90,ftol=5.e-8)
        v,cams=parts(z.x[:-3]);dif=combine(z.x,mode,True)
        dx=np.array([r for k in dif for r in dif[k]])
        print(mode,'error',np.percentile(np.linalg.norm(dx,axis=1),[50,90,100]).round(3),'angles,chamfer',np.round(z.x[-3:],4),'plate',v[17:19],v[18]-v[17],flush=True)
        print(dict(zip(names,v.round(4).tolist())))
        records[mode]=dict(corners_error_px=dif,angle3=z.x[-3],angle5=z.x[-2],clip=z.x[-1],front=v[17],back=v[18],width=v[18]-v[17],fit=dict(zip(names,v)),poses={k:p.tolist() for k,p in zip(M,z.x[len(names):-3].reshape(-1,5))})
    (out/'方盘棱角.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
def joint():
    from 槽距定标 import evaluate
    from j599 import config
    records=json.loads((out/'方盘棱角.json').read_text());row=records['all']
    x0=np.r_[[row['fit'][n]for n in names],np.array([row['poses'][str(k)]for k in M]).flatten(),row['angle3'],row['angle5'],row['clip']]
    ns=len(err(x0[:-3]))
    s=config['shell'];u=s['grip']
    # Keep the independent geometric reconstruction and a second camera-only
    # registration with all CAD dimensions held fixed. No nonrigid changes.
    def cost(x,keep):
        R=combine(x,'all')
        w=evaluate(x[:-3],8)[ns:]
        if not keep:return np.r_[R,w]
        nominal=np.array([s['ring_out'],u['nose_radius'],u['back_radius'],config['ratchet']['cap_radius'],u['blue'][1],u['blue'][0],
          u['ridge_end'],u['chamfer_end'],s['ring_end'],config['ratchet']['retainer_top'],*s['band_blue'],*s['band_red'],
          s['plug_length'],s['socket_length'],20.5994,s['flange_end']-s['flange_thickness'],s['flange_end']])
        return np.r_[R,w,(x[:len(nominal)]-nominal)/.0005,(x[-1]-s['flange_chamfer'])/.001]
    for key in ('joint','registration'):
        p=least_squares(lambda x:cost(x,key=='registration'),x0,loss='soft_l1',x_scale='jac',max_nfev=90,ftol=1e-7)
        v,cams=parts(p.x[:-3])
        dif=combine(p.x,'all',True);delta=np.array([w for n in dif for w in dif[n]])
        errvals=np.percentile(np.linalg.norm(delta,axis=1),[50,90,100])
        widths=[]
        for i in (2,3,6):
            xyz=np.array([it[2:4]for it in points[i]])
            pred=xyz+np.array(dif[i])
            widths.extend(((v[18]-v[17])*np.linalg.norm(xyz[::2]-xyz[1::2],axis=1)/np.linalg.norm(pred[::2]-pred[1::2],axis=1)).tolist())
        print(key,'corners',errvals.round(3),'W',v[18]-v[17],'r',v[0],'D',v[19:21],flush=True)
        records[key]=dict(corners_error_px=dif,angle3=p.x[-3],angle5=p.x[-2],clip=p.x[-1],front=v[17],back=v[18],width=v[18]-v[17],fit=dict(zip(names,v)),poses={k:t.tolist()for k,t in zip(M,p.x[len(names):-3].reshape(-1,5))},edge_thickness_estimates_mm=widths,corner_residuals_px=errvals.tolist())
    (out/'方盘棱角.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':joint()
