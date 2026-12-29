"""Estimate the axial proportions of the hardware using a common 3-D camera model.
Only measured landmarks are stored, no photos. x is measured toward the receptacle.
Photos 2, 3 use the image axes. In 5 use (y, x), as both parts stand vertically.
"""
from pathlib import Path
import numpy as np, math, json
from scipy.optimize import least_squares
H=Path(__file__).resolve().parents[1]
out=H/'验证/图像'
# x samples on circular edges, paired with observed y positions.
# - sil: two tangents of a cylinder at a given station.
# - labels are assigned to the colour *edges*, not the typeface.
# - landmark sigma includes texture, obliqueness, blur and reflections.
M={
2:[(0,[745,861,1060,1210,1370,1600,1840,1940,2020],[1839,1829,1805,1795,1784,1773,1765,1768,1770],5),
   (1,[745,861,1060,1210,1370,1600,1840,1940,2020],[1996,1988,1976,1957,1947,1945,1924,1922,1920],5),
   (2,[619,745,861,1060,1210,1600,1840,2020],[1492,1465,1414,1379,1373,1335,1345,1436],10),
   (3,[745,861,1060,1210,1600,1840,1940,2020],[1198,1159,1119,1099,1078,1096,1115,1146],8),
   (4,[1060,1600],[1724,1688],14),
   (5,[1060,1600],[891,837],14),
   (6,[745,861,1060,1210,1370,1600,1840,1940],[2024,2022,2018,2003,1996,1980,1965,1964],6),
   (7,[745,861,1060,1210,1370,1600,1840,1940],[2137,2138,2130,2120,2118,2100,2080,2070],6),
   (8,[1060,1370,1600],[2670,2669,2669],14),
   (9,[861,1060,1600,1940],[2280,2279,2253,2247],16),
   (10,[745,861,1060,1370,1600,1940],[1999,1992,1980,1959,1949,1925],7),
   (11,[745,861,1060,1370,1600,1940],[2006,2002,1993,1976,1963,1944],7),
   (12,[1210,1600],[1040,1031],10),
   (-2,[569,2118],8),(-1,[652,2065],7),(-3,[580,2067],25)],
3:[(0,[600,712,840,1010,1090,1170,1360,1500,1630,1730],[1771,1764,1753,1742,1739,1735,1734,1728,1728,1733],4),
   (1,[600,712,840,1010,1090,1170,1360,1500,1630,1730],[1904,1897,1888,1889,1887,1881,1874,1869,1866,1861],4),
   (2,[500,600,712,840,1010,1360,1630,1730],[1454,1408,1396,1378,1363,1360,1383,1419],7),
   (3,[500,600,712,840,1090,1170,1360,1500,1730],[1235,1196,1170,1149,1123,1121,1124,1135,1172],6),
   (4,[840,1010,1500,1630],[1671,1664,1650,1651],7),
   (5,[840,1010,1170,1360,1500],[918,896,889,899,920],10),
   (6,[600,712,840,1010,1090,1170,1360,1500,1630],[1947,1943,1939,1932,1929,1927,1918,1908,1901],6),
   (7,[600,712,840,1010,1090,1170,1360,1500,1630],[2030,2034,2031,2029,2026,2025,2013,2003,1994],6),
   (8,[840,1010,1090,1170,1360,1500,1630],[2493,2510,2508,2504,2485,2472,2417],10),
   (9,[712,840,1010,1090,1360],[2171,2176,2174,2177,2160],12),
   (10,[600,712],[1911,1906],6),(11,[600,712],[1918,1915],6),
   (12,[840,1010,1090,1170,1360,1500,1730],[1104,1086,1079,1077,1086,1103,1146],7),
   (-2,[436,1804],5),(-1,[506,1756],6),(-3,[438,1783],7)],
5:[(0,[495,567,644,693,760,820,893,975],[933,940,940,938,933,924,907,878],3),
   (1,[495,567,644,693,760,820,893,975],[992,999,1000,997,991,981,963,925],3),
   (2,[495,567,644,693,760,820,893,975],[782,781,785,783,778,773,760,743],5),
   (3,[495,567,644,693,760,820,893,975],[685,687,686,684,681,677,669,652],3),
   (4,[495,644,693,760,820],[914,918,915,909,900],6),
   (5,[495,567,644,693,760,820,893],[545,551,553,552,549,546,540],6),
   (12,[495,567,644,693,760,820,893],[652,658,655,656,650,645,636],4),
   (-2,[365,1018],4),(-1,[403,997],8),(-3,[367,1009],4),(-5,[444,940],4)],
6:[(6,[1470,1550,1700,1810,1930],[737,752,764,765,757],3),
   (7,[1470,1550,1700,1810,1930],[782,796,809,810,801],3),
   (10,[1470,1550,1700,1810,1930],[715,728,739,740,729],3),
   (11,[1470,1550,1700,1810,1930],[725,736,749,752,741],3),
   (9,[1470,1550,1700,1810,1930],[831,850,866,868,855],5),
   (13,[1470,1550,1700,1810,1930],[544,541,536,536,535],6),
   (14,[1550,1700,1810],[937,936,937],22),
   (-10,[1397,1995],4),(-13,[1397,1999],5)]
}
# Priors are catalog envelopes or deliberately wide, replaceable engineering estimates.
# The US/Chinese envelope is not a measurement of the object.
names=['radius','nose_R','back_R','black_R','P_blue_end','P_blue_start','ridge_end','ridge_start','rear_metal','rear_black','S_blue_start','S_blue_end','red_start','red_end','thread_tip_P','thread_tip_S','S_shoulder','face_to_plate','plate_back','axial_offset2','axial_offset3','f23','f5']
priors=[(23.68,.30),(22.20,.50),(23.08,.45),(21.7,.85),(5.63,.5),(1.57,.20),(15.82,.85),(7.13,.65),(21.9,.9),(23.35,.85),(13.19,.24),(15.90,.55),(11.90,.2),(12.67,.2),(30.9,.3),(31.45,.4),(20.60,.3),(19.45,.36),(22.25,.50),(14.10,.60),(14.10,.60),(2820.,470.),(1600.,470.)]
pose0={2:[1455,1340,32,-.058,.028],3:[1460,1122,28,-.038,.053],5:[790,695,13.2,.012,.15],6:[699,1695,14.4,-.011,.10]}
def camera(n,v,f):
    ox,oy=(2040.,1148.) if n<5 else (640.,1137.)
    cx,cy,S,a,t=v
    w=np.array([(cx-ox)/f,(cy-oy)/f,1.])
    ax=np.array([np.cos(a),np.sin(a),0])+w*t;ax/=np.linalg.norm(ax)
    Y=np.cross(w,ax);Y/=np.linalg.norm(Y);near=np.cross(Y,ax)
    return np.array([ox,oy]),f,w*f/S,ax,Y,near
def pts(cam,a,r,ang):
    off,f,o,A,B,C=cam
    p=o[:,None]+A[:,None]*a+B[:,None]*(r*np.sin(ang))+C[:,None]*(r*np.cos(ang))
    return (off[:,None]+f*p[:2]/p[2:3]).T
def front(cam,a,r,yy,angles=False):
    off,f,o,A,B,C=cam
    d=(np.asarray(yy)-off[1])/f
    c=o[1]+A[1]*a-d*(o[2]+A[2]*a)
    b=(B[1]-d*B[2])*r;h=(C[1]-d*C[2])*r
    phi=np.arcsin(np.clip(-c/np.hypot(b,h),-1,1))-np.arctan2(h,b)
    if angles:return phi
    return pts(cam,a,r,phi)[:,0],np.maximum(0,abs(c)-np.hypot(b,h))*f/o[2]
def edges(n,v):
    R,r,b,k,blueA,blueB,stop,start,back,black,S0,S1,r0,r1,plen,slen,sR,plate,pback,offset2,offset3,f2,f5=v
    dx=offset2 if n==2 else offset3
    def P(s,r):return (15.-s,r)
    def S(z,r):return (z-12. if n==6 else 15.-dx+z,r)
    return [P(blueA,r),P(blueB,r),P(stop,R),P(back,b),P(start,R),P(plen,17.74),S(S0,sR),S(S1,sR),S(slen,17.74),S(plate,sR),S(r0,sR),S(r1,sR),P(black,k),S(.0,20.5359),S(pback,24.8)]
def parts(X):
    v=X[:len(names)];cams={n:camera(n,p,v[-2 if n<5 else -1]) for n,p in zip(M,X[len(names):].reshape(-1,5))}
    return v,cams
def err(X,detail=False):
    v,cams=parts(X)
    u=[(x-p)/s for x,(p,s) in zip(v,priors)]
    u.extend([(v[18]-v[17]-2.78)/.35,(v[13]-v[12]-.65)/.15])
    lines=[]
    for n,cam in cams.items():
        loc=edges(n,v)
        for i,yy,*args in M[n]:
            a,r=loc[abs(i)]
            if i>=0:
                obs,sigma=args
                xx,bad=front(cam,a,r,yy)
                delta=xx-np.asarray(obs);u.extend(bad/sigma)
            else:
                sigma,=args;q=pts(cam,a,r,np.linspace(-np.pi,np.pi,500))[:,1];delta=np.array([q.min(),q.max()])-yy
            if detail:lines.append([n,i,np.round(delta,2).tolist()])
            u.extend(delta/sigma)
    return lines if detail else np.array(u)
def run():
    x0=np.r_[np.array(priors)[:,0],np.array(list(pose0.values())).flatten()]
    res=least_squares(err,x0,loss='soft_l1',x_scale='jac',max_nfev=125,ftol=1.e-8)
    p=res.x; v,cams=parts(p)
    tab=err(p,True)
    print('nfev',res.nfev,res.cost,res.optimality,'median/p90',np.percentile(abs(np.hstack([x[2]for x in tab])),[50,90]))
    print(dict(zip(names,np.round(v,4).tolist())))
    print(np.round(p[len(names):].reshape(-1,5),5))
    for n,cam in cams.items():
        print(n,'average residual per arc',[(i,round(np.mean(abs(np.array(d))),1))for k,i,d in tab if k==n])
    (out/'侧照拟合.json').write_text(json.dumps(dict(fit={k:round(float(a),6)for k,a in zip(names,v)},poses={n:r.tolist()for n,r in zip(M,p[len(names):].reshape(-1,5))},errors_px=tab),ensure_ascii=False,indent=2))
    return res
def recover():
    r=json.loads((out/'侧照拟合.json').read_text())
    return parts(np.r_[[r['fit'][n]for n in names],np.array([r['poses'][str(n)] for n in M]).flatten()])
if __name__=='__main__':run()
