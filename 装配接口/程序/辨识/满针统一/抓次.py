from 载荷 import *
def check(v,t,j):
   p,g,_=paths(v,t);rows=lines(p/'finish/trajectory.csv');a=[r for r in rows if r['index']==str(j)]
   assert a
   print('age D Nut clock wrist spin encZ F Z_est TX TY tz N_thread axial tooth guide bore clip seal band stop (SI mm N Nm)')
   f0=a[0];piece=8 if len(a)>125 else 4
   sequence=a[::max(1,len(a)//14)]
   for r in sequence+[a[-1]]:
       f=lambda k:float(r[k])
       change=lambda n:math.degrees(f(n)-float(f0[n]))
       print(*[round(b,3) for b in (f('age'),-f('item_z'),-f('nut_z'),f('play'),-change('hand_angle'),change('spin'),f('enc_z'),
         f('filter_z'),f('filter_tx')*.001,f('filter_ty')*.001,f('filter_angle')*.001,
         f('thread_normal'),f('thread_fz'),f('guide_fz'),f('bore_fz'),f('clip_fz'),f('seal_fz'),f('band_fz'),f('stop_fz'))])
   for y in ['item_x','item_y','item_tx','item_ty','nut_tx','nut_ty','thrust_normal','guide_normal','band_normal','extra_normal','bore_normal','clip_normal']:
       print(y,*np.round([float(a[k][y])for k in [0,-1]],5),round(max(abs(float(b[y]))for b in a),5))
if __name__=='__main__':check(sys.argv[1],sys.argv[2],int(sys.argv[3]))
