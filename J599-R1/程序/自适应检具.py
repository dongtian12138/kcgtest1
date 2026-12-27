from 收敛 import *
def main():
 lib=compile_lib('clock_adaptive',root/'程序/单轴步长.cpp')
 poses=[[180.+tilt,-tilt/2,j*15.+3.75,x,-x*.5] for j in range(8)for tilt,x in [(0.,0.),(.30,.08)]]
 plans=[[hz,speed,.0004,n,0.,.01] for speed in [5.,30.,60.] for n in [-150,-50,-20] for hz in [7680,15360,30720]]
 a=sweep(lib,data/'表面/threads_0.50.bin',poses,plans)
 print(group(a).round(5).to_string())
 a.to_csv(dst/'局部步长.csv',index=False,encoding='utf-8-sig')
 b=pd.read_csv(dst/'收敛.csv')
 ref=b[(b.refine==128)&(b.margin_mm==0)].set_index(['pose','speed_mm_s'])
 for r in [-150,-50,-20]:
  c=a[a.refine==r];d=c.groupby(['pose','speed_mm_s']);print(r)
  for x in ['max_um','max_N','impulse_mNs','final_depth_mm','rebound_mm_s','work_uJ']:
   err=(c.set_index(['pose','speed_mm_s'])[x]-ref[x]).abs()
   print(x,(d[x].max()-d[x].min()).quantile([.5,.95,1.]).values.round(5),err.max().round(6))
if __name__=='__main__':main()
