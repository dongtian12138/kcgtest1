"""A priori fixture pose/speed grid different from the legacy grid. Never launches assembly."""
from 收敛 import *
import math,hashlib
def tests():
 # 13 distinct phases + independent yaw, pitch and translation. No algorithm outcomes used.
 poses=[[180.+.22*math.cos(2.1*j),.28*math.sin(1.31*j),(j+.58)*120/13,.06*math.cos(j),.08*math.sin(j)] for j in range(13)]
 limits=[(k,hz) for k in [0,-5] for hz in [7680,15360,30720]]+[(-1,15360),(256,7680)]
 plans=[[hz,speed,.0004,n,0.,initial] for speed,initial in [(3.,.013),(19.,.009),(55.,.018),(81.,.007)] for n,hz in limits]
 return poses,plans
def stats(a):
 b=group(a)
 scores=[]
 for r,g in a.groupby(['refine','margin_mm']):
  score=dict(n=int(r[0]),margin=float(r[1]),samples=len(g))
  p=g.groupby(['pose','speed_mm_s'])
  for x in ['max_um','max_N','peak_axial_N','impulse_mNs','rebound_mm_s','work_uJ','final_depth_mm']:
   err=(p[x].max()-p[x].min()).abs().values
   score[x]=np.percentile(err,[50,95,100]).tolist()
  scores.append(score)
 return scores
def main():
 poses,plans=tests()
 lib=compile_lib('clock_check',root/'程序/单轴步长.cpp')
 path=data/'表面/threads_0.50.bin'
 s={'mesh':hashlib.sha256(path.read_bytes()).hexdigest(),'contact_clock':hashlib.sha256((src/'contact_clock.hpp').read_bytes()).hexdigest(),'positions':poses,'plan':plans}
 (dst/'单轴留出设计.json').write_text(json.dumps(s,indent=1))
 a=sweep(lib,path,poses,plans)
 a.to_csv(dst/'单轴留出.csv',index=False,encoding='utf-8-sig')
 b=group(a);b.to_csv(dst/'单轴留出汇总.csv',encoding='utf-8-sig')
 print(b.round(5).to_string())
 def arr(n):return a[a.refine==n].set_index(['pose','speed_mm_s'])
 info={'independent':stats(a),'original_fixture':stats(pd.read_csv(dst/'收敛.csv')),'vs_deeper':{}}
 for i in [-5,-1,0]:
  print('refine',i)
  scores={}
  for x in ['max_um','max_N','peak_axial_N','impulse_mNs','rebound_mm_s','work_uJ']:
   er=(arr(i)[x]-arr(256)[x]).abs()
   print(x,er.quantile([.5,.95,1.]).values.round(5))
   scores[x]=er.quantile([.5,.95,1.]).values.tolist()
  info['vs_deeper'][str(i)]=scores
 (dst/'步长独立复核.json').write_text(json.dumps(info,indent=2))
 assert not a.invalid.sum() and not a.no_contact.sum() and a.diff_mNs.max()<1.e-7 and a.work_uJ.max()<1.e-6
 assert abs(a.time_s-1/128).max()<1e-10
if __name__=='__main__':main()
