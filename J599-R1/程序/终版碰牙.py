"""Unseen isolated impact conditions. Geometry, mass and solver frozen first."""
from 碰牙复核 import *
def main():
 mass=json.loads((data/'mass.json').read_text())['cad']['ring']['mass_g']*.001
 library=compile_lib('final_single',root/'程序/盲检夹具.cpp')
 asset=data/'表面/threads_0.50.bin'
 frozen=[*src.glob('*.hpp'),asset,data/'spec.json',data/'mass.json',root/'程序/盲检夹具.cpp',Path(__file__)]
 registered={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(frozen)}
 rng=np.random.default_rng(25122688)
 # Latin hypercube-like stratification in phase; directions sampled independently.
 count=17
 az=2*np.pi*rng.random(count); r=.11*np.sqrt(rng.random(count))
 tilt=.35*np.sqrt(rng.random(count)); polar=2*np.pi*rng.random(count)
 p=np.c_[180+tilt*np.cos(polar),tilt*np.sin(polar),120*(np.arange(count)+rng.random(count))/count,r*np.cos(az),r*np.sin(az)]
 pairs=[(8.,.0083),(37.,.0147),(69.,.0065)]
 series=[(hz,n)for n in (0,-5) for hz in [7680,15360,30720]]+[(15360,-1),(7680,192)]
 q=[[hz,speed,.0004,n,0.,gap]for speed,gap in pairs for hz,n in series]
 record=dict(scope='isolated ring mass with gravity only',mass_kg=mass,files=registered,poses=p.tolist(),plan=q)
 design=dst/'冻版冲击检具设计.json'
 if design.exists():assert json.loads(design.read_text())==record,'do not silently replace a prior fixture design'
 else:design.write_text(json.dumps(record,indent=2))
 a=sweep(library,asset,p,q,mass)
 a.to_csv(dst/'冻版检具.csv',index=False,encoding='utf-8-sig')
 b=group(a);print(b.round(5).to_string(),flush=True)
 b.to_csv(dst/'冻版检具汇总.csv',encoding='utf-8-sig')
 scores=stats(a)
 info=dict(combinations=3*count,total=len(a),momentum_error_mNs=a.diff_mNs.max(),solver=record['files'],max_steps=scores)
 for n in [0,-5]:
  d=a[a.refine==n].set_index(['pose','speed_mm_s'])
  ref=a[a.refine==192].set_index(['pose','speed_mm_s'])
  info['vs_ref_'+str(n)]={k:(d[k]-ref[k]).abs().max()for k in ['max_um','max_N','impulse_mNs','rebound_mm_s','work_uJ']}
 for z in scores:print(z['n'],z['max_um'],z['max_N'])
 (dst/'冻版数值复核.json').write_text(json.dumps(info,indent=2))
 assert not a.invalid.sum() and not a.no_contact.sum() and a.diff_mNs.max()<1.e-7 and a.work_uJ.max()<1.e-6
 assert abs(a.time_s-1/128).max()<1e-10
if __name__=='__main__':main()
