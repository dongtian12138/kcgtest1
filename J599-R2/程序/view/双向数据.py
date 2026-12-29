"""Package the matched haptics tests. Values are from the solver, never an imposed angle waveform."""
from pathlib import Path
import csv,json,numpy as np
from j599 import config,data
base=data.parent;v=base/'验证/力学/方向性';p=Path(__file__).resolve().parent
def pack():
    q={'count':config['ratchet']['count'],'height':config['ratchet']['height'],'broad':config['ratchet']['broad_fraction'],
      'radius':.5*(config['ratchet']['face_ri']+config['ratchet']['face_ro']),'sourceHz':1024000,'period_ms':.25,'cases':{}}
    for source,prefix in [('逐步速度检查.csv',''),('插深起点.csv','近照_')]:
        with (v/source).open(encoding='utf-8-sig')as f:
            for r in csv.DictReader(f):
                if int(r['hz'])!=q['sourceHz']or r['version']=='B':continue
                key=prefix+r['version']+'_'+str(int(float(r['damping_Nmm_s_per_rad'])))+'_'+r['side']
                a=np.genfromtxt(v/('逐步_'+key+'.csv'),names=True,delimiter=',')
                assert np.allclose(np.diff(a['t']),.00025)and len(a)>1500
                z=np.c_[a['travel_rad'],a['mean_rad_s'],a['mean_Nmm']*.001,a['compression_mm']-a['setback_mm'],a['D_mm']]
                episodes=[]
                path=v/('近停段_'+key+'.csv')
                if path.is_file():
                    for u in csv.DictReader(path.open(encoding='utf-8-sig')):
                        if float(u['ms'])>=10.:
                            first=1000.*(float(u['first_s'])-a['t'][0])
                            episodes.append([round(first,5),round(first+float(u['ms']),5)])
                assert len(episodes)==int(r['over_10ms_5'])
                q['cases'][key]=dict(frames=z.round(7).tolist(),sampling_start_s=round(a['t'][0],9),stops=episodes,number=len(episodes),
                 duration_max_ms=round(float(r['max_ms_5']),6),frac=round(float(r['slow_fraction_5']),6),
                 minimum=round(float(r['min_speed_rad_s']),6),maximum=round(float(r['max_speed_rad_s']),6),delta=round(float(r['net_periods']),6))
    assert len(q['cases'])==16
    h=(p/'启停页.html').read_text().replace('@@DATA@@',json.dumps(q,separators=(',',':'),ensure_ascii=False))
    (base/'视图/J599_双向启停.html').write_text(h)
if __name__=='__main__':pack()
