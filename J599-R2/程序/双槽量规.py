"""Independent section screening for two-slotted size 22 contacts.
Generate each CAD and compliance anew. No robot or assembly results used as input.
0.749/0.775 mm are the rounded comparison sizes in Li et al., 2018.
The differential screening criterion is deliberately stricter than using
the two insertion maxima. Results are not an acceptance certificate.
"""
from pathlib import Path
import csv,json,sys,math,time
import numpy as np,cadquery as cq
import 针孔柔度 as fe
from 双槽形状 import split_leaf,line_load
import j599.axial_pin as contact
from j599 import data
root=data.parent;base=root/'构建/双槽';folder=root/'验证/力学/双槽'
folder.mkdir(exist_ok=True,parents=True)
B=dict(contact.B);constants=fe.rules['leaf'];original=fe.bandweights
def build(opening,wall,level,sigma):
    tag='D%03d_T%03d_L%d_W%03d'%(round(opening*1000),round(wall*1000),level,round(sigma*1000))
    c=dict(B,leaf_r=opening/2,leaf_t=wall,leaf_outside_at_lead=opening/2+wall,leaf_patch_sigma=sigma)
    o=base/tag
    fe.root=o;fe.data=o/'模型';fe.mesh=o/'柔度';fe.result=fe.mesh
    geom=fe.data/'备选/插针';geom.mkdir(exist_ok=True,parents=True)
    fe.mesh.mkdir(exist_ok=True)
    fe.bandweights=line_load(c,original,sigma)
    cq.exporters.export(split_leaf(c),str(geom/'Leaf_free.step'))
    fe.solve('leaf',level,True)
    r=json.loads((fe.mesh/'leaf_info.json').read_text())
    contact.B.update(c);contact.ls=np.array(r['stations_mm'])
    contact.Cl=np.loadtxt(fe.mesh/'leaf_C.csv',delimiter=',',skiprows=1)
    contact.z=np.r_[contact.ls,c['leaf_end']];contact.r=contact.leaf_r(contact.z)
    stats=dict(label=tag,slot_mm=c['slot_width'],L_mm=c['leaf_end']-c['leaf_start'],opening_mm=opening,wall_mm=wall,
               sigma_mm=sigma,level=level,dofs=r['nodes']*3,source_sha256=r['sha256'],
               mu=c['leaf_mu'],tip_land_mm=round(c['leaf_outside_at_lead']-c['leaf_mouth_r'],7))
    for name,d,g in [('small',.749,True),('large',.775,True),('working',c['pin_d'],False)]:
        ref=[contact.station(i,d,g) for i in np.arange(11.59,12.311,.001)]
        assert ref[0]['leaf_N']==0. and ref[-1]['elastic_N']==0.
        stats[name+'_insert_N']=float(max(row['elastic_N']+row['drag_in_N']for row in ref))
        stats[name+'_withdraw_N']=ref[-1]['drag_out_N']
        stats[name+'_clearance_mm']=min(row['min_back_gap_mm'] for row in ref)
    stats['within_study_comparison']=stats['small_withdraw_N']>.4 and stats['large_insert_N']<1.4
    return stats
def main():
    fe.g.initialize([],readConfigFiles=False)
    try:
        fe.g.option.setNumber('General.Terminal',0);fe.g.option.setNumber('General.NumThreads',1)
        cases=[(.670,t,2,.065)for t in (.110,.120,.125,.130,.140,.150,.170,.195)]
        cases.extend((d,.120,2,.065)for d in (.64,.66,.68,.70,.72))
        cases.extend((.670,.120,3,w)for w in (.04,.065,.10))
        rows=[]
        for case in cases:
            rows.append(build(*case));r=rows[-1]
            print('candidate',case,r['small_withdraw_N'],r['large_insert_N'],r['within_study_comparison'],flush=True)
            with (folder/'截面与量规.csv').open('w',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        # Ranges are from numerical sweeps, not a manufacturing distribution.
        good=[s for s in rows[:8] if s['within_study_comparison']]
        assert good and good[0]['wall_mm']==B['leaf_t']
        reference=json.loads((root/'验证/力学/满针力表复核.json').read_text())
        contact.B.update(B)
        p=dict(source='https://xuebao.neu.edu.cn/natural/article/html/2018-1-71.htm',reference_mouth_mm=.67,
               FElevel=2,first_accepted_wall_mm=good[0]['wall_mm'],last_accepted_wall_mm=good[-1]['wall_mm'],
               accepted_in_screen=len(good),tested=8,withheld_openings_mm=[.64,.66,.68,.70,.72],
               L4peak_working_N=reference['profile']['max_axial_push_N'],
               L4convergence_ratio=reference['leaf']['max_k_rel_vs_L4']['leaf_L3'],
               patch_width_spread_peak_N=float(np.ptp([a['working_insert_N']for a in rows[-3:]])))
        (folder/'量规对照.json').write_text(json.dumps(p,indent=2))
    finally:fe.g.finalize()
if __name__=='__main__':main()
