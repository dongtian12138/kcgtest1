"""Numerical stress study, not a statistical population estimate.
Replace this engineering box with a measurement file to make hardware predictions.
"""
from 同位双向 import *
from scipy.stats import qmc
def study():
    box={'height_mm':[.16,.28],'broad':[.65,.86],'pre_mm':[.32,.55],
         'mu_thread':[.08,.19],'mu_cam':[.08,.24],'mu_bearing':[.04,.14],
         'mu_shield':[.06,.16],'drive_Nmm_rad':[1600.,7400.],'damping_Nmm_s_rad':[6.,19.],
         'rate_rad_s':[.85,2.10]}
    counts=[48,56,60,64,68,72,76,80]
    results=[]
    design=qmc.Sobol(d=len(box)+1,seed=599,scramble=True).random_base2(7)
    for i,r in enumerate(design):
        N=counts[int(len(counts)*r[0])]
        e=[k[0]+(k[1]-k[0])*v for v,k in zip(r[1:],box.values())]
        cfg=Setup(teeth=N,height=e[0],broad=e[1],pre=e[2],mu_thread=e[3],mu_cam=e[4],mu_bearing=e[5],mu_shield=e[6])
        fw,bk=[probe(cfg,side,steps=80,K=e[7],brake=e[8],omega=e[9])for side in (1,-1)]
        u=dict(case=i,teeth=N,**dict(zip(box,e)))
        for v,k in ((fw,'fwd'),(bk,'reverse')):
            for m in ('end_travel_teeth','mean_Nmm','p95_p05_Nmm','std_Nmm','max_Nmm'):
                u[k+'_'+m]=v[m]
        u.update(diff_Nmm=bk['p95_p05_Nmm']-fw['p95_p05_Nmm'],ratio=bk['p95_p05_Nmm']/fw['p95_p05_Nmm'],
                 ratio_sd=bk['std_Nmm']/fw['std_Nmm'])
        results.append(u)
        if i%16==15:print(len(results),flush=True)
    csvfile(out/'假设范围.csv',results)
    h=np.array([x['ratio']for x in results]);k=np.array([x['ratio_sd']for x in results])
    valid=np.array([min(x['fwd_end_travel_teeth'],x['reverse_end_travel_teeth'])>=4. for x in results])
    stats={'engineering_ranges':box,'tooth_counts':counts,'pairs':len(h),'pairs_at_least_4_teeth':int(valid.sum()),
       'larger_reverse_interdecile_90':int((h>1).sum()),'larger_reverse_sd':int((k>1).sum()),
       'ratio_p95_p05_min_p05_median_p95_max':np.percentile(h,[0,5,50,95,100]).tolist(),
       'ratio_sd_min_p05_median_p95_max':np.percentile(k,[0,5,50,95,100]).tolist()}
    (out/'范围汇总.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':study()
