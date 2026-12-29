"""Vary stiffness and thread friction with all fixture inputs held fixed.
This is an illustrative engineering grid, not a statistical product prior.
"""
from 整圈台架 import *
def main():
    cases=[];failures=[]
    for build in "ABC":
        for G0 in (.6,1.,1.4):
            for mu in (.08,.12,.20):
                cfg=Setup.for_build(build,G_ring=G0,G_lip=G0,mu_thread=mu)
                k=dict(case=build,G_MPa=G0,mu_thread=mu)
                try:
                    d=evaluate(cfg,128)
                    cases.append(dict(**k,**d))
                except RuntimeError as e:failures.append(dict(**k,message=str(e)))
    csvfile(folder/'材料对照.csv',cases)
    (folder/'材料对照域外.json').write_text(json.dumps(failures,indent=2))
    print('cases',len(cases),'out of domain',failures,flush=True)
if __name__=='__main__':main()
