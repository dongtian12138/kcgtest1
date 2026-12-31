"""A single line-direction objective for all observable finger passages.
Use the middle of the occupied angular interval, maximizing the smaller
remaining clearance. All clearance, reach and contact checks are retained."""
from pathlib import Path
import sys,hashlib,textwrap
from 比对实参 import sha,read,write,canonical,report
def sector(s):
    # Use the original tip-occlusion estimator for every supported section.
    # Remove the switch on radius and the Gauss-Newton axis fit completely.
    start=s.index('def bearing(packet,bias):')
    body=s.index('    P,W=cloud(packet,bias)',start)
    cut=s.index('    if np.median(distances)>55. or np.ptp(Q[:,2])<2.*R:',body)
    lo=s.index('        radial=float(np.median(distances))',cut)
    hi=s.index('    eye=(packet[',lo)
    end=s.index('"""Use only a cropped view',hi)
    assert s.count('def bearing(packet,bias):')==1 and 'relative_deg=.5*(a+b)-30.'in s[lo:hi]
    prefix='''def bearing(packet,bias):
    """Maximize the minimum angular clearance to both measured edges.
    The cable radius and the original camera-to-hand allowance widen
    both edges equally, without changing the center of the interval.
    A clipped view can still use the existing near-boot fallback."""
'''
    result=s[:start]+prefix+s[body:cut]+textwrap.indent(textwrap.dedent(s[lo:hi]),'    ')+'\n'+s[end:]
    assert 'np.median(distances)>55.' not in result and 'method=\'tube\''not in result and result.count('method="visible_sector"')==1
    compile(result,'sector','exec')
    return result
def assess(U,which='V8'):
    import numpy as np
    base=U/which/'新策略/联试整程';m=(base/'A/模型').resolve()
    sys.path[:0]=[str(m/'finish'),str(m)]
    source=m/'finish/cable_view.py';s=sector(source.read_text());scope=dict(__file__=str(source),__name__='sector_test')
    exec(compile(s,'sector','exec'),scope)
    out=report/'扇区检验'
    for tag in ['A_L01','A_L05','A_L09']:
        t=base/'整程'/tag;f=t/'finish/cable_image.npz';x=dict(np.load(f));o=read(t/'pickup/prefix.json')['observations']
        bias=np.array((o.get('hover_axis')or{}).get('common_mm',[0.,0.,0.]));matrix=np.array(o['observer_transform'])
        with np.load(t/'start/packets.npz')as y:tilt=y['samples'][-1,6:8]
        ref=report/which/'走线观测'/(tag+'.json');prior=read(ref)
        assert prior['depth']==sha(f)
        tests=[]
        for a in prior['readings']:
            d=dict(x);offset=bias.copy();name=a['perturbation']
            if name=='depth':d['depth']=d['depth']+a['scale_mm']
            elif name!='original':offset['xyz'.index(name[-1])]+=a['scale_mm']
            r=scope['steering'](d,offset,matrix,tilt);z=r.get('measurement',{})
            assert r['observed']and z['method']=='visible_sector'and z['sector_half_deg']<30.
            tests.append(dict(key=name,level=a['scale_mm'],relative=z['relative_deg'],uncertainty=z['sector_half_deg'],
                          method=z['method'],signal=canonical(r),matches_previous=a['signal']==canonical(r)))
        extent=float(np.ptp([x['relative']for x in tests]))
        rec=dict(case=tag,source=sha(ref),algorithm=sha(Path(__file__)),proposal=hashlib.sha256(s.encode()).hexdigest(),
           tested=len(tests),spread=extent,results=tests,uses_outcome_to_select=False,offline=True)
        write(out/(tag+'.json'),rec)
        print(tag,round(tests[0]['relative'],6),round(tests[0]['uncertainty'],6),round(extent,4),tests[0]['matches_previous'],flush=True)
if __name__=='__main__':assert __debug__;assess(Path(sys.argv[1]))
