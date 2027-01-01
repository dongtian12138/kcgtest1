"""连接界面实体核查。胶件、簧片不按刚体相交判定，避免把工作压缩量算成金属干涉。"""
from 实体库 import *
from j599.gauge import Clearance
def check(angles,output,body=True):
    rows=[]
    q=Clearance()
    socket=load('S20_housing')
    h=load('P26_housing')
    nut=load('P26_coupling_ring')
    paths={k:sha(components/(k+'.step')) for k in ('P26_housing','S20_housing','P26_coupling_ring')}
    archived=[]
    if '--resume' in sys.argv and output.is_file():
        previous=read(output)
        if previous['source']==paths:archived=previous['checks']
    def test(tag,solid,positive,**pose):
        if len(rows)<len(archived):
            prior=archived[len(rows)]
            assert prior['name']==tag and prior['expected_interference']==positive and prior['pose']==pose and prior['matched']
            assert (prior['overlap_mm3']>1.e-6)==positive
            rows.append(prior)
            print('resume',tag,pose,flush=True)
            return
        v=common(socket,solid)
        ok=(v>1.e-6 if positive else v<1.e-6)
        print(tag,pose,positive,round(v,8),ok,flush=True)
        rows.append(dict(name=tag,pose=pose,expected_interference=positive,overlap_mm3=v,matched=ok))
        temporary=output.with_suffix('.pending')
        dump(temporary,dict(source=paths,checks=rows))
        temporary.replace(output)
        assert ok
    for dep,theta,pos in [(4.1,0.,False),(4.1,.40,False),(4.1,.46,True),(4.1,72.,True),(6.,0.,False),(7.85,0.,False),
                          (S['shoulder'],0.,False),(S['shoulder']+.02,0.,True)]:
        if body:test('body_in_socket',axial(rotation(h,theta),-dep),pos,depth_mm=dep,yaw_deg=theta)
    for theta in angles:
        gap=[i for i in q.intervals(radians(theta)) if 8.<i[1]<15.10][-1]
        for inc in (-.028,.04,q.backlash-.03,q.backlash+.025):
            test('working_flanks',axial(rotation(nut,-theta),-gap[1]-inc),inc<0 or inc>q.backlash,
                 cw_deg=theta,sleeve_depth_mm=gap[1]+inc,shift_from_first_flank_mm=inc)
if __name__=='__main__':
    modes={'tight':[L['tight_nominal_deg']],'middle':[96.],'entry':[17.938]}
    arg=sys.argv[1] if len(sys.argv)>1 else 'tight'
    if arg=='all':
        for mode,angles in modes.items():
            check(angles,report/('实体接触_'+mode+'.json'),mode=='tight')
    else:
        check(modes[arg],report/('实体接触_'+arg+'.json'),arg=='tight')

