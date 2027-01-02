"""First record the actual branch values without changing its output.
Reconstructing a high measured depth does not identify the gate:
the control uses a sequence of lip observations in its own frame."""
from 进度 import *
from 续到撤手 import once
from 起扣复现 import pilot
def instrument(code):
    key='    ClearanceTurn channel(steering);'
    out=once(code,key,key+'''
    // Observer only: no influence on commanded speeds or on the guard.
    std::ofstream diagnostic_gate(std::string(log)+".gate",std::ios::binary);
    diagnostic_gate.exceptions(std::ios::badbit|std::ios::failbit);''')
    key='            if(reg.anchored&&!reg.active&&((mode==6&&support)||(mode==5&&test.active))){'
    return once(out,key,'''            if(delivered && mode==6){
                const auto& recorded=reg.model;
                const double line[]={
                    double(step),double(j),age,double(reg.anchored),double(reg.active),
                    double(flat),double(support),double(touch.useful),double(touch.lost),double(bridge.bad),
                    mark.advance,compression,double(repeated_support),double(unresolved_drive),mark.reject,
                    measured,mark.increment,trial.quant,projected,
                    recorded.risk[2],recorded.risk[1],recorded.risk[0],
                    recorded.side[2],recorded.side[1],recorded.side[0],
                    double(touch.positive),double(fresh_share),double(tripod::recontact),
                    double(bridge.band()),double(approach_window.crest)};
                diagnostic_gate.write((const char*)line,sizeof(line));
            }
'''+key)

def report(v,t,j):
    mode='gate_readback'
    top=Path('试段')/mode/f'{t}_{j}_{j}'
    p=D/v/top/'记录';f=O/v/top.with_suffix('.json');z=read(f)
    assert not z['score'] and not z['plan']['scored']
    assert all(k['rows']==k['common']>0 for k in z['streams'].values())
    src=(cmodel(v)/'finish/continuous.cpp').read_text()
    assert hashlib.sha256(instrument(src).encode()).hexdigest()==z['plan']['program']['program']
    assert 'if(unresolved_drive && repeated_support && !mark.reject &&'in src
    a=raw(p/'trace.csv.gate',30);b=pilot(v,p/'trace.csv.guard',78)
    assert len(a)==len(b)and np.array_equal(a[:,0],b[:,0])and np.all(a[:,1]==j)
    assert np.array_equal(a[1:,19:22],b[:-1,[60,59,58]])
    enabled=(a[:,3]>0)&(a[:,4]==0)&(a[:,5]>0)&(a[:,6]>0)&(a[:,7]>0)&(a[:,8]==0)&(a[:,9]==0)&((a[:,10]>=a[:,11])|(a[:,12]>0))
    risk=a[:,19:22];high=risk.max(1);spread=np.ptp(risk,axis=1);mean=risk.mean(axis=1)
    orig=enabled&(a[:,12]>0)&(a[:,13]>0)&(a[:,14]==0)&(a[:,15]>=a[:,11])&(mean>26.2)
    extra=enabled&(a[:,12]>0)&(a[:,14]==0)&(high>27.6)&(spread>4.)
    difference=extra&~orig
    def snapshot(i):
        return dict(step=int(a[i,0]),control_risk_N=risk[i].tolist(),after_update_N=b[i,[60,59,58]].tolist(),
          side_estimate_N=a[i,22:25].tolist(),mean_N=float(mean[i]),spread_N=float(spread[i]),
          anchored=bool(a[i,3]),active=bool(a[i,4]),flat=bool(a[i,5]),support=bool(a[i,6]),
          useful=bool(a[i,7]),lost=bool(a[i,8]),bad=bool(a[i,9]),advance_mm=float(a[i,10]),
          compression_threshold_mm=float(a[i,11]),repeated=bool(a[i,12]),unresolved=bool(a[i,13]),
          rejected=bool(a[i,14]),measured_mm=float(a[i,15]),last_increment_mm=float(a[i,16]),
          encoder_bin_mm=float(a[i,17]),projected_mm=float(a[i,18]),outer=bool(enabled[i]),
          existing=bool(orig[i]),suggested=bool(extra[i]))
    trips=np.flatnonzero(b[:,71]>0)
    now=int(trips[0])if len(trips)else len(a)-1
    indices=np.flatnonzero(difference)
    data=dict(v=v,t=t,j=j,official=False,changes_actions=False,source=sha(Path(__file__)),reader=sha(f),
        case=sha(O/v/'记录'/t/'整程.json'),observer=sha(p/'trace.csv.gate'),identical=z['streams'],
        n=len(a),outer=int(enabled.sum()),existing=int(orig.sum()),proposed=int(extra.sum()),
        additional=int(difference.sum()),longest_run_packets=int(max((len(r)for r in np.split(indices,np.where(np.diff(indices)!=1)[0]+1)),default=0)),
        first_additional=snapshot(indices[0])if len(indices)else None,
        lead_to_event_ms=float((a[now,0]-a[indices[0],0])/7.68)if len(indices)and len(trips) else None,
        event=bool(len(trips)),last=snapshot(now),final_100ms=[snapshot(i) for i in range(max(0,now-23),now+1)])
    write(O/v/'均载门控'/f'{t}_{j}.json',data)
    print(t,len(a),data['outer'],data['existing'],data['proposed'],data['lead_to_event_ms'],data['last'])
if __name__=='__main__':assert __debug__;report(sys.argv[1],sys.argv[2],int(sys.argv[3]))

def candidate(s):
    """Compare the proposed spread rule using only already delivered risk.
    Apply the same nominal tangential allocation in the same support state."""
    gate="""                        if(unresolved_drive && repeated_support && !mark.reject &&
                           measured>=compression && tripod::avg(e.risk)>26.2){"""
    old="                            const double alpha=std::clamp((tripod::avg(e.risk)-26.2)/(27.6-26.2),0.,1.);\n"
    new="""                        // Compare a peak-driven blend with the existing
                        // common-load blend under the same measured support.
                        const double risk_top=tripod::max3(e.risk);
                        const double alpha_common=unresolved_drive && repeated_support && !mark.reject &&
                            measured>=compression?std::clamp((tripod::avg(e.risk)-26.2)/(27.6-26.2),0.,1.):0.;
                        const double alpha_single=repeated_support && !mark.reject &&
                            risk_top-tripod::min3(e.risk)>4.?std::clamp((risk_top-27.6)/(29.-27.6),0.,1.):0.;
                        const double alpha=std::max(alpha_common,alpha_single);
                        if(alpha>0.){"""
    out=once(once(s,old,''),gate,new)
    assert out[out.index('                        // Keep the unloaded reference.'):]==s[s.index('                        // Keep the unloaded reference.'):]
    return out
