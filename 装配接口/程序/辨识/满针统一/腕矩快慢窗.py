"""Digitised dual-window readback. No from-tray verdict and no imported contact truth."""
from 进度 import *
from 接触扇区 import get
def moments(v,key,j):
    d=D/v/key/'记录'
    ref=next(x for x in lines(d/'trace.csv.qualification')if int(x['turn'])==j)
    low=next(x for x in lines(d/'trace.csv.preload')if int(x['turn'])==j)
    s=get(v,d/'trace.csv.sensing',14);m=s[s[:,1]==j]
    n=int(ref['approach_n']);assert 24<n<len(m)
    target=float(ref['required_Nm']);noise=(target-1.676)/(3.*np.sqrt(2.))
    bias=m[-24:,3].mean()-float(low['loaded_Nm'])
    reject=float(low['loaded_Nm']);g=m[-n:]
    q=m[:,3]-bias
    direct=q[1:]+10.8*np.diff(q)
    raw=direct[-n:];slow=q[-n:]
    cmd=-g[:,10];roll=-g[:,5]
    def rolling(x,k=12):return np.r_[np.zeros(k-1),np.convolve(x,np.ones(k)/k,'valid')]
    moving=np.r_[np.zeros(23,dtype=bool),np.minimum(cmd[23:]-cmd[:-23],roll[23:]-roll[:-23])>=.20-1e-8]
    check=np.where(moving,rolling(raw),rolling(slow))
    assert abs(check.max()-float(ref['approach_peak_Nm']))<1e-8
    peak=np.maximum.accumulate(check);fast=np.maximum(rolling(raw,6),raw-3*noise)
    delta=3*np.sqrt(2)*noise;recoil=fast>target+delta
    caught=peak>=target
    def at(ok):return int(np.flatnonzero(ok)[0])if np.any(ok)else None
    # Feedforward gate, not a claim that the contact or safety gates passed.
    high=fast>target
    result=dict(case=key,version=v,action=j,profile=sha(d.parent/'登记.json'),input=sha(d/'trace.csv.qualification'),
        packets=n,noise_Nm=noise,early=at(high),return_possible=at(recoil),confirmed=at(caught),n_early=int((recoil&~caught).sum()),
        raw12=rolling(raw).max(),slow12=rolling(slow).max(),eligible12=peak[-1],threshold=target,terminal24=reject,peak6=rolling(raw,6).max(),
        raw_max=raw.max(),delay=(np.argmax(rolling(slow))-np.argmax(rolling(raw)))/240.,
        pulse=int(ref['challenge_n']),work_J=float(ref['actual_work_J']),needed_J=float(ref['required_J']))
    print(v,j,np.round([result[k]for k in ('raw12','slow12','eligible12','peak6','terminal24')],4),[result[k]for k in ('early','return_possible','confirmed','n_early','pulse')])
    return result
def run():
    entries=[('P55','同抓/monotone_stop/support_view/C_L05_179_198',193),
          ('P57','同抓/continuous_drive+flank_span/indexed_span/C_L13_224_243',238),
          ('P56','试段/seal_mode/C_L01_178_198',193),
          ('P56','抵肩窗口/near/monotone_stop_direct_198',193)]
    write(O/'视觉落指/双窗回读.json',dict(script=sha(Path(__file__)),pilots=[moments(*a)for a in entries]))
if __name__=='__main__':assert __debug__;run()
