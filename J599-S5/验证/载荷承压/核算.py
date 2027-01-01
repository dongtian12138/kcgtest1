"""按完整轨迹分开核算承压、轴向传力和止转力矩。只读数据，不调用求解器。"""
from pathlib import Path
import argparse,csv,hashlib,json,math
from types import SimpleNamespace as Record
import numpy as np
HERE=Path(__file__).resolve().parent
EPS=1e-5
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def write(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=float)+'\n',encoding='utf8')
def check(ok,why):
    if not ok:raise ValueError(why)
def rowcsv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.12g')if isinstance(v,(float,np.floating))else v for k,v in row.items()})
def first(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0])if len(ix)else None
def last(mask):
    ix=np.flatnonzero(mask)
    return int(ix[-1])if len(ix)else None
def windows(x):
    return np.flatnonzero(np.diff(np.r_[False,x,False])).reshape(-1,2)
def moving(v,hz,ms):
    n=max(1,round(hz*ms/1000.))
    if n>len(v):return None,None
    sums=np.r_[0.,np.cumsum(v)]
    means=(sums[n:]-sums[:-n])/n
    i=int(np.argmax(means))
    return float(means[i]),i
def mean(v):
    return float(np.mean(v))
def maximum(v):
    return float(np.max(v))
def source(path,z):
    # Array hashes survive ZIP repacking and code-only changes to metadata.
    h=hashlib.sha256()
    for k in sorted(z):
        h.update(k.encode())
        h.update(np.ascontiguousarray(z[k]).tobytes())
    return dict(file=str(path),array_sha256=h.hexdigest())
class Study:
    def __init__(self,root,out):
        self.root=root;self.v=root/'验证';self.out=out
        self.g=read(root/'模型/spec.json')
        self.L=L=self.g['ratchet']
        check(L['profile']=='paired_crowned_ramps','需使用双配坡几何')
        self.r=L['radius'];self.ri=L['follower_ri'];self.b=L['follower_ro']-self.ri
        self.blend=L['crown_blend_deg'];self.land=L['crest_half_deg']
        self.w=L['half_width_deg'];self.limit=self.blend+self.land
        self.rmin=self.ri**2*math.radians(self.blend)/(4.*L['slope_mm_per_rad'])
        self.s=L['slope_mm_per_rad']
        self.foot=self.b*L['land_width_mm']
        self.ring_g=read(root/'模型/mass.json')['cad']['ring']['mass_g']
        d=read(self.v/'力学/承压与限位.json')
        self.E=d['material_inputs']['E_star_MPa']
        dim=d['dimensions']
        self.face=dim['front_area_mm2']
        self.groove=dim['groove_bearing_area_mm2']
        self.lip=dim['groove_lip_shear_area_mm2']
        self.key_h=dim['locating_key_flank_engaged_height_mm']
        self.key_r=L['key_inner']+self.key_h/2
        self.key_a=self.key_h*(L['key_station'][1]-L['key_station'][0])
        self.key_root=L['key_width']*(L['key_station'][1]-L['key_station'][0])
        hoop=math.radians(360.-L['snap_gap_deg'])-4.*math.asin(.5*L['keyway_width']/L['hub_radius'])
        self.snap_sigma=6.*(L['snap_r'][1]-L['snap_r'][0])/(hoop*L['hub_radius']*(L['snap_station'][1]-L['snap_station'][0])**2)
        self.records=[];self.groups=[];self.terminal=[];self.loads=[];self.cam=[]
        self.single=[];self.hertz=[];self.plane=[];self.branch=[];self.motion=[]
    def get(self,path):
        with np.load(self.v/path,allow_pickle=False)as f:r={k:f[k]for k in f.files}
        self.records.append(source(path,r))
        return r
    def load(self,path,code,kind,hz,force=None,sg=0):
        is3=kind=='3D';bare=force is not None
        f=self.get(path);z=f['trace']
        if is3:
            vals={str(k):v for k,v in zip(f['channels'],z.T)}
            t=vals['time_s']
            check(np.max(abs(np.diff(t)-1./hz))<1.e-9,path)
            if bare:
                vel=vals['play_rate_mm_s']
                a=vals['front_N'];p=vals['flat_N'];cam=vals['ramp_N']
                D=np.full(len(t),-2.);x=vals['play_mm']
                spin=vals['spin_rad'];angle=spin;phase=np.degrees(vals['phase_rad'])
                drive=vals['drive_Nm']
                total=-vals['resistance_Nm']
                m=np.where((p+cam)>EPS,total,0.)
                # Positive generalized slider force closes the front. Recover total rear thrust by m*a.
                # The first row lacks the previous velocity, so it stays outside force statistics.
                F=self.ring_g*1.e-6*np.r_[0.,np.diff(vel)]*hz-force+a
                if force>=0.:
                    check(max(abs(F[1:]))<1.e-5,'单插头前肩平衡')
                    F[:]=0.
                q=-np.sign(phase)*np.clip((np.abs(phase)-self.land)/self.blend,0.,1.)*self.s/self.r
                mask=(cam>EPS)&(p<EPS)
                if np.any(mask):
                    theory=cam*np.sqrt(1.+q*q)+q*m*1000./self.r
                    check(max(abs(F[mask]-theory[mask]))<1.e-4,'单插头轴向分解')
                mask=(cam<EPS)&(np.arange(len(t))>0)
                check(max(abs(F[mask]-p[mask]))<1.e-4,'单插头平地轴向')
                seat=np.zeros(len(t));thread=seat
                start,end=1,len(t)
                base=None
            else:
                meta=read((self.v/path).with_suffix('.json'))
                check(hashlib.sha256(z.tobytes()).hexdigest()==meta['trajectory_sha256'],'轨迹文件校验')
                a=vals['front_axial_N'];p=vals['rear_axial_N']-vals['ramp_axial_N']
                cam=vals['detent_contact_N'];F=vals['rear_axial_N']
                check(max(abs(vals['thrust_N']-p-a))<1.e-6,'前后平面未平衡')
                check(max(abs(vals['thrust_check_N']-a-p-cam))<1.e-6,'法向合力未平衡')
                D=vals['core_mm'];x=vals['x_mm']
                angle=vals['angle_rad'];spin=vals['spin_in_rad']
                phase=np.degrees(vals['cam_phase_rad'])
                drive=vals['input_Nm'];thread=vals['thread_N'];seat=vals['shoulder_N']
                m=vals['cam_Nm']+np.where(a<=EPS,vals['thrust_Nm'],0.)
                total=vals['cam_Nm']+vals['thrust_Nm']
                base=float(f['start_s'])
                start,end=0,len(t)
            peak=dict(front=a,pad=p,cam=cam,seat=seat,back=p+cam)
            fhz=hz
        else:
            t=z['t'];hz=1000
            meta=read((self.v/path).with_suffix('.json'))
            fhz=int(meta['hz'])
            check(np.max(abs(np.diff(t)-.001))<1.e-8,'同轴记录非毫秒均值')
            D=z['D'];x=z['setback'];a=z['normal_front'];cam=z['normal_cam'];p=z['normal_back']-cam
            F=z['back_axial_N'];angle=z['theta'];spin=angle
            phase=(np.degrees(angle)+self.L['phase_deg']+45.)%90.-45.
            drive=z['drive']*.001;thread=z['normal_thread'];seat=z['normal_seat']
            m=z['moment_back']*.001;total=(z['moment_back']+z['moment_front'])*.001
            peak={k:z['peak_'+k]for k in ('front','cam','seat','back')}
            base=4.484
            if bare:
                start=int(np.searchsorted(t,meta['window_start_s']+.001-1.e-9))
                end=int(np.searchsorted(t,meta['window_end_s']+1.e-9))
            else:start,end=0,len(t)
        check(np.min(p)>-1.e-6 and np.min(a)>-1.e-6 and np.min(cam)>-1.e-6,'出现负的法向力')
        check(np.max(abs(a*(p+cam)))<1.e-4,'前后同时承力')
        key=dict(source=kind,case=code,hz=fhz,record_hz=hz,force_N=force,direction=('CW'if sg>0 else'CCW')if bare else None)
        tr=Record(t=t,hz=hz,driver=f.get("waveform"),start=start,end=end,key=key,angle=angle,phase=phase,D=D,x=x,
            a=np.maximum(0.,a),p=np.maximum(0.,p),C=cam,F=F,spin=spin,seat=seat,thread=thread,
            torque=drive,m=np.abs(m),T=np.abs(total),peak=peak,T0=base,sg=sg,force=force)
        return tr
    def stats(self,tr,lo,hi,stage,lobe=None):
        check(hi>lo,(tr.key,stage,lo,hi))
        sl=slice(lo,hi)
        keys={**tr.key,'stage':stage,'lobe':lobe,'t0_s':tr.t[lo]-1./tr.hz,'t1_s':tr.t[hi-1],'span_ms':(hi-lo)*1000/tr.hz}
        row={**keys}
        for label,v in [('front',tr.a),('seat',tr.seat),('pad',tr.p),('cam',tr.C),('back',tr.p+tr.C),('back_axial',tr.F),
                        ('abs_drive_Nm',abs(tr.torque)),('abs_rear_Nm',tr.m),('abs_bearing_Nm',tr.T)]:
            u=v[sl]
            row[label+'_mean']=mean(u)
            row[label+'_p95']=float(np.percentile(u,95))
            row[label+'_sample_max']=maximum(u)
            if label in tr.peak:row[label+'_step_max']=maximum(tr.peak[label][sl])
            for ms in (2,5,10,20):
                row[f'{label}_max{ms}ms']=moving(u,tr.hz,ms)[0]
        row['front_active_ms']=np.sum(tr.a[sl]>EPS)*1000/tr.hz
        row['cam_active_ms']=np.sum(tr.C[sl]>EPS)*1000/tr.hz
        row['pad_active_ms']=np.sum(tr.p[sl]>EPS)*1000/tr.hz
        self.groups.append(row)
        # Means and finite-duration moving means only. No one-step maxima enter pressure screens.
        for term in ('mean','max10ms'):
            a,p,f,m=(row[k+'_'+term]for k in ('front','pad','back_axial','abs_rear_Nm'))
            if a is None:continue
            keyforce=1000.*m/self.key_r
            g=dict(**keys,metric=term,front_N=a,pad_N=p,rear_axial_N=f,rear_moment_Nm=m)
            for count in (4,2,1):
                g[f'front_sector{count}_MPa']=4.*a/(self.face*count)
                g[f'pad_{count}_MPa']=p/(self.foot*count)
            g.update(key_two_MPa=keyforce/(2.*self.key_a),key_one_MPa=keyforce/self.key_a,key_root_single_shear_MPa=keyforce/self.key_root,
                groove_uniform_MPa=f/self.groove,groove_quarter_MPa=4.*f/self.groove,
                tail_shear_uniform_MPa=f/self.lip,clip_bending_uniform_MPa=f*self.snap_sigma,clip_bending_quarter_MPa=4.*f*self.snap_sigma)
            self.loads.append(g)
        return row
    def cam_details(self,tr,lo,hi,number,sign):
        mask=np.arange(lo,hi)
        raw=tr.phase[mask]
        q=np.abs(raw)
        entering=(raw*sign<0.)
        S=self.land
        B=self.limit
        zone=np.full(len(q),'坡脚延伸',dtype='<U12')
        zone[(q<=self.w)&(q>B)]='直坡'
        zone[(q<=B)&(q>S)]='过渡'
        zone[q<=S]='平顶'
        for face in ('坡脚延伸','直坡','过渡','平顶'):
            for rise in ([True] if face=='平顶'else [True,False]):
                same=(zone==face)&((entering==rise)if face!='平顶'else True)
                side='中心'if face=='平顶'else('入坡侧' if rise else '出坡侧')
                for num,(left,right)in enumerate(windows(same),1):
                    idx=mask[left:right]
                    F=tr.C[idx]
                    if maximum(F)<EPS:continue
                    common=dict(**tr.key,lobe=number,side=side,face=face,fragment=num,t0_s=tr.t[idx[0]]-1./tr.hz,
                        t1_s=tr.t[idx[-1]],duration_ms=1000.*len(idx)/tr.hz,
                        active_ms=1000.*sum(F>EPS)/tr.hz,local_phase0_deg=raw[left],local_phase1_deg=raw[right-1],
                        N_mean=mean(F),N_sample_max=maximum(F),record_window='step' if tr.key['source']=='3D' else '1ms')
                    for w in (2,5,10,20):common[f'N_max{w}ms']=moving(F,tr.hz,w)[0]
                    self.cam.append(common)
                    # Simple Hertz applies only to the paired finite-curvature transition. Because
                    # effective radius varies with phase, average N/rho before taking a square root.
                    if face=='过渡':
                        v=np.abs(tr.phase[idx])
                        slope=self.s*np.clip((v-S)/self.blend,0.,1.)/self.ri
                        rho=self.rmin*(1.+slope*slope)**1.5
                        for mode in ('mean','max2ms','max5ms','max10ms'):
                            if mode=='mean':
                                block=np.arange(len(idx))
                            else:
                                ms=int(mode[3:-2]);value,pos=moving(F/rho,tr.hz,ms)
                                if pos is None:continue
                                block=np.arange(pos,pos+round(tr.hz*ms*.001))
                            w=idx[block]
                            effective=mean(F[block]/rho[block])
                            row={**tr.key,'lobe':number,'face':face,'side':side,'fragment':num,'metric':mode,
                                 't0_s':tr.t[w[0]]-1./tr.hz,'duration_ms':1000.*len(block)/tr.hz,
                                 'N_mean':mean(F[block]),'rho_min_mm':float(min(rho[block])),
                                 'rho_max_mm':maximum(rho[block]),'active_fraction':mean(F[block]>EPS)}
                            for n in (4,2,1):
                                val=math.sqrt(self.E*effective/(math.pi*n*self.b))
                                row[f'p0_{n}_MPa']=val
                                row[f'Tresca_{n}_MPa']=.6*val
                                row[f'half_line_p0_{n}_MPa']=val*math.sqrt(2.)
                            self.hertz.append(row)
                    if face in ('直坡','平顶'):
                        # Use a central, finite overlap band. Endpoints can have vanishing nominal area.
                        v=np.abs(tr.phase[idx])
                        fraction=(v-B)/(self.w-B)if face=='直坡'else (S-v)/S
                        area0=self.foot if face=='平顶'else self.b*self.r*math.radians(self.w-B)*math.hypot(1.,self.s/self.r)
                        central=(fraction>=.25)&(fraction<=.75)if face=='直坡'else fraction>=.5
                        for m,(a,b) in enumerate(windows(central),1):
                            ix=np.arange(a,b)
                            if maximum(F[ix])<EPS:continue
                            qv=F[ix]/(area0*fraction[ix])
                            self.plane.append(dict(**tr.key,lobe=number,side=side,face=face,fragment=num,piece=m,
                                duration_ms=1000.*len(ix)/tr.hz,mean_area_per_track_mm2=mean(area0*fraction[ix]),
                                normal_mean_N=mean(F[ix]),p4_MPa=mean(qv)/4.,p2_MPa=mean(qv)/2.,p1_MPa=mean(qv),
                                p4_max2ms_MPa=moving(qv/4.,tr.hz,2.)[0]))
    def peaks(self,tr,lo,hi,sign,reference):
        if hi<=lo:return 0
        index=np.arange(len(tr.t))
        keys=np.floor((np.degrees(tr.spin)+self.L['phase_deg']+45.)/90.).astype(int)
        active=(index>=lo)&(index<hi)&(tr.C>EPS)
        ordered=[]
        for ix in np.unique(keys[active]):
            hit=np.flatnonzero(active&(keys==ix))
            ordered.append((int(hit[0]),int(hit[-1])+1,int(ix)))
        for n,(a,b,ix)in enumerate(sorted(ordered),1):
            r=self.stats(tr,a,b,'后凸面',n)
            self.cam_details(tr,a,b,n,sign)
            self.motion.append(dict(**tr.key,lobe=n,cycle_index=ix,entry_degrees=reference[a],end_degrees=reference[b-1],
              t0_s=tr.t[a]-1./tr.hz,duration_ms=1000.*(b-a)/tr.hz,
              active_ms=r['cam_active_ms'],normal_mean_N=r['cam_mean'],normal_step_peak_N=r['cam_step_max'],
              max10ms_normal_N=r['cam_max10ms'],axial_back_mean_N=r['back_axial_mean'],
              axial_back_max10ms_N=r['back_axial_max10ms'],rear_moment_max10ms_Nm=r['abs_rear_Nm_max10ms'],
              max10ms_pad_N=r['pad_max10ms'],moment_sample_peak_Nm=r['abs_rear_Nm_sample_max']))
        return len(ordered)
    def bare(self,tr):
        lo,hi=tr.start,tr.end
        angle=np.degrees(tr.spin*tr.sg)
        n=self.peaks(tr,lo,hi,tr.sg,angle-angle[lo])
        r=self.stats(tr,lo,hi,'单头整周')
        # Far from any lobe. Use only actual phase, never a predicted torque peak.
        sample=np.arange(lo,hi)
        flat=sample[abs(tr.phase[sample])>=15.]
        entries=[row for row in self.hertz if row['side']=='入坡侧' and row['metric']=='mean' and
                 all(row[name]==value for name,value in tr.key.items())]
        p4=float(np.median([row['p0_4_MPa']for row in entries]))if entries else None
        self.single.append(dict(**tr.key,median_rise_blend_p4_MPa=p4,
              median_rise_blend_p1_MPa=(2.*p4 if p4 is not None else None),turn_deg=angle[hi-1]-angle[lo],features=n,
             quiet_front_mean_N=mean(tr.a[flat]),quiet_pad_mean_N=mean(tr.p[flat]),quiet_pad_p95_N=np.percentile(tr.p[flat],95),
             quiet_abs_moment_Nm=mean(tr.T[flat]),pad_sample_max_N=r['pad_sample_max'],
             ramp_sample_max_N=r['cam_sample_max'],ramp_integration_peak_N=r['cam_step_max'],
             pad_max10ms_N=r['pad_max10ms'],ramp_max10ms_N=r['cam_max10ms'],
             back_axial_max10ms_N=r['back_axial_max10ms'],rear_max10ms_Nm=r['abs_rear_Nm_max10ms'],
             reaction_sample_peak_Nm=r['abs_bearing_Nm_sample_max'],back_total_integration_peak_N=r['back_step_max']))
    def mated(self,tr):
        t=tr.t;idx=np.arange(len(t))
        e=lambda dt:int(np.searchsorted(t,tr.T0+dt+1.e-10,side='right'))
        turn=e(.19); hold=e(.37); end=e(.60); rev=e(.77)
        seat=first(tr.seat>EPS)
        tail=last(tr.thread>EPS)
        back=np.degrees(tr.angle[rev-1]-tr.angle)
        def stage(a,b,label):
            if a is not None and b is not None and a<b:return self.stats(tr,a,b,label)
        k=first((idx>=rev)&(back>=5.))
        if k is None:k=len(t)
        if seat is not None:
            i=first((idx<seat)&(tr.angle>=tr.angle[seat]-math.radians(5.)))
            stage(i,seat,'抵肩前末5度')
            stage(seat,turn,'抵肩后继续加拧')
        stage(turn,hold,'驱动卸载过渡')
        H=stage(hold,end,'零驱动保持')
        U=stage(rev,k,'起松首5度')
        peak=rev+int(np.argmax(abs(tr.torque[rev:k])))
        stage(rev,peak+1,'起松到驱动峰')
        prestop=tr.a[max(seat-1,0)]if seat is not None else None
        report=dict(**tr.key,first_seat_s=t[seat] if seat is not None else None,
            front_preseat_record_N=prestop,front_last_drive_N=tr.a[turn-1],
            front_at_end_minus_before_N=tr.a[turn-1]-prestop if prestop is not None else None,
            extra_handle_deg=np.degrees(np.interp(tr.T0+.19,np.arange(len(tr.driver))*.001,tr.driver[:,4])-np.interp(t[seat],np.arange(len(tr.driver))*.001,tr.driver[:,4]))if seat is not None else None,
            extra_ring_deg=np.degrees(tr.angle[turn-1]-tr.angle[seat])if seat is not None else None,
            preload_drive_peak_Nm=maximum(tr.torque[:hold]),front_hold_mean_N=H['front_mean'],
            seat_hold_mean_N=H['seat_mean'],drive_hold_abs_max_Nm=H['abs_drive_Nm_sample_max'],
            break_drive_peak_sample_Nm=abs(tr.torque[peak]),break_peak_s=t[peak],break_peak_angle_deg=back[peak],
            front_at_drive_peak_N=tr.a[peak],back_at_drive_peak_N=tr.F[peak],cam_at_drive_peak_N=tr.C[peak],
            front_first5_mean_N=U['front_mean'],start_to_5deg_ms=U['span_ms'])
        if tail is not None and tail>=rev:
            stage(rev,tail+1,'配接旋松至末牙')
            for l,h,txt in [(70,88,'早段70到88度'),(140,160,'中段140到160度'),(235,265,'后段235到265度')]:
                w=(idx>=rev)&(idx<=tail)&(back>=l)&(back<h)
                if np.any(w):stage(first(w),last(w)+1,txt)
            report['loaded_features']=self.peaks(tr,rev,tail+1,-1,back)
            stage(tail+1,len(t),'末牙后')
        self.terminal.append(report)
    def branches(self,case):
        folder=Path('同轴/末段')
        a=self.get(folder/f'{case}_分支.npz')
        meta=read(self.v/folder/f'{case}_分支.json')
        for m in meta['branches']:
            d=a[m['variant']]
            t=d['t'];h=(t>4.854+1.e-10)&(t<=5.084+1.e-10)
            check(h.sum()==230 and np.max(abs(d['drive'][h]))<1.e-8,m['variant'])
            peak=maximum(d['normal_front']);avg=mean(d['normal_front'][h])
            self.branch.append(dict(case=case,variant=m['variant'],seated=m['shoulder_reached'],
                extra_handle_deg=m['handle_added_after_seat_deg'],extra_ring_deg=m['ring_added_after_seat_deg'],
                peak_drive_Nm=m['drive_peak_Nm'],breakaway_Nm=m['breakaway_Nm'],
                hold_front_N=avg,hold_seat_N=mean(d['normal_seat'][h]),peak_front_record_1ms_N=peak,
                hold_front_mean_MPa=avg/self.face,hold_front_quarter_MPa=4.*avg/self.face))
    def explain(self):
        lines=[]
        def add(x=''):lines.append(x)
        def num(x,n=2):return '—' if x is None else f'{x:.{n}f}'
        def group(collection,**keys):
            return [v for v in collection if all(v.get(k)==u for k,u in keys.items())]
        def one(collection,**keys):return next(iter(group(collection,**keys)),{})
        def stage(code,name,kind='3D'):
            return one(self.groups,source=kind,case=code,stage=name)
        add('# 从记录载荷核算承压')
        add()
        add('以下读数来自本包留存的仿真记录。接触件数量按 A 空孔、B 仅装插孔、C 满针区分。压力按名义几何折算，可用于识别偏载风险。样件各点真实受力、材料、镀层和耐久性尚未测定。')
        add()
        add('## 前挡肩与附加预紧')
        add()
        add('螺套内唇压住的前挡肩与插头抵住插座的金属止口是两处不同界面。保持段取 4.854–5.084 s，外驱扭矩已归零。末五度按螺母实际转角选取。追加角止于手柄前进结束。')
        add()
        add('| 三维配置 | 抵肩前末 5° 前肩均力 N | 抵肩后手柄 / 螺母追加角 ° | 保持前肩 / 止口均力 N | 前肩整环 / 仅一象限 MPa | 起松首 5° 驱动峰 N·m | 峰时前肩 / 后止推轴向力 N |')
        add('|---|---:|---:|---:|---:|---:|---:|')
        for q in group(self.terminal,source='3D'):
            c=q['case'];n=q['front_hold_mean_N'];pre=stage(c,'抵肩前末5度')
            add(f"| {c} | {num(pre.get('front_mean'))} | {num(q['extra_handle_deg'])} / {num(q['extra_ring_deg'],3)} | {n:.2f} / {q['seat_hold_mean_N']:.2f} | {n/self.face:.2f} / {4*n/self.face:.2f} | {q['break_drive_peak_sample_Nm']:.3f} | {q['front_at_drive_peak_N']:.2f} / {q['back_at_drive_peak_N']:.2f} |")
        add()
        for c in 'ABC':
            x=one(self.terminal,case=c,source='3D');z=one(self.terminal,case=c,source='同轴')
            if x and z and z['front_hold_mean_N']>0.:
                x['_comparison']=100.*(x['front_hold_mean_N']/z['front_hold_mean_N']-1.)
        q=max((r for r in self.terminal if '_comparison'in r),key=lambda p:abs(p['_comparison']),default=None)
        if q:
            z=one(self.terminal,case=q['case'],source='同轴')
            add(f"保持前肩均力的相对差异以 {q['case']} 最大。三维 {q['front_hold_mean_N']:.2f} N，同轴 {z['front_hold_mean_N']:.2f} N，差 {q['_comparison']:+.1f}%。同一配置的起松首五度驱动峰分别为 {q['break_drive_peak_sample_Nm']:.3f} 和 {z['break_drive_peak_sample_Nm']:.3f} N·m。两套求解的预紧分配需要分别保留。")
            add()
        branch=group(self.branch,variant='实际抵肩后手柄加5度')
        if branch:
            add('同轴另从相同 4 s 分支状态改成实际抵肩后手柄只加 5°。A、B、C 保持期前肩均力依次为 '+ '、'.join(num(q['hold_front_N'])for q in branch)+' N。手柄限角、限矩和实际螺母角见[分支记录](同轴预紧分支.csv)。')
            add()
        add('## 旋松时的后平面、止转键与挡圈')
        add()
        add('每段均值按时间累计。10 ms 取该段内最大的连续窗口均值，单步峰单列，各列可以出现在不同时间。键侧力按静止环实际承受的后止推力矩计算，起松手柄扭矩不直接压到止转键。')
        add()
        add('| 三维配置 | 后平面 70°–88° 均力 N | 140°–160° 均力 N | 后平面 10 ms / 步峰 N | 后平面四处均压 MPa | 双键 / 单键 MPa | 槽壁 / 挡圈弯曲 MPa |')
        add('|---|---:|---:|---:|---:|---:|---:|')
        for c in 'ABC':
            row=one(self.loads,stage='配接旋松至末牙',source='3D',case=c,metric='max10ms')
            p=stage(c,'配接旋松至末牙')
            if row:
                add(f"| {c} | {num(stage(c,'早段70到88度').get('pad_mean'))} | {num(stage(c,'中段140到160度').get('pad_mean'))} | {row['pad_N']:.2f} / {p['pad_sample_max']:.2f} | {row['pad_4_MPa']:.2f} | {row['key_two_MPa']:.2f} / {row['key_one_MPa']:.2f} | {row['groove_uniform_MPa']:.2f} / {row['clip_bending_uniform_MPa']:.2f} |")
        add()
        add(f"前肩全环面积 {self.face:.3f} mm²，后平地每处完整平顶 {self.foot:.3f} mm²，静止环单键侧投影 {self.key_a:.4f} mm²，槽后壁有效面积 {self.groove:.3f} mm²。表中压力使用各自的 10 ms 平均载荷。挡圈按实际轴向拉力、沿整圈均布和全径向悬臂估算。[偏载情景](前肩与静环承压.csv)另列仅四分之一周长承力时的结果。安装张圈的[钳孔弯曲](../力学/挡圈装拆复核.json)属于不同工况，不直接叠加。")
        add()
        add('每个 [凸面事件](凸面事件.csv)按局部支持面相位单独分组。前挡肩保持力、后平地回拉与凸面法向力来自不同载荷路径。后平面峰可能早于第一处凸面，不能作为凸面压力代入。')
        add()
        add('## 过坡载荷和局部弯曲面')
        add()
        add('按实际相位周期分组，只要求仍有工作牙接触。下表的力涵盖一次凸面通过，曲面数据只取入坡一侧最长的连续过渡段。过渡段很短时只表征该瞬态的弹性等效量。')
        add()
        add('| 三维配置与次序 | 整次法向均值 / 10 ms / 步峰 N | 入坡过渡 ms | 过渡均力 N | 4 / 2 / 1 条等效中心压力 MPa | 4 / 2 / 1 条 Tresca 指标 MPa |')
        add('|---|---:|---:|---:|---:|---:|')
        for v in group(self.motion,source='3D'):
            if v['case'] not in ('A','B','C'):continue
            p=max(group(self.hertz,case=v['case'],source='3D',lobe=v['lobe'],side='入坡侧',metric='mean'),key=lambda q:q['duration_ms'],default={})
            pressure=' / '.join(num(p.get(f'p0_{n}_MPa'),0)for n in (4,2,1))
            shear=' / '.join(num(p.get(f'Tresca_{n}_MPa'),0)for n in (4,2,1))
            add(f"| {v['case']} · {v['lobe']} | {v['normal_mean_N']:.2f} / {num(v['max10ms_normal_N'])} / {v['normal_step_peak_N']:.2f} | {num(p.get('duration_ms'))} | {num(p.get('N_mean'))} | {pressure} | {shear} |")
        add()
        add('圆滑过渡按相位计算两个曲面的合成曲率，直坡、平顶与坡脚延伸区均不套用赫兹线接触。额定条件未知，保留四条均分、两条承力和一条偏载的假设。用整段平均 N/ρ 求中心压力的均方根等效值，未把积分峰当持续载荷。')
        add()
        add(f"线长 b = {self.b:.2f} mm，等效弹性模量 E* = {self.E/1000.:.2f} GPa。内缘半径 r = {self.ri:.2f} mm，ρ = {self.rmin:.4f} × (1 + q²)^(3/2) mm，q 为该相位的轴向梯度除以 r。按 n 条分担，p₀ = √[E* × 平均(N/ρ) / (π n b)]，Tresca 指标约为 0.60 p₀。这里的 N 已是轨迹中的模型法向力，不再乘爬坡放大系数。若线长减半，p₀ 还会增至 √2 倍。")
        add()
        add('参照[剑桥线接触公式](https://teaching.eng.cam.ac.uk/system/files/3c8_2022_exam_withanswers.pdf#page=7)，计算假设均质弹性体，未解镀层、局部塑性、摩擦剪应力、边角与冲击波。可与[原设计假设及材料例值](../几何/结构与装拆.md)比较。240 MPa 和 503 MPa 是不同铝材与不同统计口径的参考值。须以 Tresca 指标比较同一参考材料，不宜直接比较法向压力和拉伸屈服值。材料强度与允许扭矩不能由该结果认证。')
        add()
        crests=group(self.hertz,source='3D',case='C',side='入坡侧',metric='mean')
        if crests:
            c=max(crests,key=lambda item:item['p0_4_MPa'])
            add(f"满针入坡过渡中，按整段等效压力最高的一段，四条均载的 Tresca 指标约 {c['Tresca_4_MPa']:.0f} MPa，若单条承载则约 {c['Tresca_1_MPa']:.0f} MPa。该段仅持续 {c['duration_ms']:.2f} ms，需另验实际分载、接触层和局部压痕。")
            add()
        add('## 单插头重拉')
        add()
        add('| 来源 | 施加拉力 N | 方向 | 平地远离凸面均力 N | 凸面 10 ms / 内步峰 N | 后侧总法向内步峰 N | 反力矩记录峰 N·m | 曲面 4 / 1 条 MPa |')
        add('|---|---:|---|---:|---:|---:|---:|---:|')
        for q in self.single:
            if q['force_N']>-20:continue
            add(f"| {q['source']} {q['hz']} Hz | {-q['force_N']:.0f} | {q['direction']} | {q['quiet_pad_mean_N']:.2f} | {num(q['ramp_max10ms_N'])} / {q['ramp_integration_peak_N']:.2f} | {q['back_total_integration_peak_N']:.2f} | {q['reaction_sample_peak_Nm']:.4f} | {num(q['median_rise_blend_p4_MPa'],0)} / {num(q['median_rise_blend_p1_MPa'],0)} |")
        add()
        add('平地稳态采用相位离凸面中心至少 15° 的记录。曲面压力取各入坡过渡连续段等效值的中位数。后侧总法向内步峰包括过顶后的重新贴合，可能远高于凸面持续受力。[单插头载荷](单插头载荷.csv)同时含轻推、轻拉和空转。CW 表示从电缆端看顺时针。')
        add()
        add('## 如何复核')
        add()
        add('在交付根目录执行 `python3 -B 验证/载荷承压/核算.py`，只需 Python 和 NumPy。脚本重读 [31 个记录的数组摘要](载荷复核.json)对应的源文件，重写本目录表格和本文。')
        add()
        add('- 三维读取每步记录。前肩为 `front_axial_N`，后平面为 `rear_axial_N − ramp_axial_N`，两者之和须等于 `thrust_N`。凸面法向用 `detent_contact_N`，不能与轴向力混用。单头轴向合力用螺套质量、滑移速度差、已知轴向力和前肩力复原，去掉缺少上一步速度的首帧。')
        add('- 同轴记录按 1 ms 求均值，`normal_back − normal_cam` 才是后平面均力。独立内步峰使用 `peak_*`。后平面的内步峰无法由两个不同时间的极值相减获得，留空。各面归类用同轴记录的末端相位，跨界处可能有一个记录间隔的误差。')
        add('- [分段载荷](整程分段载荷.csv)按各自真实记录率取最近整步。mean 是含零值的窗口时间平均，sample_max 是记录峰，step_max 是可取得的内步峰，max2ms 至 max20ms 是对应窗口的最大滑动均值。力用 N，力矩用 N·m。时间窗放不下时留空。')
        add('- [分面载荷](分面法向载荷.csv)区分直坡、过渡和平顶。[曲面压力](曲面等效线压力.csv)的滑窗按 N/ρ 最大值选取。[直坡与平顶](直坡与平顶承压.csv)只取等坡重合宽度的 25%–75% 或平顶重合宽度至少一半，避开理想棱边的零面积奇异点。这些是筛查窗口，不能证明边缘没有应力集中。')
        (self.out/'说明.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    def run(self):
        self.out.mkdir(exist_ok=True,parents=True)
        for code in 'ABC':
            self.mated(self.load(Path(f'三维/{code}_7680.npz'),code,'3D',7680))
            self.mated(self.load(Path(f'同轴/{code}_同轴.npz'),code,'同轴',1000))
            self.branches(code)
        for sign,name in [(1,'CW'),(-1,'CCW')]:
            for force in (0,5,-3,-25):
                for hz in (7680,15360):
                    p=Path(f'单插头三维/{force:+d}N_{name}_{hz}.npz')
                    self.bare(self.load(p,'单头','3D',hz,force,sign))
            for force in (-20,-25,-30):
                p=Path('同轴/单插头')/(f'{force:+d}N_'+('顺' if sign>0 else '逆')+'.npz')
                self.bare(self.load(p,'单头','同轴',1000,force,sign))
        for stem,rows in [('整程分段载荷',self.groups),('前肩与静环承压',self.loads),('预紧与起松',self.terminal),('同轴预紧分支',self.branch),
             ('凸面事件',self.motion),('分面法向载荷',self.cam),('曲面等效线压力',self.hertz),('直坡与平顶承压',self.plane),('单插头载荷',self.single)]:
            if rows:rowcsv(self.out/(stem+'.csv'),rows)
        write(self.out/'载荷复核.json',dict(inputs=self.records,geometry=dict(front_area_mm2=self.face,single_landing_mm2=self.foot,paired_radius_min_mm=self.rmin,E_star_MPa=self.E,
             key_area_mm2=self.key_a,groove_area_mm2=self.groove,tail_lip_root_area_mm2=self.lip,clip_bending_MPa_per_N=self.snap_sigma),
             stages=len(self.groups),cam_events=len(self.motion),pressure_windows=len(self.hertz),rate_units='Hz',trigger_N=EPS,
             notice='三维按记录步，独立同轴按 1 ms 均值及另存的内部极值，不以冲击代替准静态。'))
        self.explain()
        print(len(self.records),'traces,',len(self.groups),'stages,',len(self.motion),'lobe windows')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parents[1])
    parser.add_argument('--dest',type=Path,default=HERE)
    args=parser.parse_args()
    Study(args.root,args.dest).run()
