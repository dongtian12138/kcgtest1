"""Fast algebra tests for P76, outside the closed-loop score.
Compile the two modified expressions from the frozen file, not a
hand-copied approximation. Test an independent least-squares solution."""
from 进度 import *
import ctypes,tempfile
def check(v):
    m=cmodel(v);specification=spec(v)
    for name in ('finish/continuous.cpp','control/wrench.hpp','finish/observer.hpp','control/load_guard.hpp'):
        assert sha(m/name)==specification['assembly'][name]
    text=(m/'finish/continuous.cpp').read_text()
    def part(lo,hi):
        assert text.count(lo)==1
        i=text.index(lo)
        return text[i:text.index(hi,i)]
    motion=part('        const double projected=std::max(0.,motion.seen','        if(mode==6)axial_relief=false;')
    control=part('                        if(unresolved_drive && repeated_support','                        // Keep the unloaded reference.')
    assert 'tripod::avg(e.side)'in control and 'std::clamp' in control
    original=(cmodel('P75')/'finish/continuous.cpp').read_text()
    # Only the two action calculations are different. Compare the
    # unchanged source after inverting the exact edit, byte for byte.
    clean=text.replace(motion,'').replace(control,'')
    clean=clean.replace('(repeated_support && (measured<compression || unresolved_drive))',
                        '(repeated_support && measured<compression)')
    clean=clean.replace('double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];',
                        'const double lift=-(2./3.)*rad*turning_speed*tripod::radius*inertial[k];')
    # Remove the added explanatory comment, not any statement.
    a='        // Is the nominal stroke compatible'
    assert clean.count(a)==1
    x=clean.index(a);y=clean.index('        if(mode==6)axial_relief=false;',x)
    assert all(row.strip().startswith('//')for row in clean[x:y].splitlines())
    assert clean[:x]+clean[y:]==original
    assert sha(cmodel('P75')/'control/load_guard.hpp')==sha(m/'control/load_guard.hpp')
    dims=next(row for row in (m/'finish/observer.hpp').read_text().splitlines()if row.startswith('inline constexpr double lead='))
    src='''#include "wrench.hpp"
namespace across {'''+dims+'''}
extern "C" void test(int n,const double* row,double* result){
    for(int i=0;i<n;++i,row+=17,result+=3){
        struct {double n,loading,seen;} motion{row[0],row[1],row[2]};
        struct {double increment,reject;} mark{row[3],row[4]};
        struct {double quant;} trial{row[5]};
        const bool repeated_support=row[6]!=0.;
        const double measured=row[7],compression=14.605-7.85;
        struct {tripod::W q{};} sensor;
        struct {tripod::W offset{};} channel;
        sensor.q[5]=row[8];
        struct {tripod::V risk,side;} e{{row[9],row[10],row[11]},{row[12],row[13],row[14]}};
'''+motion+'''
        result[0]=unresolved_drive;
        for(int k=0;k<2;++k){
            double lift=row[15+k];
'''+control+'''
            result[k+1]=lift;
        }
    }
}
'''
    rng=np.random.default_rng(7601);n=65536
    data=rng.random((n,17))
    data[:,0]=rng.choice([23,24,48,600],n)
    data[:,1]=rng.choice([-1.,0.,1.,3.],n)
    data[:,2]*=13.
    data[:,3]=.4*(data[:,3]-.5)
    data[:,4]=data[:,4]>.92
    data[:,5]=.1
    data[:,6]=data[:,6]>.2
    data[:,7]=6.5+data[:,7]
    data[:,8]=(2.*data[:,8]-1.)*np.pi
    data[:,9:12]=24.+6.*data[:,9:12]
    data[:,12:15]*=data[:,9:12]
    data[:,15:17]=data[:,15:17]-.5
    # Include exact bin, load, history and seal boundary values.
    data[:1024,:9]=[24.,0.,3.75,.1,0.,.1,1.,14.605-7.85,0.]
    data[:512,9:12]=26.2;data[512:1024,9:12]=27.6
    data[512:768,12:15]=17.
    out=np.empty((n,3))
    with tempfile.TemporaryDirectory(dir=D/v)as scratch:
        file=Path(scratch)/'check.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-march=native','-shared','-fPIC',
            '-I'+str(m/'control'),'-x','c++','-','-o',file],input=src.encode(),check=True)
        lib=ctypes.CDLL(str(file));ptr=np.ctypeslib.ndpointer('float64',flags='C_CONTIGUOUS')
        lib.test.argtypes=[ctypes.c_int,ptr,ptr];lib.test.restype=None
        lib.test(n,data,out)
    first=(data[:,0]>=24)&(data[:,1]>=0)&(data[:,3]<=.1)&(np.maximum(0.,data[:,2]-3.75)*(7.62/360.)<=data[:,3]+.1)
    assert np.array_equal(first,out[:,0])
    rms=data[:,9:12].mean(1)
    active=first & (data[:,6]>0.) & (data[:,4]==0.) & (data[:,7]>=14.605-7.85)&(rms>26.2)
    alpha=np.where(active,np.clip((rms-26.2)/(27.6-26.2),0.,1.),0.)
    # Independent inverse of the 3 x 2 matrix. The common component
    # is in its left nullspace. Test exact zero output for equal forces.
    phi=np.radians([60.,-60.,180.]);axes=np.column_stack((np.cos(phi),np.sin(phi)))
    body=np.linalg.lstsq(axes,data[:,12:15].T,rcond=None)[0].T
    c,s=np.cos(data[:,8]),np.sin(data[:,8])
    rotated=np.column_stack((body[:,0]*c-body[:,1]*s,body[:,1]*c+body[:,0]*s))
    expected=(1.-alpha[:,None])*data[:,15:]+.45*alpha[:,None]*rotated
    error=float(np.max(np.abs(expected-out[:,1:])))
    assert error<2.e-12 and np.array_equal(out[~active,1:],data[~active,15:])
    assert np.max(abs(out[512:768,1:]))<1.e-12
    r=dict(v=v,build=specification['root'],source=sha(Path(__file__)),compiled_snippet=hashlib.sha256(src.encode()).hexdigest(),
        compared_with='P75',unchanged_guard_header=True,unchanged_outside_edit=True,scored=False,
        samples=n,entered_branch=int(active.sum()),input_hash=hashlib.sha256(data.tobytes()).hexdigest(),
        max_difference_before_clip_mm_s=error,axes='nominal palm frame, variable wrist yaw',full_experiments=0)
    write(O/v/'控制式自检.json',r)
    print(n,r['entered_branch'],error)
if __name__=='__main__':assert __debug__;check(sys.argv[1])
