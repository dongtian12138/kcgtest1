#pragma once
#include <algorithm>
#include <cstddef>
// Local D in mm, signed force per lip per MPa, tangent in N/(mm MPa).
// Pass the same accepted peak in every trial iteration. Commit returned peak
// only on acceptance. Include one double per aperture in reset/save/restore.
namespace lip_memory {
struct Response { double force, tangent, peak; };
inline Response trial(double D, double prior, double loading, double tangent,
                      const double* peak, const double* deficit,
                      int rows, int cols) {
    const double start=peak[0], end=peak[rows-1];
    if(D<=start)return {0.,0.,0.};
    double M=std::min(prior,end);
    if(D>=M)return {loading,tangent,std::min(D,end)};
    int k=std::min(rows-2,int(std::upper_bound(peak,peak+rows,M)-peak)-1);
    double w=(M-peak[k])/(peak[k+1]-peak[k]);
    double rate=(cols-1)/(M-start);
    double q=(D-start)/(M-start)*(cols-1);
    int i=std::min(cols-2,int(q));
    const double* r=deficit+k*cols+i;
    double a=(1.-w)*r[0]+w*r[cols], b=(1.-w)*r[1]+w*r[cols+1];
    return {loading-(a+(b-a)*(q-i)),tangent-(b-a)*rate,M};
}
} // namespace lip_memory
