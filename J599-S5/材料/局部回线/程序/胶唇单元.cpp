// Axisymmetric Q1 integration. Element order, quadrature, log-J penalty
// and derivatives match 轴对称.py. No assembly-specific fitted constants.
#include <cmath>
#include <algorithm>
#include <limits>
extern "C" double cells(int count, int full, double bulk, double local, const double *M, const double *W,
        const double *dv,const double *U,double *G,double *H,double *Js) {
    double total=0.;
    for(int k=0;k<count;k++){
        const double *u=U+k*8;
        double avg=0.,J[9],L[9],F[9][5];
        for(int q=0;q<9;q++){
            const double *m=M+(9*k+q)*40;
            const double w=W[k*9+q];
            for(int i=0;i<5;i++){
                double f=i==0||i==3||i==4?1.:0.;
                for(int j=0;j<8;j++)f+=m[i*8+j]*u[j];
                F[q][i]=f;
            }
            const double* f=F[q];
            double a=J[q]=f[4]*(f[0]*f[3]-f[1]*f[2]);
            if(!(a>0. && f[4]>0.))return std::numeric_limits<double>::infinity();
            if(full)Js[k*9+q]=a;
            avg+=a*w;
            double sum=0.;
            for(int i=0;i<5;i++)sum+=f[i]*f[i];
            double t=L[q]=std::log(a);
            total+=w*(.5*(sum-3.)-t+.5*local*t*t);
        }
        avg/=dv[k];
        total+=.5*bulk*(avg-1.)*(avg-1.)*dv[k];
        if(!full)continue;
        double *g=G+k*8,*h=H+k*64;
        double mean[8]={};
        for(int q=0;q<9;q++){
            const double *m=M+(9*k+q)*40;
            const double w=W[k*9+q];
            const double* f=F[q];
            const double det=f[0]*f[3]-f[1]*f[2];
            double d[5]={f[3]*f[4],-f[2]*f[4],-f[1]*f[4],f[0]*f[4],det};
            double K[5][5]={};
            K[0][3]=K[3][0]=f[4];K[1][2]=K[2][1]=-f[4];
            K[0][4]=K[4][0]=f[3];K[1][4]=K[4][1]=-f[2];
            K[2][4]=K[4][2]=-f[1];K[3][4]=K[4][3]=f[0];
            const double c=bulk*(avg-1.)+(local*L[q]-1.)/J[q];
            const double a=(1.+local*(1.-L[q]))/(J[q]*J[q]);
            double B[5][8]={};
            for(int i=0;i<5;i++){
                const double stress=w*(f[i]+c*d[i]);
                for(int j=0;j<8;j++){
                    g[j]+=m[i*8+j]*stress;
                    mean[j]+=w*d[i]*m[i*8+j];
                }
                for(int l=0;l<5;l++){
                    double t=w*((i==l?1.:0.)+a*d[i]*d[l]+c*K[i][l]);
                    for(int j=0;j<8;j++)B[i][j]+=t*m[l*8+j];
                }
            }
            for(int i=0;i<5;i++)for(int j=0;j<8;j++)for(int l=0;l<8;l++)h[8*j+l]+=m[8*i+j]*B[i][l];
        }
        for(int j=0;j<8;j++)for(int l=0;l<8;l++)h[8*j+l]+=bulk*mean[j]*mean[l]/dv[k];
    }
    return total;
}
extern "C" int lower(int n,int w,const int* order,const int* ptr,const int* indices,const double* x,double *band){
    for(int j=0;j<n;j++){
        int v=order[j];if(v<0)continue;
        for(int k=ptr[j];k<ptr[j+1];k++){
            int u=order[indices[k]];
            if(u<v || x[k]==0.)continue;
            if(u-v>=w)return -1;
            band[v*w+u-v]=x[k];
        }
    }
    return 0;
}
