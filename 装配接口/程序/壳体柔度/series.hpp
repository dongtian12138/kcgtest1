    // Reduced energy of the two threaded shells with one common axial
    // compliance. Normal force units below are N, compressions are mm.
    // The diagonal point terms and the rank-one term are both positive.
    static constexpr double point_rate=J35_SITE_RATE,shell_rate=J35_BODY_RATE;
    static constexpr double turn_rate=12.*point_rate;
    double beta[capacity]{};
    double axial_resultant_N()const{
        double w=0.;
        for(int i=inside.end;i<elastic_start;i++){
            if(kind[i]==THREAD)
                w+=beta[i]*d->efc_force[d->contact[i].efc_address];
        }
        return .001*w;
    }
    struct Axial {
        double x=0.,prev=0.,residual=0.,scale=0.;
        bool ready=false;
        double update(double total,double max_response){
            // A scalar secular equation x - sum(beta * force(x)) = 0.
            const double delta=total-x;
            const double slope=ready&&std::abs(delta-residual)>1.e-12?
                (x-prev)/(residual-delta):1.;
            scale=std::clamp(slope,1./(1.+max_response),1.);
            ready=true;prev=x;residual=delta;
            x+=scale*delta;
            return x;
        }
    };
