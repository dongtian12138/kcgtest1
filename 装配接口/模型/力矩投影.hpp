    // At the intersection of two obstacle facets, d(gap)/d(rotation)
    // may have a component parallel to the contact normal. This belongs
    // to the same normal constraint, not to a separate friction force.
    inline void normal_pitch(const mjModel* m,mjData* d,const mjContact& c,double pitch){
        if(mj_isSparse(m)||c.efc_address<0 || m->nv>64 ||
           m->body_weldid[m->geom_bodyid[c.geom[0]]]!=0)
            throw std::runtime_error("expected dense Jacobian and fixed socket");
        double rotation[3*64],spin[64];
        mj_jacBody(m,d,nullptr,rotation,m->geom_bodyid[c.geom[1]]);
        mju_mulMatTVec(spin,rotation,c.frame,3,m->nv);
        mju_addToScl(d->efc_J+c.efc_address*m->nv,spin,pitch,m->nv);
    }
