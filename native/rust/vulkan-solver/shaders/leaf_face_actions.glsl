// SPDX-License-Identifier: AGPL-3.0-only
// The normal-flow rating and specified discharge use the same bounded
// Newton updates as the primal, including the critical branch. Only
// the boundary law needs a local Jacobian (h, u, v, boundary value).
struct Rating {
    dvec4 mass,momentum,lateral;
};
Rating ratingPartials(int kind,double controlValue,double side,dvec3 inside) {
    dvec4 par=dvec4(0.,0.,0.,1.);
    double h=inside.x,wave=sqrt(G*h);
    dvec4 dh=dvec4(1.,0.,0.,0.),du=dvec4(0.,side,0.,0.);
    dvec4 dw=wave>0.0LF?0.5LF*G/wave*dh:dvec4(0.);
    double u=side*inside.y;
    if(kind==4) {
        double characteristic=u-2.0LF*wave;
        dvec4 di=du-2.0LF*dw;
        double c=positiveRoot(G*controlValue);
        dvec4 dc=(c/(3.0LF*controlValue))*par;
        if(characteristic < -c) {
            if(-0.5LF*characteristic>=c) {c=-0.5LF*characteristic;dc=-0.5LF*di;}
            for(int j=0;j<6;j++) {
                double speed=G*controlValue/(c*c);
                dvec4 ds=G/(c*c)*par-2.0LF*speed/c*dc;
                double slope=2.0LF+2.0LF*speed/c;
                double change=(2.0LF*c-speed+characteristic)/slope;
                dvec4 dslope=2.0LF/c*(ds-speed/c*dc);
                dc-=(2.0LF*dc-ds+di-change*dslope)/slope;
                c-=change;
            }
        }
        h=c*c/G;dh=2.0LF*c/G*dc;
        u=controlValue/h;
        return Rating(side*par,2.0LF*u*par+(G*h-u*u)*dh,dvec4(0.));
    }
    if(h<=0.0LF) return Rating(dvec4(0.),dvec4(0.),dvec4(0.));
    if(u<wave) {
        double characteristic=u+2.0LF*wave;
        dvec4 di=du+2.0LF*dw;
        if(characteristic<=0.0LF) {u=0.0LF;du=dvec4(0.);}
        else {
            double c=0.5LF*characteristic;
            dvec4 dc=0.5LF*di;
            const double gradient=1.33333337306976318359375LF;
            for(int j=0;j<5;j++) {
                double speed=ratingSpeed(c,controlValue);
                dvec4 ds=speed/controlValue*par+gradient*speed/c*dc;
                double slope=2.0LF+gradient*speed/c;
                double change=(speed+2.0LF*c-characteristic)/slope;
                dvec4 dslope=gradient/c*(ds-speed/c*dc);
                dc-=(ds+2.0LF*dc-di-change*dslope)/slope;
                c-=change;
                if(c<characteristic/3.0LF) {c=characteristic/3.0LF;dc=di/3.0LF;}
            }
            h=c*c/G;dh=2.0LF*c/G*dc;
            u=max(0.0LF,characteristic-2.0LF*c);
            du=u>0.0LF?di-2.0LF*dc:dvec4(0.);
        }
    }
    dvec4 flow=side*(u*dh+h*du);
    return Rating(flow,(u*u+G*h)*dh+2.0LF*h*u*du,inside.z*flow+dvec4(0.,0.,side*h*u,0.));
}
struct Side {
    dvec3 q;
    dvec4 grad;
    double bed;
};
Side readSide(int f,int k,int side,bool tangent) {
    dvec4 dx=fieldAt(tangent?ASX:SX,k),dy=fieldAt(tangent?ASY:SY,k);
    return Side(stateAt(tangent?AMID:MID,k),
        d[GEOM+(2+2*side)*M+f]*dx+d[GEOM+(3+2*side)*M+f]*dy,
        d[(tangent?ABED:BED)+k]);
}
dvec3 tangentCut(Side a,Side v,double rise,double drise,int axis) {
    double jump=a.grad.x-a.grad.y,h=a.q.x+jump;
    double dj=v.grad.x-v.grad.y;
    double depth=h>max(0.0LF,rise)?v.q.x+dj-(rise>0.0LF?drise:0.0LF):0.0LF;
    dvec2 u=dvec2(0.);
    if(h>DRY && a.q.x>DRY) {
        dvec2 value=(a.q.yz+(a.q.x-jump)*a.grad.zw)/a.q.x;
        u=(v.q.yz+(v.q.x-dj)*a.grad.zw+(a.q.x-jump)*v.grad.zw-v.q.x*value)/a.q.x;
    }
    return dvec3(depth,axis==0?u:u.yx);
}
double forceAction(Side a,Side v,double h,double dh) {
    return G*(h*dh-v.grad.x*(a.q.x+a.grad.x-0.5LF*a.grad.y)-a.grad.x*(v.q.x-0.5LF*v.grad.y));
}
Side pullCut(Side a,double rise,int axis,dvec3 seed,double pressure,out double drise) {
    double jump=a.grad.x-a.grad.y,h=a.q.x+jump;
    dvec2 u=dvec2(0.);
    double depth=h>max(0.0LF,rise)?seed.x:0.0LF;
    drise=rise>0.0LF?-depth:0.0LF;
    Side v=Side(dvec3(depth,0.,0.),dvec4(depth,-depth,0.,0.),0.0LF);
    if(h>DRY && a.q.x>DRY) {
        dvec2 value=(a.q.yz+(a.q.x-jump)*a.grad.zw)/a.q.x;
        u=(axis==0?seed.yz:seed.zy)/a.q.x;
        v.q.x+=dot(u,a.grad.zw-value);
        v.q.yz=u;
        v.grad.xy+=dot(u,a.grad.zw)*dvec2(-1.,1.);
        v.grad.zw=(a.q.x-jump)*u;
    }
    v.q.x-=G*pressure*a.grad.x;
    v.grad.xy+=G*pressure*dvec2(-(a.q.x+a.grad.x-0.5LF*a.grad.y),0.5LF*a.grad.x);
    return v;
}
void storeSide(int f,int side,Side v) {
    int base=ATRACE+side*8*M;
    putFlux(base,f,v.q);d[base+3*M+f]=v.bed;
    putFlux(base+4*M,f,v.grad.xyz);d[base+7*M+f]=v.grad.w;
}

// Gather both signs of each accepted face change. The cumulative volume
// is positive from left to right, independent of the cell orientation.
dvec3 acceptedSeed(int f,out dvec2 pressure) {
    dvec3 v=dvec3(d[AVOL+f],0.,0.);
    pressure=dvec2(0.);
    double span=DT*d[GEOM+f];
    for(int t=0;t<2;t++) {
        int i=indices[(t==0?LEFT:RIGHT)+f];
        if(i<0) continue;
        double change=t==0?-1.0LF:1.0LF;
        dvec3 cell=stateAt(AFIRST,i)/d[AREA+i];
        v+=change*cell;
        pressure[t]=-change*span*cell[1+indices[AXIS+f]];
        if(f>=INTERIOR) {
            double inflow=change*d[FACES+f];
            if(inflow>0.0LF) v.x+=change*d[ATOTAL+2*p.n+i];
            if(inflow<0.0LF) v.x-=change*d[ATOTAL+3*p.n+i];
        }
    }
    return v*span;
}
void actionLimit(int k,bool reverse) {
    double scale=d[THETA+k];
    d[ATHETA+k]=0.0LF;
    if(scale>=1.0LF) return;
    double outflow=0.0LF,w=0.0LF;
    for(int e=rowBegin(k);e<rowBegin(k+1);e++) {
        int edge=edgeAt(e),f=abs(edge)-1;
        double span=(edge>0?1.0LF:-1.0LF)*d[GEOM+f];
        double flux=d[RAW+f];
        if(span*flux>0.0LF) {
            outflow+=span*flux;
            if(!reverse) w+=span*d[ATRACE+f];
        }
        if(reverse && (flux>=0.0LF)==(edge>0)) {
            dvec2 pressure;
            w+=dot(getFlux(RAW,f),acceptedSeed(f,pressure));
        }
    }
    if(reverse) {
        d[ATHETA+k]=w/outflow;
        // AFIRST is still read by adjacent faces. Add this term only
        // after their seeds have been consumed.
    } else d[ATHETA+k]=(d[AFIRST+k]*d[AREA+k]/DT-scale*w)/outflow;
}
void tangentAccept(int f) {
    int k=indices[(d[RAW+f]>=0.0LF?LEFT:RIGHT)+f];
    dvec3 v=getFlux(ATRACE,f);
    if(k>=0) v=d[THETA+k]*v+d[ATHETA+k]*getFlux(RAW,f);
    putFlux(ATRACE,f,v);
    d[AVOL+f]+=v.x*d[GEOM+f]*DT;
}
dvec3 pullAccept(int f,out dvec2 pressure) {
    dvec3 v=acceptedSeed(f,pressure);
    int k=indices[(d[RAW+f]>=0.0LF?LEFT:RIGHT)+f];
    if(k>=0) {
        v*=d[THETA+k];
        v.x-=d[ATHETA+k]*d[THETA+k]*sign(d[RAW+f])*d[GEOM+f];
    }
    return v;
}
#include "leaf_projected.glsl"

void faceAction(int f,bool reverse) {
    if(ROWS>0 && isProjected(f)) {
        if(reverse) pullProjected(f);
        else tangentProjected(f);
        return;
    }
    int a=indices[LEFT+f],b=indices[RIGHT+f],axis=indices[AXIS+f];
    int i=a<0?b:a,j=b<0?a:b;
    if(dryTrace(f,i,j)) {
        // pullPredict skips this pair. Tangent consumers still read
        // the five flux/pressure planes, including the volume ledger.
        if(!reverse) for(int t=0;t<5;t++) d[ATRACE+t*M+f]=0.0LF;
        return;
    }
    int kind=int(d[KIND+f]);
    Side l=readSide(f,i,0,false),r=readSide(f,j,1,false);
    double jump=kind==0?(r.bed-l.bed)+(r.grad.y-l.grad.y):0.0LF;
    dvec3 left=cut(l.q,l.grad,jump,axis),right=cut(r.q,r.grad,-jump,axis);
    bool fromLeft=a<0;
    double side=fromLeft?1.0LF:-1.0LF;
    dvec3 inside=fromLeft?right:left;
    double value=d[VALUE+f];
    dvec3 ghost=inside;
    if(kind!=0) {
        if(kind==1) ghost.y=-ghost.y;
        if(kind==3) {
            ghost.x=max(0.0LF,value-l.bed-(fromLeft?r.grad.y:l.grad.y));
            if(ghost.x<=DRY || inside.x<=DRY) ghost.yz=dvec2(0.);
        }
        if(fromLeft) left=ghost;else right=ghost;
    }
    // Free outflow clips an incoming raw Riemann flux to pressure only.
    bool clipped=kind==2 && inside.x*side*inside.y>0.0LF;
    if(!reverse) {
        Side vl=readSide(f,i,0,true),vr=readSide(f,j,1,true);
        double dj=kind==0?(vr.bed-vl.bed)+(vr.grad.y-vl.grad.y):0.0LF;
        dvec3 dl=tangentCut(l,vl,jump,dj,axis),dr=tangentCut(r,vr,-jump,-dj,axis);
        dvec3 vi=fromLeft?dr:dl;
        double dv=kind>=3?d[AEXT+f]:0.0LF;
        if(kind!=0) {
            dvec3 vg=vi;
            if(kind==1) vg.y=-vg.y;
            if(kind==3) {
                vg.x=ghost.x>0.0LF?dv-vl.bed-(fromLeft?vr.grad.y:vl.grad.y):0.0LF;
                if(ghost.x<=DRY || inside.x<=DRY) vg.yz=dvec2(0.);
            }
            if(fromLeft) dl=vg;else dr=vg;
        }
        double pl=forceAction(l,vl,left.x,dl.x),pr=forceAction(r,vr,right.x,dr.x);
        dvec3 flux;
        if(kind>=4) {
            Rating jac=ratingPartials(kind,value,kind==4?side:-side,inside);
            dvec4 v=dvec4(vi,dv);
            flux=dvec3(dot(jac.mass,v),dot(jac.momentum,v),dot(jac.lateral,v));
        } else if(clipped) flux=dvec3(0.,fromLeft?pr:pl,0.);
        else flux=linearContact(left,right,dl,dr);
        if(kind==1) flux.xz=dvec2(0.);
        if(axis==1) flux.yz=flux.zy;
        putFlux(ATRACE,f,flux);d[ATRACE+3*M+f]=pl;d[ATRACE+4*M+f]=pr;
        return;
    }
    dvec2 pressure;
    dvec3 seed=pullAccept(f,pressure);
    if(ROWS>0) seed.x+=loadSeed(f,a,b);
    if(axis==1) seed.yz=seed.zy;
    if(kind==1) seed.xz=dvec2(0.);
    dvec3 dl=dvec3(0.),dr=dvec3(0.);
    if(clipped) pressure[fromLeft?1:0]+=seed.y;
    else if(kind>=4) {
        Rating jac=ratingPartials(kind,value,kind==4?side:-side,inside);
        dvec4 w=seed.x*jac.mass+seed.y*jac.momentum+seed.z*jac.lateral;
        d[AEXT+f]+=w.w;
        if(fromLeft) dr=w.xyz;else dl=w.xyz;
    } else pullContact(left,right,seed,dl,dr);
    dl.x+=G*left.x*pressure.x;dr.x+=G*right.x*pressure.y;
    double stage=0.0LF;
    if(kind!=0) {
        dvec3 vg=fromLeft?dl:dr;
        if(kind==1) vg.y=-vg.y;
        if(kind==3) {
            if(ghost.x>0.0LF) stage=vg.x;
            vg.x=0.0LF;d[AEXT+f]+=stage;
            if(ghost.x<=DRY || inside.x<=DRY) vg.yz=dvec2(0.);
        }
        if(fromLeft) {dr+=vg;dl=dvec3(0.);}
        else {dl+=vg;dr=dvec3(0.);}
    }
    double jl,jr;
    Side vl=pullCut(l,jump,axis,dl,pressure.x,jl);
    Side vr=pullCut(r,-jump,axis,dr,pressure.y,jr);
    double dz=kind==0?jl-jr:0.0LF;
    vl.bed-=dz;vl.grad.y-=dz;vr.bed+=dz;vr.grad.y+=dz;
    if(fromLeft) {vr.bed-=stage;vr.grad.y-=stage;}
    else {vl.bed-=stage;vl.grad.y-=stage;}
    storeSide(f,0,vl);storeSide(f,1,vr);
}
