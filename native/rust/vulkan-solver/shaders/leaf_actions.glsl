// SPDX-License-Identifier: AGPL-3.0-only
// Fixed-clock derivatives of FloodWarp local FV2. Copyright (C) 2026
// Lincoln Agritech Ltd. Developed by Patrick Durney.
// The first 7*n + m fields mirror the native CPU observation protocol.
// Bed, n, source rates and boundaryVolume data follow, then step scratch.
#define AQ p.col
#define ATOTAL (AQ+3*p.n)
#define AVOL (ATOTAL+4*p.n)
#define ABED (AVOL+M)
#define AN (ABED+p.n)
#define ARAIN (AN+p.n)
#define ASINK (ARAIN+p.n)
#define AEXT (ASINK+p.n-INTERIOR)
#define AFIRST (AEXT+M)
#define ALOSS (AFIRST+3*p.n)
#define AMID (ALOSS+p.n)
#define ASX (AMID+3*p.n)
#define ASY (ASX+4*p.n)
#define ATHETA (ASY+4*p.n)
#define RAW (ATHETA+p.n)
#define ATRACE (RAW+3*M)
#define ADELTA (ATRACE+16*M)
// Each projected face also contributes to the two cell depths and
// independent normal and tangential slope components.
#define EXTRAS p.delta
#define PREVIOUS_DELTA (EXTRAS+6*M)
#define HAS_LOAD (PREVIOUS_DELTA+ROWS)
#define LOW_FROUDE false
#include "surface_partials.glsl"

dvec3 actionDrag(dvec3 q,double n,dvec3 v,inout double dn,bool reverse) {
    if(q.x<=DRY) return dvec3(v.x,0.,0.);
    double speed=length(q.yz);
    if(n==0.0LF || speed==0.0LF) return v;
    double t=0.25LF*DT*G*n*n*speed/power73(q.x);
    double m=1.0LF/(1.0LF+t);
    double weight=-m*m*t*dot(q.yz,v.yz);
    double dh=-(7.0LF/3.0LF)/q.x;
    dvec2 du=m*v.yz+weight*q.yz/(speed*speed);
    if(reverse) {
        dn+=2.0LF*weight/n;
        return dvec3(v.x+dh*weight,du);
    }
    return dvec3(v.x,du-m*m*t*q.yz*(dh*v.x+2.0LF*dn/n));
}
dvec3 actionSource(int k,dvec3 q,dvec3 v,inout double loss,bool reverse) {
    double n=d[ROUGH+k],t=0.5LF*DT;
    double added=t*d[RAIN+k],demand=t*d[SINK+k];
    dvec3 before=dragFor(q,n,0.25LF*DT);
    double supply=before.x+added,taken=min(supply,demand);
    dvec3 after=integrateSource(before,added,taken);
    double scale;
    dvec3 damper;
    exchangePartials(before,added,taken,scale,damper);
    double dn=reverse?0.0LF:d[AN+k];
    if(reverse) {
        v=actionDrag(after,n,v,dn,true);
        dvec3 w=dot(v.yz,before.yz)*damper;
        double take=loss*d[AREA+k]+w.z-v.x;
        double water=v.x+(supply<demand?take:0.0LF);
        d[ARAIN+k]+=t*(water+w.y);
        if(supply>=demand) d[ASINK+k]+=t*take;
        v=actionDrag(q,n,dvec3(water+w.x,scale*v.yz),dn,true);
        d[AN+k]+=dn;
    } else {
        v=actionDrag(q,n,v,dn,false);
        double add=t*d[ARAIN+k],take=supply<demand?v.x+add:t*d[ASINK+k];
        loss=d[AREA+k]*take;
        v=dvec3(v.x+add-take,scale*v.yz+before.yz*dot(damper,dvec3(v.x,add,take)));
        v=actionDrag(after,n,v,dn,false);
    }
    return v;
}
dvec3 getFlux(int base,int f) {
    return dvec3(d[base+f],d[base+M+f],d[base+2*M+f]);
}
void putFlux(int base,int f,dvec3 q) {
    d[base+f]=q.x;d[base+M+f]=q.y;d[base+2*M+f]=q.z;
}
void updateAction(int k,bool reverse) {
    double area=d[AREA+k];
    dvec3 q=stateAt(FIRST,k),v=stateAt(AFIRST,k);
    double volume=q.x*area;
    dvec2 boundaryVolume=dvec2(0.);
    for(int e=rowBegin(k);e<rowBegin(k+1);e++) {
        int edge=edgeAt(e),f=abs(edge)-1,axis=indices[AXIS+f];
        double signIn=edge>0?-1.0LF:1.0LF,span=d[GEOM+f];
        int plane=edge>0?3:4;
        dvec3 flux=getFlux(FACES,f);
        volume+=signIn*(flux.x*span*DT);
        flux[1+axis]-=d[FACES+plane*M+f];
        double scale=signIn*DT*span/area;
        q.yz+=scale*flux.yz;
        if(!reverse) {
            dvec3 df=getFlux(ATRACE,f);
            df[1+axis]-=d[ATRACE+plane*M+f];
            v+=scale*df;
            if(f>=INTERIOR) {
                if(signIn*flux.x>0.0LF) boundaryVolume.x+=signIn*DT*span*df.x;
                if(signIn*flux.x<0.0LF) boundaryVolume.y-=signIn*DT*span*df.x;
            }
        }
    }
    q.x=max(0.0LF,volume)/area;
    if(q.x<=DRY) q.yz=dvec2(0.);
    if(reverse) {
        double loss=d[ATOTAL+p.n+k];
        v=actionSource(k,q,stateAt(AQ,k),loss,true);
        if(volume<=0.0LF) v.x=0.0LF;
        if(q.x<=DRY) v.yz=dvec2(0.);
        putState(AFIRST,k,v);
        d[ARAIN+k]+=DT*area*d[ATOTAL+k];
        d[ALOSS+k]=loss;
    } else {
        if(volume<=0.0LF) v.x=0.0LF;
        if(q.x<=DRY) v.yz=dvec2(0.);
        double loss=0.0LF;
        putState(AQ,k,actionSource(k,q,v,loss,false));
        putField(ATOTAL,k,fieldAt(ATOTAL,k)+dvec4(DT*area*d[ARAIN+k],loss+d[ALOSS+k],boundaryVolume));
    }
}

// Differentiate the selected minmod/MC slope and the separate bed cap.
// Cross contains the contribution of bed perturbations to surface slope.
void slopeWeights(dvec4 a,dvec4 b,bool mc,out dvec4 l,out dvec4 r,out dvec2 crossWeight) {
    a.x+=a.y;b.x+=b.y;
    l=dvec4(0.);r=dvec4(0.);crossWeight=dvec2(0.);
    for(int t=0;t<4;t++) {
        if(a[t]*b[t]<=0.0LF) continue;
        bool left=abs(a[t])<abs(b[t]);
        double w=mc?2.0LF:1.0LF;
        if(mc && 2.0LF*abs(left?a[t]:b[t])>=0.5LF*abs(a[t]+b[t])) {
            l[t]=0.5LF;r[t]=0.5LF;
        } else if(left) l[t]=w;
        else r[t]=w;
    }
    dvec2 h=l.xy*a.xy+r.xy*b.xy;
    double cap=min(abs(a.y),abs(b.y));
    if(abs(h.y)>cap) {
        double ratio=cap/abs(h.y);
        dvec2 bed=dvec2(l.y,r.y);
        l.y=abs(a.y)<abs(b.y)?1.0LF:0.0LF;r.y=1.0LF-l.y;
        crossWeight=(h.x/h.y)*(dvec2(l.y,r.y)-ratio*bed);
        l.x*=ratio;r.x*=ratio;
    }
}
dvec4 slopeAction(dvec4 a,dvec4 b,bool mc,inout dvec4 da,inout dvec4 db,dvec4 seed,bool reverse) {
    dvec4 l,r;
    dvec2 extra;
    slopeWeights(a,b,mc,l,r,extra);
    if(reverse) {
        da=l*seed;db=r*seed;
        da.y+=da.x+extra.x*seed.x;db.y+=db.x+extra.y*seed.x;
        return dvec4(0.);
    }
    da.x+=da.y;db.x+=db.y;
    dvec4 value=l*da+r*db;
    value.x+=dot(extra,dvec2(da.y,db.y));
    return value;
}
void pullSkew(int k,inout dvec4 a[4]) {
    dvec4 w=fieldAt(SKEW,k);
    double x=0.5LF*(w.x+w.y),y=0.5LF*(w.z+w.w);
    dvec4 sx=w.z*a[2]+w.w*a[3],sy=w.x*a[0]+w.y*a[1];
    dvec4 dx=0.5LF*(sx-y*sy)/(1.0LF-x*y),dy=0.5LF*(sy-x*sx)/(1.0LF-x*y);
    a[0]-=dx;a[1]-=dx;a[2]-=dy;a[3]-=dy;
}
dvec4 linearPrimitive(int k) {
    dvec3 q=stateAt(FIRST,k),v=stateAt(AFIRST,k);
    return dvec4(v.x,d[ABED+k],(v.yz-v.x*q.yz/q.x)/q.x);
}
void tangentPredict(int k) {
    dvec3 q=stateAt(FIRST,k),v=stateAt(AFIRST,k);
    dvec4 x=fieldAt(SX,k),ySlope=fieldAt(SY,k);
    dvec4 dx=dvec4(0.),dy=dvec4(0.);
    if(x!=dvec4(0.) || ySlope!=dvec4(0.)) {
        dvec4 a[4],da[4];
        bool mc;
        int complete=reconstructionInputs(k,q,a,mc);
        for(int t=0;t<4;t++) da[t]=dvec4(0.);
        dvec4 here=linearPrimitive(k);
        for(int e=rowBegin(k);e<rowBegin(k+1);e++) {
            int edge=edgeAt(e),f=abs(edge)-1;
            if(f>=INTERIOR) continue;
            int j=indices[(edge>0?RIGHT:LEFT)+f];
            if(d[FIRST+j]<=DRY) continue;
            int side=2*indices[AXIS+f]+int(edge>0);
            da[side]+=d[METRIC+e]*(linearPrimitive(j)-here);
        }
        if(complete==3) skewCorrection(k,da);
        if((complete&1)!=0) dx=slopeAction(a[0],a[1],mc,da[0],da[1],dx,false);
        if((complete&2)!=0) dy=slopeAction(a[2],a[3],mc,da[2],da[3],dy,false);
        dvec2 u=q.yz/q.x,du=here.zw,t=0.5LF*DT/cellWidth(k);
        dvec2 jump=dvec2(x.x-x.y,ySlope.x-ySlope.y);
        dvec2 dj=dvec2(dx.x-dx.y,dy.x-dy.y);
        dvec2 div=dvec2(x.z,ySlope.w);
        double hInc=-dot(t,u*jump+q.x*div);
        double dh=-dot(t,du*jump+u*dj+v.x*div+q.x*dvec2(dx.z,dy.w));
        dvec2 uInc=-t.x*u.x*x.zw-t.y*u.y*ySlope.zw-G*t*dvec2(x.x,ySlope.x);
        dvec2 dv=-t.x*(du.x*x.zw+u.x*dx.zw)-t.y*(du.y*ySlope.zw+u.y*dy.zw)-G*t*dvec2(dx.x,dy.x);
        v+=dvec3(dh,du*hInc+u*dh+v.x*uInc+q.x*dv);
    }
    putState(AMID,k,v);putField(ASX,k,dx);putField(ASY,k,dy);
}

// Each face owns two disjoint (midpoint, bed, increment) pullbacks.
// Gather them at the node, including all subfaces of split sides.
// Match hydraulicFace exactly. A positive film, an imposed stage or
// an inlet still needs the full face action. A projected link always
// has two wet FIRST states, and reconstruction preserves positive MID.
bool dryTrace(int f,int i,int j) {
    return d[MID+i]==0.0LF && d[MID+j]==0.0LF && d[KIND+f]<=2.0LF;
}
void pullPredict(int k) {
    dvec3 v=dvec3(0.);
    dvec4 dx=dvec4(0.),dy=dvec4(0.);
    double bed=0.0LF,firstDepth=0.0LF;
    for(int e=rowBegin(k);e<rowBegin(k+1);e++) {
        int edge=edgeAt(e),f=abs(edge)-1;
        int side=edge>0?0:1;
        int other=indices[(edge>0?RIGHT:LEFT)+f];
        if(dryTrace(f,k,other<0?k:other)) continue;
        int base=ATRACE+side*8*M;
        v+=getFlux(base,f);
        bed+=d[base+3*M+f];
        dvec4 grad=dvec4(getFlux(base+4*M,f),d[base+7*M+f]);
        dx+=d[GEOM+(2+2*side)*M+f]*grad;
        dy+=d[GEOM+(3+2*side)*M+f]*grad;
        if(ROWS>0 && PRESSURE_FACE(f)>=0 && d[WEIGHT(0)+PRESSURE_FACE(f)]>0.0LF) {
            int at=EXTRAS+3*side*M+f;
            firstDepth+=d[at];
            int axis=indices[AXIS+f];
            dx.x+=d[at+(axis+1)*M];dy.x+=d[at+(2-axis)*M];
        }
    }
    dvec4 x=fieldAt(SX,k),ys=fieldAt(SY,k),da[4];
    for(int i=0;i<4;i++) da[i]=dvec4(0.);
    if(x!=dvec4(0.) || ys!=dvec4(0.)) {
        dvec3 q=stateAt(FIRST,k);
        dvec2 u=q.yz/q.x,t=0.5LF*DT/cellWidth(k);
        dvec2 jump=dvec2(x.x-x.y,ys.x-ys.y),div=dvec2(x.z,ys.w);
        double hInc=-dot(t,u*jump+q.x*div);
        dvec2 uInc=-t.x*u.x*x.zw-t.y*u.y*ys.zw-G*t*dvec2(x.x,ys.x);
        double hSeed=v.x+dot(u,v.yz);
        dvec2 uSeed=q.x*v.yz;
        dvec2 vel=hInc*v.yz-t*(jump*hSeed+dvec2(dot(uSeed,x.zw),dot(uSeed,ys.zw)));
        v.x+=dot(v.yz,uInc)-hSeed*dot(t,div)-dot(vel,u)/q.x;
        v.yz+=vel/q.x;
        dvec2 jumpSeed=-hSeed*t*u;
        dx.xy+=dvec2(jumpSeed.x-G*t.x*uSeed.x,-jumpSeed.x);
        dy.xy+=dvec2(jumpSeed.y-G*t.y*uSeed.y,-jumpSeed.y);
        dx.zw-=t.x*u.x*uSeed;dy.zw-=t.y*u.y*uSeed;
        dx.z-=t.x*hSeed*q.x;dy.w-=t.y*hSeed*q.x;
        bool mc;
        dvec4 a[4];
        int complete=reconstructionInputs(k,q,a,mc);
        if((complete&1)!=0) slopeAction(a[0],a[1],mc,da[0],da[1],dx,true);
        if((complete&2)!=0) slopeAction(a[2],a[3],mc,da[2],da[3],dy,true);
        if(complete==3) pullSkew(k,da);
    }
    // pullFirst gathers slope seeds only between wet FIRST states.
    if(d[FIRST+k]>DRY) for(int i=0;i<4;i++) putField(ADELTA+4*i*p.n,k,da[i]);
    d[ABED+k]+=bed;
    v.x+=d[ATHETA+k]*d[AREA+k]/DT+firstDepth;
    putState(AFIRST,k,stateAt(AFIRST,k)+v);
}
void pullFirst(int k) {
    dvec3 q=stateAt(FIRST,k),v=stateAt(AFIRST,k);
    if(q.x>DRY) {
        dvec4 w=dvec4(0.);
        for(int e=rowBegin(k);e<rowBegin(k+1);e++) {
            int edge=edgeAt(e),f=abs(edge)-1;
            if(f>=INTERIOR) continue;
            int j=indices[(edge>0?RIGHT:LEFT)+f];
            if(d[FIRST+j]<=DRY) continue;
            int axis=2*indices[AXIS+f],other=indices[p.rhs+e];
            w-=d[METRIC+e]*fieldAt(ADELTA+4*(axis+int(edge>0))*p.n,k);
            w+=d[METRIC+other]*fieldAt(ADELTA+4*(axis+int(edge<0))*p.n,j);
        }
        d[ABED+k]+=w.y;
        v.x+=w.x-dot(w.zw,q.yz/q.x)/q.x;
        v.yz+=w.zw/q.x;
    }
    double loss=d[ALOSS+k];
    putState(AQ,k,actionSource(k,stateAt(WATER,k),v,loss,true));
}
