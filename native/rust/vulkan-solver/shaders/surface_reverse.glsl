// SPDX-License-Identifier: AGPL-3.0-only
// Reverse one accepted Hancock step. Allocate disjoint left/right records
// at faces and reconstruct gathers at cells. No floating-point atomics.
// AFACES is dead once the HLL pullback has consumed it.
#define STORE (p.scale+p.n)
#define DRIVER (STORE+16*NF)
#define TAPE (DRIVER+2*p.n)
#define SNAPSHOT (TAPE+4*p.pass*p.n)

dvec3 pullSource(int k,dvec3 q,dvec3 seed,bool second) {
    SourceMap m=sourceMap(k,q,second);
    dvec3 w=dot(q.yz,seed.yz)*m.damper;
    double loss=(second?d[ASOIL+k]:d[ATAKEN+k])-seed.x+w.z;
    double add=seed.x+w.y+loss*m.take.y;
    double rain=0.5LF*DT*add;
    d[ARAIN+k]+=rain;
    d[ASINK+k]+=loss*m.take.z;
    if(p.anchor>0) {
        d[AMULT+k]+=rain*(second?s[12]:s[11]);
        d[DRIVER+(second?p.n:0)+k]=rain*d[MULTIPLIER+k];
    }
    d[ASOIL+k]+=loss*m.soil.x;
    if(second) d[ATAKEN+k]=d[ASOIL+k];
    if(p.parent!=0) {
        d[AF0+k]+=loss*m.soil.y;
        d[AFD+k]+=loss*m.soil.z;
        d[AK+k]+=loss*m.soil.w;
    }
    return dvec3(seed.x+w.x+loss*m.take.x,m.scale*seed.yz);
}
dvec3 pullDrag(int k,dvec3 q,dvec3 seed) {
    if(q.x<=DRY) return dvec3(seed.x,0.,0.);
    double n=d[ROUGH+k],speed=length(q.yz);
    if(n==0.0LF || speed==0.0LF) return seed;
    double t=0.5LF*DT*G*n*n*speed/power73(q.x);
    double m=1.0LF/(1.0LF+t);
    double weight=-m*m*t*dot(q.yz,seed.yz);
    d[AN+k]+=2.0LF*weight/n;
    return dvec3(seed.x-(7.0LF/3.0LF)*weight/q.x,m*seed.yz+weight*q.yz/(speed*speed));
}
void pullUpdate(int k) {
    dvec3 q=beforeDrag(k);
    dvec3 seed=pullSource(k,drag(q,k),stateAt(AQ,k),true);
    putState(AFIRST,k,pullDrag(k,q,seed));
}
// Contribution of one cell to a transported face, including the width
// of the signed flux receipt. A discharge seed lives for a single step.
dvec3 flowSeed(int f,int a,int b) {
    int axis=int(f>=FX),k=a>=0?a:b;
    dvec3 seed=dvec3(0.);
    if(a>=0) seed-=DT/sizeAlong(a,axis)*stateAt(AFIRST,a);
    if(b>=0) seed+=DT/sizeAlong(b,axis)*stateAt(AFIRST,b);
    seed.x+=d[ADIS+f]+DT*sizeAlong(k,1-axis)*d[AVOL+f];
    return seed;
}
void pullLimit(int k) {
    d[ALIMIT+k]=0.0LF;
    if(d[LIMITER+k]>=1.0LF) return;
    dvec4 flows=outward(k,FACES);
    double loss=dot(max(flows,0.0LF),drainWeights(k));
    double seed=0.0LF;
    for(int i=0;i<4;i++) {
        bool positive=(i&1)!=0;
        if(flows[i]<0.0LF || (!positive && flows[i]==0.0LF)) continue;
        int axis=i/2,j=neighbor(k,axis,positive?1:-1);
        int f=axis==0?k+k/NX+int(positive):FX+k+(positive?NX:0);
        dvec3 adj=flowSeed(f,positive?k:j,positive?j:k);
        seed+=dot(adj,faceVector(FACES,f));
    }
    d[ALIMIT+k]=seed/loss;
}
// Pull conservative momentum and the physical flux back to a face trace.
// Velocities below the dry threshold contribute only via h times velocity.
dvec3 pullPhysical(dvec3 trace,dvec3 cons,dvec3 flux,dvec2 velocitySeed,double wave) {
    bool wet=trace.x>DRY;
    dvec2 u=wet?trace.yz:dvec2(0.);
    cons.x+=G*trace.x*flux.y;
    cons.y+=flux.x+dot(flux.yz,u);
    velocitySeed+=trace.x*trace.y*flux.yz;
    if(trace.x>0.0LF) cons.x+=0.5LF*G*wave/sqrt(G*trace.x);
    return dvec3(cons.x+dot(cons.yz,trace.yz),trace.x*cons.yz+(wet?velocitySeed:dvec2(0.)));
}
// Transpose of linearContact, including the derivative of the selected
// wave speeds. Accumulate all six trace sensitivities in one evaluation.
void pullContact(FaceMap m,dvec3 seed,out dvec3 l,out dvec3 r) {
    dvec2 u=m.l.x>DRY?m.l.yz:dvec2(0.),w=m.r.x>DRY?m.r.yz:dvec2(0.);
    double cl=sqrt(G*m.l.x),cr=sqrt(G*m.r.x);
    double sl=min(u.x-cl,w.x-cr),sr=max(u.x+cl,w.x+cr);
    bool dryRight=m.l.x>DRY && m.r.x<=DRY,dryLeft=m.l.x<=DRY && m.r.x>DRY;
    if(dryRight) {sl=u.x-cl;sr=u.x+2.0LF*cl;}
    if(dryLeft) {sl=w.x-2.0LF*cr;sr=w.x+cr;}
    dvec3 zero=dvec3(0.);
    if(sl>=0.0LF) {l=pullPhysical(m.l,zero,seed,dvec2(0.),0.0LF);r=zero;return;}
    if(sr<=0.0LF) {r=pullPhysical(m.r,zero,seed,dvec2(0.),0.0LF);l=zero;return;}
    dvec3 left=dvec3(m.l.x,m.l.x*m.l.yz),right=dvec3(m.r.x,m.r.x*m.r.yz);
    dvec3 fl=dvec3(left.y,left.y*u.x+0.5LF*G*left.x*left.x,left.y*u.y);
    dvec3 fr=dvec3(right.y,right.y*w.x+0.5LF*G*right.x*right.x,right.y*w.y);
    dvec3 jump=right-left;
    dvec3 f=(sr*fl-sl*fr+sl*sr*jump)/(sr-sl);
    double a=left.x*(u.x-sl),b=right.x*(sr-w.x);
    dvec2 du=dvec2(0.),dw=dvec2(0.);
    if(a+b>0.0LF) {
        if(sr*a+sl*b>=0.0LF) {du.y=seed.z*f.x;seed.x+=seed.z*u.y;}
        else {dw.y=seed.z*f.x;seed.x+=seed.z*w.y;}
        seed.z=0.0LF;
    }
    dvec3 t=seed/(sr-sl);
    double low=dot(t,f-fr+sr*jump),high=dot(t,fl-f+sl*jump);
    double dl=0.0LF,dr=0.0LF;
    if(dryRight) {du.x=low+high;dl=2.0LF*high-low;}
    else if(dryLeft) {dw.x=low+high;dr=high-2.0LF*low;}
    else {
        if(u.x-cl<w.x-cr) {du.x=low;dl=-low;}
        else {dw.x=low;dr=-low;}
        if(u.x+cl>w.x+cr) {du.x+=high;dl+=high;}
        else {dw.x+=high;dr+=high;}
    }
    l=pullPhysical(m.l,-sl*sr*t,sr*t,du,dl);
    r=pullPhysical(m.r,sl*sr*t,-sl*t,dw,dr);
}
struct TraceSeed {
    dvec3 q;
    dvec4 grad;
    double bed;
};
TraceSeed pullTrace(int k,dvec4 grad,double side,double rise,bool vertical,dvec3 seed,out double jump) {
    TraceSeed t=TraceSeed(dvec3(0.),dvec4(0.),0.0LF);
    jump=0.0LF;
    if(k<0 || d[MID+k]==0.0LF) return t;
    dvec3 q=stateAt(MID,k);
    double delta=side*(grad.x-grad.y);
    double depth=q.x+delta-max(0.0LF,rise)>0.0LF?seed.x:0.0LF;
    double w=depth;
    if(rise>0.0LF) jump=-depth;
    if(q.x+delta>DRY && q.x>DRY) {
        dvec2 u=(q.yz+side*(q.x-delta)*grad.zw)*d[MID_RECIP+k];
        dvec2 adj=(vertical?seed.zy:seed.yz)*d[MID_RECIP+k];
        t.q.yz=adj;
        t.grad.zw=side*(q.x-delta)*adj;
        depth+=dot(side*grad.zw-u,adj);
        w-=side*dot(grad.zw,adj);
    }
    t.q.x=depth;
    t.grad.xy=side*dvec2(w,-w);
    return t;
}
void storeTrace(int f,int side,TraceSeed t) {
    int offset=STORE+side*8*NF+f;
    d[offset]=t.q.x;d[offset+NF]=t.q.y;d[offset+2*NF]=t.q.z;
    d[offset+3*NF]=t.grad.x;d[offset+4*NF]=t.grad.y;
    d[offset+5*NF]=t.grad.z;d[offset+6*NF]=t.grad.w;
    d[offset+7*NF]=t.bed;
}
dvec3 limitedSeed(int f,int a,int b,int axis) {
    dvec3 flow=flowSeed(f,a,b);
    double discharge=d[FACES+f];
    int donor=discharge>=0.0LF?a:b;
    if(donor>=0) {
        flow*=d[LIMITER+donor];
        if(discharge!=0.0LF)
            flow.x-=(a==donor?DT:-DT)/sizeAlong(donor,axis)*d[LIMITER+donor]*d[ALIMIT+donor];
    }
    return flow;
}
dvec2 pressureSeed(int a,int b,int axis) {
    dvec2 pressure=dvec2(0.);
    if(a>=0) pressure.x=DT/sizeAlong(a,axis)*d[AFIRST+(axis+1)*p.n+a];
    if(b>=0) pressure.y=-DT/sizeAlong(b,axis)*d[AFIRST+(axis+1)*p.n+b];
    return pressure;
}
void pullFace(int f) {
    FaceMap m;
    if(!faceMap(f,m)) {
        TraceSeed zero=TraceSeed(dvec3(0.),dvec4(0.),0.0LF);
        storeTrace(f,0,zero);storeTrace(f,1,zero);
        d[ADIS+f]=0.0LF;
        return;
    }
    int a=m.a,b=m.b,axis=m.axis;
    bool vertical=axis!=0;
    dvec3 flow=limitedSeed(f,a,b,axis);
    if(GRAVITY && PROJECT) flow.x+=DT/d[0]*((b>=0?d[DELTA+b]:0.0LF)-(a>=0?d[DELTA+a]:0.0LF));
    d[ADIS+f]=0.0LF;
    dvec2 pressure=pressureSeed(a,b,axis);
    if(vertical) flow.yz=flow.zy;
    if((a<0 || b<0) && m.kind<=1) flow.xz=dvec2(0.);
    dvec3 l=dvec3(0.),r=l;
    if(closedOutflow(m)) pressure[int(a<0)]+=flow.y;
    else pullContact(m,flow,l,r);
    l.x+=G*m.l.x*pressure.x;r.x+=G*m.r.x*pressure.y;
    double level=0.0LF;
    if(a<0 || b<0) {
        dvec3 ghost=a>=0?r:l;
        if(m.kind<=1) ghost.y=-ghost.y;
        if(m.kind==3) {
            if((a>=0?m.r.x:m.l.x)>0.0LF) level=ghost.x;
            if((vertical?p.x:p.b)>0) d[ADIS+f]=level;
            else d[ASTAGE+f]+=level;
            ghost.x=0.0LF;
            if(m.l.x<=DRY || m.r.x<=DRY) ghost.yz=dvec2(0.);
        }
        if(a>=0) l+=ghost;else r+=ghost;
    }
    double dl,dr;
    TraceSeed left=pullTrace(a,m.ga,0.5LF,m.rise,vertical,l,dl);
    TraceSeed right=pullTrace(b,m.gb,-0.5LF,-m.rise,vertical,r,dr);
    if(a>=0 && b>=0) {
        left.bed=dr-dl;right.bed=dl-dr;
        left.grad.y-=0.5LF*(dl-dr);right.grad.y-=0.5LF*(dl-dr);
    } else if(a>=0) {left.bed=-level;left.grad.y-=0.5LF*level;}
    else {right.bed=-level;right.grad.y+=0.5LF*level;}
    storeTrace(f,0,left);storeTrace(f,1,right);
}

void gatherFace(int f,int side,inout dvec3 q,inout dvec4 grad,inout double bed) {
    int offset=STORE+side*8*NF+f;
    q+=faceVector(offset,0);
    grad+=dvec4(d[offset+3*NF],d[offset+4*NF],d[offset+5*NF],d[offset+6*NF]);
    bed+=d[offset+7*NF];
}
void pullPredict(int k) {
    int w=k+k/NX,b=FX+k;
    dvec3 mid=dvec3(0.);
    dvec4 sx=dvec4(0.),sy=sx;
    double bed=0.0LF;
    gatherFace(w,1,mid,sx,bed);gatherFace(w+1,0,mid,sx,bed);
    gatherFace(b,1,mid,sy,bed);gatherFace(b+NX,0,mid,sy,bed);
    d[ABED+k]+=bed;
    dvec3 q=stateAt(FIRST,k),seed=stateAt(AFIRST,k);
    seed.x+=(1.0LF-2e-15LF)*d[ALIMIT+k];
    if(d[MID+k]>0.0LF) {
        dvec2 force=-G*DT*seed.yz/dvec2(xSize(k),ySize(k));
        mid.x+=dot(force,dvec2(d[SX+k],d[SY+k]));
        sx.x+=force.x*d[MID+k];sy.x+=force.y*d[MID+k];
    }
    if(GRAVITY && PROJECT) {
        dvec2 velocity=dvec2(d[p.part+k],d[p.part+p.n+k]);
        dvec2 adj=dvec2(d[p.part+2*p.n+k],d[p.part+3*p.n+k]);
        double kick=0.5LF*DT*G/d[0];
        seed.x+=d[AFACES+NF+w]+d[AFACES+w+1]+d[AFACES+NF+b]+d[AFACES+b+NX];
        seed.x+=dot(adj,kick*dvec2(d[SX+k],d[SY+k])-velocity);
        mid.yz+=adj;
        sx.x+=kick*q.x*adj.x;sy.x+=kick*q.x*adj.y;
    }
    seed+=mid;
    if(q.x>DRY && d[p.scale+k]!=0.0LF) {
        dvec4 a=slopesAt(SX,k),c=slopesAt(SY,k);
        dvec2 u=velocity(q,k),h=-0.5LF*DT/dvec2(xSize(k),ySize(k));
        dvec2 jump=dvec2(a.x-a.y,c.x-c.y),div=dvec2(a.z,c.w);
        double dh=dot(h,u*jump+q.x*div);
        dvec2 dv=h.x*u.x*a.zw+h.y*u.y*c.zw+G*h*dvec2(a.x,c.x);
        double ph=mid.x+dot(u,mid.yz);
        dvec2 pv=mid.yz*q.x;
        dvec2 pu=mid.yz*dh+h*(ph*jump+dvec2(dot(a.zw,pv),dot(c.zw,pv)));
        seed.x+=dot(dv,mid.yz)+ph*dot(h,div)-dot(u,pu)*d[RECIP+k];
        seed.yz+=pu*d[RECIP+k];
        dvec2 eta=h*ph*u;
        sx.xy+=dvec2(eta.x+G*h.x*pv.x,-eta.x);
        sy.xy+=dvec2(eta.y+G*h.y*pv.y,-eta.y);
        sx.zw+=h.x*(u.x*pv+dvec2(ph*q.x,0.));
        sy.zw+=h.y*(u.y*pv+dvec2(0.,ph*q.x));
    }
    putState(AQ,k,seed);
    putSlopes(ASX,k,sx);putSlopes(ASY,k,sy);
}
// Recycle the face scratch after every gather has finished. Each source
// writes its own four potential neighbours per axis, including one-sided
// free boundaries. Eight vector planes fit in the 16 * NF workspace.
void pullSlope(int k) {
    dvec3 q=stateAt(FIRST,k);
    dvec4 center=dvec4(0.);
    for(int axis=0;axis<2;axis++) {
        int base=STORE+16*axis*p.n;
        for(int i=0;i<4;i++) putSlopes(base+4*i*p.n,k,dvec4(0.));
        SlopeMap m;
        if(q.x<=DRY || d[p.scale+k]==0.0LF || !slopeMap(k,axis,q,velocity(q,k),m)) continue;
        dvec4 seed=slopesAt(axis==0?ASX:ASY,k);
        if(m.oneSided) seed.zw=dvec2(0.);
        dvec4 dl=m.left*(m.dl*seed+dvec4(0.,m.cap.x*seed.x,0.,0.));
        dvec4 dr=m.dr*seed+dvec4(0.,m.cap.y*seed.x,0.,0.);
        if(m.single) dl+=m.left*dr;
        dr*=m.right;
        if(m.oneSided) {
            center-=dl;
            int side=m.j<k?0:1;
            putSlopes(base+4*side*p.n,k,dl-dr);
            putSlopes(base+4*(side+2)*p.n,k,dr);
        } else {
            center+=dl-dr;
            putSlopes(base,k,-dl);
            putSlopes(base+4*p.n,k,dr);
        }
    }
    putSlopes(ASX,k,center);
}
void pullStart(int k) {
    dvec4 slope=slopesAt(ASX,k);
    for(int axis=0;axis<2;axis++) {
        for(int side=0;side<2;side++) {
            int base=STORE+16*axis*p.n+4*(1-side)*p.n;
            int j=neighbor(k,axis,2*side-1);
            if(j<0) continue;
            slope+=slopesAt(base,j);
            int farCell=neighbor(j,axis,2*side-1);
            if(farCell>=0) slope+=slopesAt(base+8*p.n,farCell);
        }
    }
    d[ABED+k]+=slope.x+slope.y;
    dvec3 seed=stateAt(AQ,k);
    seed.x+=slope.x;
    if(d[FIRST+k]>DRY) {
        seed.x-=dot(velocity(stateAt(FIRST,k),k),slope.zw)*d[RECIP+k];
        seed.yz+=slope.zw*d[RECIP+k];
    }
    dvec3 q=stateAt(WATER,k);
    double taken;
    seed=pullDrag(k,source(q,k,false,taken),seed);
    putState(AQ,k,pullSource(k,q,seed,false));
}
void curveSeed(int slot,int curve,double frac,double seed) {
    int i=int(s[slot]);
    if(i<0) return;
    double w=s[slot+1]+frac*s[slot+2];
    d[curve+i]+=seed*(1.0LF-w);
    d[curve+i+1]+=seed*w;
}
#ifdef SW_AD_FORCING
shared dvec4 sums[256];
void pullCurves() {
    dvec4 t=dvec4(0.);
    if(p.anchor>0) {
        for(int i=lane;i<p.n;i+=256)
            if(liveCell(i)) t.xy+=dvec2(d[DRIVER+i],d[DRIVER+p.n+i]);
    }
    if(p.b>0 || p.x>0) {
        for(int i=lane;i<NF;i+=256) {
            t[2+int(i>=FX)]+=d[ADIS+i];
            d[ADIS+i]=0.0LF;
        }
    }
    sums[lane]=t;barrier();
    for(int j=128;j>0;j/=2) {
        if(lane<j) sums[lane]+=sums[lane+j];
        barrier();
    }
    if(lane==0) {
        curveSeed(80,ARATES,0.25LF,sums[0].x);curveSeed(80,ARATES,0.75LF,sums[0].y);
        curveSeed(83,ALEVELX,0.5LF,sums[0].z);curveSeed(86,ALEVELY,0.5LF,sums[0].w);
    }
}
#endif
