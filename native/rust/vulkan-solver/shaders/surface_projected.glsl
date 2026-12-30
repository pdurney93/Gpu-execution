// SPDX-License-Identifier: AGPL-3.0-only
// Fixed-branch derivative of FloodWarp's global Hancock pressure step.
// Keep the accepted height change in MASK, projected velocity in p.part,
// raw Hancock traces in MID, and solve the differentiated system in DELTA.
// No derivative passes through the Krylov or Chebyshev iteration history.
#define VEL p.part
#define DVEL (p.part+2*p.n)
#define PROJECTED (GRAVITY && PROJECT)
dvec2 velocityAt(int base,int k) {return dvec2(d[base+k],d[base+p.n+k]);}
void putVelocity(int base,int k,dvec2 u){d[base+k]=u.x;d[base+p.n+k]=u.y;}
double elevation(int k){return d[FIRST+k]+0.5LF*d[MASK+k];}
double dElevation(int k){return d[AFIRST+k]+0.5LF*d[DELTA+k];}
double dJump(int a,int b){return (d[AFIRST+b]-d[AFIRST+a])+(d[ABED+b]-d[ABED+a]);}
int gravityLink(int axis,int a){return (axis==0?EAST:NORTH)+a;}
int cellFace(int k,int axis,bool high) {
    return axis==0?k+k/NX+int(high):FX+k+(high?NX:0);
}
struct ProjectedFace {
    int a,b,axis,base,grad;
    double weight;
    bool wall;
};
ProjectedFace projectedFace(int f){
    int a,b;
    faceCells(f,a,b);
    if(!liveCell(a)) a=-1;
    if(!liveCell(b)) b=-1;
    int axis=int(f>=FX);
    double linkValue=a>=0 && b>=0?d[gravityLink(axis,a)]:0.0LF;
    return ProjectedFace(a,b,axis,axis==0?SX:SY,axis==0?ASX:ASY,linkValue,
                         (a<0)!=(b<0) && indices[p.n+f]<=1);
}
void stageProjection(int k) {
    if(k==0){
        if(LOCAL && (s[10]==0.0LF || !BAND)) control[140]=0u;
        control[144]=0u;
        control[152]=s[10]!=0.0LF && PROJECT?uint(blocks):0u;
        control[153]=1u;control[154]=1u;
        s[22]=s[10]!=0.0LF && PROJECT?1.0LF:0.0LF;
    }
    if(s[10]==0.0LF || !PROJECT || k>=p.n) return;
    d[MASK+k]=d[DELTA+k];
    if(inBand(k)) return;
    dvec2 velocity=stateAt(MID,k).yz;
    dvec2 trace=velocityAt(VEL,k);
    d[MID+p.n+k]=trace.x;d[MID+2*p.n+k]=trace.y;
    putVelocity(VEL,k,velocity);
}
double averageMomentum(ProjectedFace m) {
    int a=m.a,b=m.b,normal=MID+(1+m.axis)*p.n;
    double tau=0.5LF*DT/d[0];
    return 0.5LF*(d[normal+a]+d[normal+b])+0.5LF*tau*G*(
        d[FIRST+a]*d[m.base+a]+d[FIRST+b]*d[m.base+b]);
}
// First pass builds the provisional discharge direction and the link
// direction. Unselected faces use the ordinary contact derivative.
void projectedFluxDirection(int f) {
    ProjectedFace m=projectedFace(f);
    int a=m.a,b=m.b;
    if(inBand(a) || inBand(b)) return;
    if(m.wall) {
        for(int j=0;j<5;j++) d[AFACES+j*NF+f]=0.0LF;
        return;
    }
    if(m.weight==0.0LF){linearFace(f);return;}
    double tau=0.5LF*DT/d[0],h=0.5LF*(d[MID+a]+d[MID+b]);
    double dh=0.5LF*(d[AMID+a]+d[AMID+b]),momentum=averageMomentum(m);
    int normal=AMID+(1+m.axis)*p.n;
    double dm=0.5LF*(d[normal+a]+d[normal+b])+0.5LF*tau*G*(
        d[AFIRST+a]*d[m.base+a]+d[FIRST+a]*d[m.grad+a]+
        d[AFIRST+b]*d[m.base+b]+d[FIRST+b]*d[m.grad+b]);
    double jump=jumpAt(a,b),dj=dJump(a,b);
    double residual=jump-0.5LF*(d[m.base+a]+d[m.base+b]);
    double dr=dj-0.5LF*(d[m.grad+a]+d[m.grad+b]);
    double u=momentum/h,du=(dm-u*dh)/h;
    d[AFACES+f]=dm-0.5LF*(sign(u)*du*residual+abs(u)*dr)-tau*G*(h*dj+dh*jump);
    d[AFACES+NF+f]=tau*G*dh*tau;
}
double projectedLoad(int k) {
    if(!liveCell(k) || inBand(k)) return 0.0LF;
    double load=0.0LF;
    for(int axis=0;axis<2;axis++){
        int f=cellFace(k,axis,false),g=cellFace(k,axis,true);
        load+=(DT/d[0])*(d[AFACES+f]-d[AFACES+g]);
        int i=neighbor(k,axis,-1),j=neighbor(k,axis,1);
        if(i>=0 && d[gravityLink(axis,i)]!=0.0LF) load+=d[AFACES+NF+f]*(d[MASK+i]-d[MASK+k]);
        if(j>=0 && d[gravityLink(axis,k)]!=0.0LF) load+=d[AFACES+NF+g]*(d[MASK+j]-d[MASK+k]);
    }
    return load;
}
void midpointDirection(int k){
    double h=elevation(k);
    dvec2 du=dvec2(0.);
    if(d[FIRST+k]>DRY && h>DRY) {
        dvec2 force=dvec2(0.);
        for(int i=0;i<4;i++){
            int axis=i/2;
            bool high=(i&1)!=0;
            int a=high?k:neighbor(k,axis,-1),b=high?neighbor(k,axis,1):k;
            if(a<0 || b<0) continue;
            double weight=d[gravityLink(axis,a)];
            if(weight==0.0LF) continue;
            double dw=d[AFACES+NF+cellFace(k,axis,high)];
            force[axis]+=dw*(jumpAt(a,b)+0.5LF*(d[MASK+b]-d[MASK+a]))
                +weight*(dJump(a,b)+0.5LF*(d[DELTA+b]-d[DELTA+a]));
        }
        double scale=0.5LF*DT*G/d[0];
        dvec2 kick=scale*(d[AFIRST+k]*dvec2(d[SX+k],d[SY+k])+d[FIRST+k]*dvec2(d[ASX+k],d[ASY+k]));
        du=(stateAt(AMID,k).yz+kick-force*d[0]/DT-dElevation(k)*velocityAt(VEL,k))/h;
    }
    putVelocity(DVEL,k,du);
}
void correctionDirection(int f) {
    ProjectedFace m=projectedFace(f);
    int a=m.a,b=m.b;
    if(inBand(a) || inBand(b)) return;
    if(m.wall) {
        int k=max(a,b);
        d[AFACES+(1+m.axis)*NF+f]=G*elevation(k)*dElevation(k);
        d[AFACES+3*NF+f]=G*d[MID+k]*d[AMID+k];d[AFACES+4*NF+f]=d[AFACES+3*NF+f];
        return;
    }
    if(m.weight==0.0LF) return;
    double diff=d[MASK+b]-d[MASK+a],ddiff=d[DELTA+b]-d[DELTA+a];
    double water=d[FACES+f],dw=d[AFACES+f]-d[0]/DT*(d[AFACES+NF+f]*diff+m.weight*ddiff);
    int donor=water>=0.0LF?a:b;
    double side=donor==a?0.5LF:-0.5LF;
    dvec2 u=velocityAt(VEL,donor)+side*slopesAt(m.base,donor).zw;
    dvec2 du=velocityAt(DVEL,donor)+side*slopesAt(m.grad,donor).zw;
    double ha=elevation(a),hb=elevation(b),da=dElevation(a),db=dElevation(b);
    double press=0.5LF*G*(ha*da+hb*db);
    double pa=d[MID+a]+0.5LF*d[m.base+a],pb=d[MID+b]-0.5LF*d[m.base+b];
    double dpa=d[AMID+a]+0.5LF*d[m.grad+a],dpb=d[AMID+b]-0.5LF*d[m.grad+b];
    double force=0.25LF*G*((da+db)*(jumpAt(a,b)+0.5LF*diff)+(ha+hb)*(dJump(a,b)+0.5LF*ddiff));
    dvec2 momentum=dw*u+water*du;
    momentum[m.axis]+=press;
    d[AFACES+f]=dw;d[AFACES+NF+f]=momentum.x;d[AFACES+2*NF+f]=momentum.y;
    d[AFACES+3*NF+f]=press-force+G*(pa*dpa-ha*da);
    d[AFACES+4*NF+f]=press+force+G*(pb*dpb-hb*db);
}

// Gather the velocity cotangent locally. This precedes the transpose
// pressure solve because both incident faces depend on each midpoint kick.
void pullVelocity(int k) {
    dvec2 seed=dvec2(0.);
    if(liveCell(k) && d[FIRST+k]>DRY && elevation(k)>DRY) {
        for(int i=0;i<4;i++){
            int f=cellFace(k,i/2,(i&1)!=0);
            ProjectedFace m=projectedFace(f);
            double water=d[FACES+f];
            if(m.weight!=0.0LF && (water>=0.0LF?m.a:m.b)==k)
                seed+=water*limitedSeed(f,m.a,m.b,m.axis).yz;
        }
        seed/=elevation(k);
    }
    putVelocity(DVEL,k,seed);
}
struct CorrectionSeed {
    double water,weight,jump,diff;
    dvec2 depth;
    dvec2 trace;
    dvec2 velocity;
};
CorrectionSeed pullCorrection(int f,ProjectedFace m){
    int a=m.a,b=m.b;
    dvec3 flow=limitedSeed(f,a,b,m.axis);
    dvec2 pressure=pressureSeed(a,b,m.axis);
    double water=d[FACES+f];
    int donor=water>=0.0LF?a:b;
    double side=donor==a?0.5LF:-0.5LF;
    dvec2 u=velocityAt(VEL,donor)+side*slopesAt(m.base,donor).zw;
    double mass=flow.x+dot(flow.yz,u);
    double normal=flow[1+m.axis]+pressure.x+pressure.y;
    double force=pressure.y-pressure.x;
    double diff=d[MASK+b]-d[MASK+a],jump=jumpAt(a,b)+0.5LF*diff;
    dvec2 h=dvec2(elevation(a),elevation(b));
    dvec2 depth=G*(h*(0.5LF*normal-pressure)+0.25LF*force*jump);
    dvec2 trace=G*pressure*dvec2(d[MID+a]+0.5LF*d[m.base+a],d[MID+b]-0.5LF*d[m.base+b]);
    double kick=-d[0]/DT*(d[DVEL+m.axis*p.n+a]+d[DVEL+m.axis*p.n+b]);
    double dj=0.25LF*G*force*(h.x+h.y)+kick*m.weight;
    double dw=kick*jump-d[0]/DT*diff*mass;
    double ddiff=0.5LF*dj-d[0]/DT*m.weight*mass;
    return CorrectionSeed(mass,dw,dj,ddiff,depth,trace,side*water*flow.yz);
}
double transposeLoad(int k) {
    if(!liveCell(k) || inBand(k)) return 0.0LF;
    double value=-0.5LF*dot(velocityAt(DVEL,k),velocityAt(VEL,k));
    for(int i=0;i<4;i++){
        bool high=(i&1)!=0;
        int f=cellFace(k,i/2,high);
        ProjectedFace m=projectedFace(f);
        if(m.wall) value+=0.5LF*G*elevation(k)*limitedSeed(f,m.a,m.b,m.axis)[1+m.axis];
        if(m.weight!=0.0LF){
            CorrectionSeed t=pullCorrection(f,m);
            value+=high?0.5LF*t.depth.x-t.diff:0.5LF*t.depth.y+t.diff;
        }
    }
    return value;
}
void pullProjectedFace(int f) {
    ProjectedFace m=projectedFace(f);
    int a=m.a,b=m.b;
    d[AFACES+f]=0.0LF;d[AFACES+NF+f]=0.0LF;
    if(inBand(a) || inBand(b)){
        // The shared correction consumes the average of ten explicit
        // fluxes. The exterior pressure RHS also sees the same water.
        dvec3 value=limitedSeed(f,a,b,m.axis);
        value.x+=DT/d[0]*((b>=0?d[DELTA+b]:0.0LF)-(a>=0?d[DELTA+a]:0.0LF));
        dvec2 pressure=pressureSeed(a,b,m.axis);
        for(int j=0;j<3;j++) d[AFACES+f+j*NF]=0.1LF*value[j];
        for(int j=0;j<2;j++) d[AFACES+f+(3+j)*NF]=0.1LF*pressure[j];
        d[ADIS+f]=0.0LF;
        return;
    }
    if(!m.wall && m.weight==0.0LF){pullFace(f);return;}
    TraceSeed left=TraceSeed(dvec3(0.),dvec4(0.),0.0LF),right=left;
    if(m.wall) {
        int k=max(a,b);
        double depth=G*elevation(k)*limitedSeed(f,a,b,m.axis)[1+m.axis];
        dvec2 pressure=pressureSeed(a,b,m.axis);
        d[AFACES+(a<0?NF:0)+f]=depth;
        double term=G*d[MID+k]*(pressure.x+pressure.y);
        if(a>=0) left.q.x=term;else right.q.x=term;
    } else {
        CorrectionSeed t=pullCorrection(f,m);
        double adj=d[DELTA+b]-d[DELTA+a];
        double mass=t.water+(DT/d[0])*adj;
        double dw=t.weight-adj*(d[MASK+b]-d[MASK+a]);
        double tau=0.5LF*DT/d[0],h=0.5LF*(d[MID+a]+d[MID+b]);
        double jump=jumpAt(a,b),residual=jump-0.5LF*(d[m.base+a]+d[m.base+b]);
        double u=averageMomentum(m)/h;
        double dm=mass*(1.0LF-0.5LF*sign(u)*residual/h);
        double dh=mass*(0.5LF*abs(u)*residual/h-tau*G*jump)+tau*G*tau*dw;
        double dj=t.jump-mass*(0.5LF*abs(u)+tau*G*h);
        double da=0.25LF*abs(u)*mass,kick=0.5LF*tau*G*dm;
        left.bed=-dj;right.bed=dj;
        d[AFACES+f]=t.depth.x-dj+kick*d[m.base+a];
        d[AFACES+NF+f]=t.depth.y+dj+kick*d[m.base+b];
        left.q.x=t.trace.x+0.5LF*dh;right.q.x=t.trace.y+0.5LF*dh;
        left.q[1+m.axis]=0.5LF*dm;right.q[1+m.axis]=0.5LF*dm;
        left.grad.x=da+0.5LF*t.trace.x+kick*d[FIRST+a];
        right.grad.x=da-0.5LF*t.trace.y+kick*d[FIRST+b];
        if(d[FACES+f]>=0.0LF) left.grad.zw=t.velocity;else right.grad.zw=t.velocity;
    }
    d[ADIS+f]=0.0LF;
    storeTrace(f,0,left);storeTrace(f,1,right);
}
