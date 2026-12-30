// SPDX-License-Identifier: AGPL-3.0-only
// FloodWarp local_pressure.py and _leaf_pressure.py.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
// Symmetric projection on signed subfaces, with one immutable packed graph.
// area + incidence^T diag(weight) incidence. The residual is a volume.
#define ROWS p.diag
#define LEVEL p.bc
#define LAST_LEVEL p.ac
#define MG(j,k) indices[p.xc+12*(j)+(k)]
#define SIZE(j) MG(j,0)
#define LINKS_AT(j) MG(j,1)
#define BASE(j) MG(j,5)
#define INV(j) (BASE(j)+SIZE(j))
#define RHS(j) (BASE(j)+2*SIZE(j))
#define SOL(j) (BASE(j)+3*SIZE(j))
#define TEMP(j) (BASE(j)+4*SIZE(j))
#define WEIGHT(j) (BASE(j)+5*SIZE(j))
#define LOAD p.nc
#define DELTA (LOAD+ROWS)
#define DIR (DELTA+ROWS)
#define AP (DIR+ROWS)
#define SUMS (AP+ROWS)
#define RHO s[20]
#define TOL s[21]
#define STEPS s[22]
#define ACTIVE_CG s[23]
#define SCALE s[24]
#define PRESSURE_ROW(k) indices[p.anchor+(k)]
#define PRESSURE_FACE(f) indices[p.x+(f)]

// The pressure correction uses the normal, time-centred speed of
// each trace. Remove only the predictor's explicit normal acceleration.
double projectedSpeed(int f,int k,int side,int axis,double width) {
    int normal=axis==0?SX:SY;
    dvec3 q=stateAt(MID,k);
    double u=(q[1+axis]+0.5LF*DT*G*d[FIRST+k]*d[normal+k]/width)/q.x;
    dvec4 grad=d[GEOM+(2+2*side)*M+f]*fieldAt(SX,k)+d[GEOM+(3+2*side)*M+f]*fieldAt(SY,k);
    return u+(1.0LF-(grad.x-grad.y)/q.x)*grad[2+axis];
}
double projectedJump(int f,int a,int b,int axis,double dz) {
    int tangent=axis==0?SY:SX;
    return (d[FIRST+b]-d[FIRST+a])+dz+(d[GEOM+(5-axis)*M+f]*d[tangent+b]-d[GEOM+(3-axis)*M+f]*d[tangent+a]);
}
bool projectFace(int f,int e) {
    d[WEIGHT(0)+e]=0.0LF;
    int a=indices[LEFT+f],b=indices[RIGHT+f],axis=indices[AXIS+f];
    dvec3 qa=stateAt(FIRST,a),qb=stateAt(FIRST,b);
    double dz=d[BED+b]-d[BED+a],ha=qa.x,hb=qb.x;
    double cutDepth=min(ha-max(dz,0.0LF),hb+min(dz,0.0LF));
    if(cutDepth<=DRY) return false;
    int normal=axis==0?SX:SY;
    double jump=projectedJump(f,a,b,axis,dz);
    if(abs(jump)>0.3LF*cutDepth) return false;
    double va=abs(qa[axis+1])/ha,vb=abs(qb[axis+1])/hb;
    if(va>sqrt(G*ha) || vb>sqrt(G*hb)) return false;
    double wa=d[WIDTH+axis*p.n+a],wb=d[WIDTH+axis*p.n+b];
    if(DT*(sqrt(G*max(ha,hb))+max(va,vb))<0.32LF*min(wa,wb)) return false;
    double depth=0.5LF*(ha+hb-abs(dz)),tau=0.5LF*DT;
    double sa=d[normal+a],sb=d[normal+b];
    double ua=projectedSpeed(f,a,0,axis,wa),ub=projectedSpeed(f,b,1,axis,wb);
    double speed=(wb*ua+wa*ub)/(wa+wb);
    double mismatch=jump-0.5LF*(sa+sb);
    double scale=tau*G*depth/(0.5LF*(wa+wb));
    double nu=min(sqrt(G*depth),0.36LF*min(wa,wb)/DT);
    d[WEIGHT(0)+e]=scale*tau*d[GEOM+f];
    d[FACES+f]=speed*depth-0.5LF*max(nu,abs(speed))*mismatch-scale*jump;
    d[FACES+M+f]=-0.5LF*max(0.0LF,nu-abs(speed))*depth*(ub-ua);
    d[FACES+3*M+f]=jump;d[FACES+4*M+f]=depth;
    return true;
}
void pressureCorrection(int e) {
    double weight=d[WEIGHT(0)+e];
    if(weight==0.0LF) return;
    int f=indices[p.parent+e],a=indices[LEFT+f],b=indices[RIGHT+f],axis=indices[AXIS+f];
    double da=d[DELTA+PRESSURE_ROW(a)],db=d[DELTA+PRESSURE_ROW(b)];
    double water=d[FACES+f]-weight*(db-da)/(DT*d[GEOM+f]);
    int i=water>=0.0LF?a:b,j=water>=0.0LF?2:4;
    dvec4 slope=d[GEOM+j*M+f]*fieldAt(SX,i)+d[GEOM+(j+1)*M+f]*fieldAt(SY,i);
    dvec3 q=stateAt(MID,i);
    dvec2 flux=water*(q.yz/q.x+slope.zw);
    flux[axis]+=d[FACES+M+f];
    double wa=d[WIDTH+axis*p.n+a],wb=d[WIDTH+axis*p.n+b];
    double jump=d[FACES+3*M+f]+0.5LF*(db-da);
    double depth=max(0.0LF,d[FACES+4*M+f]+0.25LF*(da+db));
    double force=G*depth*jump/(wa+wb);
    d[FACES+f]=water;d[FACES+M+f]=flux.x;d[FACES+2*M+f]=flux.y;
    d[FACES+3*M+f]=-wa*force;d[FACES+4*M+f]=wb*force;
}
double diagonal(int j,int i) {
    double value=d[BASE(j)+i];
    for(int a=indices[MG(j,2)+i];a<indices[MG(j,2)+i+1];a++)
        value+=d[WEIGHT(j)+indices[MG(j,4)+a]];
    return value;
}
double action(int j,int i,int x) {
    double xi=d[x+i],y=d[BASE(j)+i]*xi;
    for(int a=indices[MG(j,2)+i];a<indices[MG(j,2)+i+1];a++){
        y+=d[WEIGHT(j)+indices[MG(j,4)+a]]*(xi-d[x+indices[MG(j,3)+a]]);
    }
    return y;
}
double blockSum(double value) {
    partial[lane]=value;barrier();
    for(int i=128;i>0;i/=2) {
        if(lane<i) partial[lane]+=partial[lane+i];
        barrier();
    }
    return partial[0];
}
void storeSum(double value) {
    double total=blockSum(value);
    if(lane==0) d[SUMS+group]=total;
}
double finalSum(){
    double value=0.0LF;
    for(int i=lane;i<(ROWS+255)/256;i+=256) value+=d[SUMS+i];
    return blockSum(value);
}
// With a diagonal preconditioner the new preconditioned residual
// is available as soon as the residual is written. Reduce both norms
// together and keep the original unscaled norm for physical acceptance.
// TEMP(0) is scratch for prolongation, unused on a single level.
shared dvec2 pairSum[256];
dvec2 reducePair(dvec2 value) {
    pairSum[lane]=value;barrier();
    for(int i=128;i>0;i/=2) {
        if(lane<i) pairSum[lane]+=pairSum[lane+i];
        barrier();
    }
    return pairSum[0];
}
void storeResidual(double r) {
    if(LAST_LEVEL!=0) {
        storeSum(r*r);
        return;
    }
    double z=0.0LF;
    if(id<ROWS) {
        z=d[INV(0)+id]*r;
        d[SOL(0)+id]=z;
    }
    dvec2 sums=reducePair(dvec2(r*r,z*r));
    if(lane==0) {
        d[SUMS+group]=sums.x;
        d[TEMP(0)+group]=sums.y;
    }
}
double residualNorm(bool first) {
    if(LAST_LEVEL!=0) return finalSum();
    dvec2 value=dvec2(0.0LF);
    for(int i=lane;i<(ROWS+255)/256;i+=256)
        value+=dvec2(d[SUMS+i],d[TEMP(0)+i]);
    dvec2 sums=reducePair(value);
    if(lane==0) {
        SCALE=first || RHO==0.0LF ? 0.0LF : sums.y/RHO;
        RHO=sums.y;
    }
    return sums.x;
}
void enableCycle(bool run) {
    ACTIVE_CG=run?1.0LF:0.0LF;
    for(int j=0;j<=LAST_LEVEL;j++) dispatchSize(24+4*j,run?(SIZE(j)+255)/256:0);
}
void pressureStep(){
#ifdef LF_GR_SYSTEM
    if(s[10]==0.0LF || s[6]!=0.0LF) return;
    double b=0.0LF;
    if(id<ROWS){
        int k=indices[p.b+id];
        // Action loads already contain db - dA*x or an adjoint seed.
        // The matrix and its preconditioner are unchanged.
        double diag0=p.offset>=3?0.0LF:diagonal(0,id);
        if(p.offset>=3) b=d[LOAD+id];
        else d[INV(0)+id]=1.0LF/diag0;
        if(p.offset<3 && diag0!=d[AREA+k]){
            for(int e=rowBegin(k);e<rowBegin(k+1);e++){
                int linkId=edgeAt(e),f=abs(linkId)-1;
                double rate=d[FACES+f]*d[GEOM+f];
                b+=linkId>0?-rate:rate;
            }
            b*=DT;
        }
        d[LOAD+id]=b;d[RHS(0)+id]=b;d[DELTA+id]=0.0LF;d[DIR+id]=0.0LF;
    }
    storeResidual(b);
#elif defined(LF_GR_LINKS)
    if(s[10]==0.0LF || s[6]!=0.0LF || id>=LINKS_AT(LEVEL)) return;
    int j=LEVEL-1;
    double total=0.0LF;
    for(int a=indices[MG(j,9)+id];a<indices[MG(j,9)+id+1];a++)
        total+=d[WEIGHT(j)+indices[MG(j,10)+a]];
    d[WEIGHT(LEVEL)+id]=total;
#elif defined(LF_GR_REFRESH)
    if(s[10]!=0.0LF && s[6]==0.0LF && id<SIZE(LEVEL)) d[INV(LEVEL)+id]=1.0LF/diagonal(LEVEL,id);
#elif defined(LF_GR_INIT)
    if(s[6]!=0.0LF) return;
    if(s[10]==0.0LF) {if(lane==0) enableCycle(false);return;}
    double norm2=residualNorm(true);
    if(lane==0){
        TOL=max(p.offset>=3?1.e-288LF:d[9],1.e-18LF*norm2);
        STEPS=0.0LF;
        if(LAST_LEVEL!=0) RHO=0.0LF;
        enableCycle(norm2>TOL);
    }
#elif defined(LF_GR_SMOOTH)
    if(id<SIZE(LEVEL)) d[SOL(LEVEL)+id]=(LEVEL==LAST_LEVEL?1.0LF:2.0LF/3.0LF)*d[INV(LEVEL)+id]*d[RHS(LEVEL)+id];
#elif defined(LF_GR_RESTRICT)
    if(id>=SIZE(LEVEL)) return;
    int j=LEVEL-1;
    double total=0.0LF;
    for(int a=indices[MG(j,7)+id];a<indices[MG(j,7)+id+1];a++){
        int k=indices[MG(j,8)+a];
        total+=d[RHS(j)+k]-action(j,k,SOL(j));
    }
    d[RHS(LEVEL)+id]=total;
#elif defined(LF_GR_PROLONG)
    if(id<SIZE(LEVEL)) d[TEMP(LEVEL)+id]=d[SOL(LEVEL)+id]+d[SOL(LEVEL+1)+indices[MG(LEVEL,6)+id]];
#elif defined(LF_GR_POST)
    if(id>=SIZE(LEVEL)) return;
    double residual=d[RHS(LEVEL)+id]-action(LEVEL,id,TEMP(LEVEL));
    d[SOL(LEVEL)+id]=d[TEMP(LEVEL)+id]+(2.0LF/3.0LF)*d[INV(LEVEL)+id]*residual;
#elif defined(LF_GR_DOT)
    storeSum(id<ROWS?d[SOL(0)+id]*d[RHS(0)+id]:0.0LF);
#elif defined(LF_GR_BETA)
    if(ACTIVE_CG==0.0LF) return;
    double rho=finalSum();
    if(lane==0){SCALE=STEPS==0.0LF?0.0LF:rho/RHO;RHO=rho;}
#elif defined(LF_GR_DIRECTION)
    if(id<ROWS) d[DIR+id]=d[SOL(0)+id]+SCALE*d[DIR+id];
#elif defined(LF_GR_ACTION)
    double value=0.0LF;
    if(id<ROWS){
        double y=action(0,id,DIR);
        d[AP+id]=y;value=y*d[DIR+id];
    }
    storeSum(value);
#elif defined(LF_GR_ALPHA)
    if(ACTIVE_CG==0.0LF) return;
    double denom=finalSum();
    if(lane==0) SCALE=RHO/denom;
#elif defined(LF_GR_UPDATE)
    double r=0.0LF;
    if(id<ROWS){
        d[DELTA+id]+=SCALE*d[DIR+id];
        r=d[RHS(0)+id]-SCALE*d[AP+id];d[RHS(0)+id]=r;
    }
    storeResidual(r);
#elif defined(LF_GR_NEXT)
    if(ACTIVE_CG==0.0LF) return;
    double norm2=residualNorm(false);
    if(lane==0){
        STEPS+=1.0LF;
        enableCycle(norm2>TOL && STEPS<200.0LF);
    }
#elif defined(LF_GR_RESIDUAL)
    if(s[10]==0.0LF || ACTIVE_CG!=0.0LF) return;
    double r=id<ROWS?d[LOAD+id]-action(0,id,DELTA):0.0LF;
    storeSum(r*r);
#elif defined(LF_GR_CHECK)
    if(s[10]==0.0LF) return;
    if(ACTIVE_CG!=0.0LF){
        if(lane==0){s[6]=1.0LF;s[10]=0.0LF;}
        return;
    }
    double ratio=finalSum()/TOL;
    if(lane==0){
        s[6]=0.0LF;
        if(!finite64(ratio) || ratio>1.01LF){s[0]=5.0LF;s[10]=0.0LF;return;}
        if(STEPS>0.0LF) s[17]+=1.0LF;
        s[18]+=STEPS;s[19]=max(s[19],sqrt(ratio));
    }
#elif defined(LF_GR_CORRECT)
    if(s[10]!=0.0LF && id<p.kids) pressureCorrection(id);
#endif
}
