// SPDX-License-Identifier: AGPL-3.0-only
// Implicit differentiation of FloodWarp's packed signed pressure operator.
// The projection, limiter, viscosity and donor branches are held fixed.
// A = area + B^T W B, A dx = db - B^T dW B x, A^T z = seed.
// The two systems share the primal conductances and V-cycle.
bool isProjected(int f) {
    int edge=PRESSURE_FACE(f);
    return edge>=0 && d[WEIGHT(0)+edge]>0.0LF;
}
double loadDual(int k) {
    if(k<0) return 0.0LF;
    int row=PRESSURE_ROW(k);
    return row>=0?d[HAS_LOAD+row]*d[DELTA+row]:0.0LF;
}
double loadSeed(int f,int a,int b) {
    return DT*d[GEOM+f]*(loadDual(b)-loadDual(a));
}
struct ProjectionFace {
    int a,b,axis;
    double wa,wb,ua,ub,dz,depth,jump,mismatch,speed,scale,wave,nu;
};
ProjectionFace projectionAt(int f) {
    ProjectionFace m;
    m.a=indices[LEFT+f];m.b=indices[RIGHT+f];m.axis=indices[AXIS+f];
    int normal=m.axis==0?SX:SY;
    m.wa=d[WIDTH+m.axis*p.n+m.a];m.wb=d[WIDTH+m.axis*p.n+m.b];
    m.ua=projectedSpeed(f,m.a,0,m.axis,m.wa);
    m.ub=projectedSpeed(f,m.b,1,m.axis,m.wb);
    m.dz=d[BED+m.b]-d[BED+m.a];
    m.depth=0.5LF*(d[FIRST+m.a]+d[FIRST+m.b]-abs(m.dz));
    m.jump=projectedJump(f,m.a,m.b,m.axis,m.dz);
    m.mismatch=m.jump-0.5LF*(d[normal+m.a]+d[normal+m.b]);
    m.speed=(m.wb*m.ua+m.wa*m.ub)/(m.wa+m.wb);
    m.scale=DT*G*m.depth/(m.wa+m.wb);
    m.wave=sqrt(G*m.depth);
    m.nu=min(m.wave,0.36LF*min(m.wa,m.wb)/DT);
    return m;
}
double tangentSpeed(int f,int k,int side,int axis,double width) {
    Side q=readSide(f,k,side,false),v=readSide(f,k,side,true);
    double h=q.q.x,acc=0.5LF*DT*G/width;
    double normal=d[(axis==0?SX:SY)+k],dn=d[(axis==0?ASX:ASY)+k];
    double u0=(q.q[1+axis]+acc*d[FIRST+k]*normal)/h;
    double du=(v.q[1+axis]+acc*(d[AFIRST+k]*normal+d[FIRST+k]*dn)-u0*v.q.x)/h;
    double r=(q.grad.x-q.grad.y)/h;
    double dr=(v.grad.x-v.grad.y-r*v.q.x)/h;
    return du+(1.0LF-r)*v.grad[2+axis]-dr*q.grad[2+axis];
}
void tangentProjected(int f) {
    ProjectionFace m=projectionAt(f);
    double da=d[AFIRST+m.a],db=d[AFIRST+m.b],dz=d[ABED+m.b]-d[ABED+m.a];
    double dh=0.5LF*(da+db-sign(m.dz)*dz);
    int normal=m.axis==0?ASX:ASY,tangent=m.axis==0?ASY:ASX;
    double dj=db-da+dz+d[GEOM+(5-m.axis)*M+f]*d[tangent+m.b]-d[GEOM+(3-m.axis)*M+f]*d[tangent+m.a];
    double dm=dj-0.5LF*(d[normal+m.a]+d[normal+m.b]);
    double dua=tangentSpeed(f,m.a,0,m.axis,m.wa),dub=tangentSpeed(f,m.b,1,m.axis,m.wb);
    double du=(m.wb*dua+m.wa*dub)/(m.wa+m.wb);
    double dnu=m.nu==m.wave?0.5LF*G*dh/m.wave:0.0LF;
    double ds=sign(m.speed)*du;
    double dl=m.nu>abs(m.speed)?dnu:ds;
    double mu=max(0.0LF,m.nu-abs(m.speed)),dmu=mu>0.0LF?dnu-ds:0.0LF;
    double dscale=m.scale*dh/m.depth;
    d[ATRACE+f]=m.depth*du+m.speed*dh-0.5LF*(max(m.nu,abs(m.speed))*dm+dl*m.mismatch)
        -m.scale*dj-dscale*m.jump;
    d[ATRACE+M+f]=0.5LF*DT*d[GEOM+f]*dscale;
    d[ATRACE+2*M+f]=-0.5LF*((dmu*m.depth+mu*dh)*(m.ub-m.ua)+mu*m.depth*(dub-dua));
    d[ATRACE+3*M+f]=dj;d[ATRACE+4*M+f]=dh;
}
void tangentCorrection(int f) {
    int a=indices[LEFT+f],b=indices[RIGHT+f],axis=indices[AXIS+f];
    int i=PRESSURE_ROW(a),j=PRESSURE_ROW(b);
    double da=d[PREVIOUS_DELTA+i],db=d[PREVIOUS_DELTA+j];
    double xa=d[DELTA+i],xb=d[DELTA+j];
    double weight=d[WEIGHT(0)+PRESSURE_FACE(f)];
    double flow=d[RAW+f],df=d[ATRACE+f]-(d[ATRACE+M+f]*(db-da)+weight*(xb-xa))/(DT*d[GEOM+f]);
    int k=flow>=0.0LF?a:b,t=flow>=0.0LF?0:1;
    Side q=readSide(f,k,t,false),v=readSide(f,k,t,true);
    dvec2 velocity=q.q.yz/q.q.x;
    dvec2 flux=df*(velocity+q.grad.zw)+flow*((v.q.yz-velocity*v.q.x)/q.q.x+v.grad.zw);
    flux[axis]+=d[ATRACE+2*M+f];
    double wa=d[WIDTH+axis*p.n+a],wb=d[WIDTH+axis*p.n+b];
    double dz=d[BED+b]-d[BED+a];
    double jump=projectedJump(f,a,b,axis,dz)+0.5LF*(db-da);
    double h=0.5LF*(d[FIRST+a]+d[FIRST+b]-abs(dz))+0.25LF*(da+db);
    double dj=d[ATRACE+3*M+f]+0.5LF*(xb-xa);
    double dh=d[ATRACE+4*M+f]+0.25LF*(xa+xb);
    double force=h>0.0LF?G*(h*dj+jump*dh)/(wa+wb):0.0LF;
    putFlux(ATRACE,f,dvec3(df,flux));
    d[ATRACE+3*M+f]=-wa*force;d[ATRACE+4*M+f]=wb*force;
}
void correctionSeeds(int f) {
    int a=indices[LEFT+f],b=indices[RIGHT+f],axis=indices[AXIS+f];
    double da=d[DELTA+PRESSURE_ROW(a)],db=d[DELTA+PRESSURE_ROW(b)];
    dvec2 pressure;
    dvec3 v=pullAccept(f,pressure);
    bool positive=d[RAW+f]>=0.0LF;
    Side q=readSide(f,positive?a:b,positive?0:1,false);
    double flow=v.x+dot(v.yz,q.q.yz/q.q.x+q.grad.zw);
    double wa=d[WIDTH+axis*p.n+a],wb=d[WIDTH+axis*p.n+b];
    double dz=d[BED+b]-d[BED+a];
    double jump=projectedJump(f,a,b,axis,dz)+0.5LF*(db-da);
    double h=0.5LF*(d[FIRST+a]+d[FIRST+b]-abs(dz))+0.25LF*(da+db);
    double force=G*(wb*pressure.y-wa*pressure.x)/(wa+wb);
    double dh=h>0.0LF?force*jump:0.0LF,dj=max(h,0.0LF)*force;
    double diff=0.5LF*dj-flow*d[WEIGHT(0)+PRESSURE_FACE(f)]/(DT*d[GEOM+f]);
    d[ATRACE+f]=0.25LF*dh-diff;d[ATRACE+M+f]=0.25LF*dh+diff;
    d[ATRACE+2*M+f]=flow;d[ATRACE+3*M+f]=dj;d[ATRACE+4*M+f]=dh;
    d[ATRACE+5*M+f]=v.y;d[ATRACE+6*M+f]=v.z;
}
void projectionLoad(int i,bool reverse) {
    int k=indices[p.b+i];
    double rhs=0.0LF,x=d[DELTA+i];
    bool used=diagonal(0,i)!=d[AREA+k];
    if(used) {
        for(int e=rowBegin(k);e<rowBegin(k+1);e++) {
            int edge=edgeAt(e),f=abs(edge)-1;
            if(!reverse) rhs+=(edge>0?-DT:DT)*d[GEOM+f]*d[ATRACE+f];
            if(!isProjected(f)) continue;
            if(reverse) rhs+=d[ATRACE+(edge>0?0:M)+f];
            else {
                int other=indices[(edge>0?RIGHT:LEFT)+f];
                rhs+=d[ATRACE+M+f]*(d[DELTA+PRESSURE_ROW(other)]-x);
            }
        }
    }
    d[LOAD+i]=rhs;d[PREVIOUS_DELTA+i]=x;d[HAS_LOAD+i]=used?1.0LF:0.0LF;
}

// Pull a projected trace back through its predictor and normal acceleration.
// Store the direct slope and depth contributions separately from the trace.
void pullProjected(int f) {
    ProjectionFace m=projectionAt(f);
    double flow=d[RAW+f],seed=d[ATRACE+2*M+f]+loadSeed(f,m.a,m.b);
    dvec2 flux=dvec2(d[ATRACE+5*M+f],d[ATRACE+6*M+f]);
    double visc=flux[m.axis];
    double diff=d[PREVIOUS_DELTA+PRESSURE_ROW(m.b)]-d[PREVIOUS_DELTA+PRESSURE_ROW(m.a)];
    double weight=-seed*diff/(DT*d[GEOM+f]);
    double mu=max(0.0LF,m.nu-abs(m.speed));
    double depth=d[ATRACE+4*M+f]+m.speed*seed
        +(d[WEIGHT(0)+PRESSURE_FACE(f)]*weight-m.scale*m.jump*seed)/m.depth
        -0.5LF*mu*(m.ub-m.ua)*visc;
    double speed=m.depth*seed;
    double viscosity=-0.5LF*m.depth*(m.ub-m.ua)*visc;
    double velocity=-0.5LF*mu*m.depth*visc;
    double rate=-0.5LF*m.mismatch*seed;
    double mismatch=-0.5LF*max(m.nu,abs(m.speed))*seed;
    double jump=d[ATRACE+3*M+f]+mismatch-m.scale*seed;
    if(mu>0.0LF) {
        speed-=sign(m.speed)*viscosity;
        if(m.nu==m.wave) depth+=0.5LF*G*(rate+viscosity)/m.wave;
    } else speed+=sign(m.speed)*rate;
    for(int side=0;side<2;side++) {
        int k=side==0?m.a:m.b;
        double orientation=side==0?-1.0LF:1.0LF;
        double width=side==0?m.wa:m.wb;
        double uSeed=(side==0?m.wb:m.wa)*speed/(m.wa+m.wb)+orientation*velocity;
        Side q=readSide(f,k,side,false);
        Side v=Side(dvec3(0.),dvec4(0.),orientation*(jump-0.5LF*sign(m.dz)*depth));
        double h=q.q.x,acc=0.5LF*DT*G/width;
        double normal=d[(m.axis==0?SX:SY)+k];
        double u0=(q.q[m.axis+1]+acc*d[FIRST+k]*normal)/h;
        double r=(q.grad.x-q.grad.y)/h;
        v.q[1+m.axis]=uSeed/h;
        v.q.x=uSeed*(-u0+q.grad[2+m.axis]*r)/h;
        v.grad[2+m.axis]=uSeed*(1.0LF-r);
        v.grad.xy=dvec2(-1.,1.)*uSeed*q.grad[2+m.axis]/h;
        if(side==(flow>=0.0LF?0:1)) {
            v.q.yz+=flow*flux/h;
            v.q.x-=flow*dot(flux,q.q.yz)/(h*h);
            v.grad.zw+=flow*flux;
        }
        int at=EXTRAS+3*side*M+f;
        d[at]=0.5LF*depth+orientation*jump+uSeed*acc*normal/h;
        d[at+M]=-0.5LF*mismatch+uSeed*acc*d[FIRST+k]/h;
        d[at+2*M]=orientation*jump*d[GEOM+(3-m.axis+2*side)*M+f];
        storeSide(f,side,v);
    }
}
