// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp hancock_pressure.py and _surface_pressure.py.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
// The two shared links are the positive east/north weights of I + L.
// No previous trial solution or preconditioner enters the next RHS.
#define LOCAL ((OPTIONS & 512)!=0)
#define CANDIDATE (s[26]!=0.0LF)
#define BAND (s[27]!=0.0LF)
#define GRAVITY ((OPTIONS & 256)!=0)
#define PROJECT (s[20]!=0.0LF)
#define BOUND s[21]
#define SOLVE (s[22]!=0.0LF)
#define TOL2 s[23]
#define DEGREE s[24]
#define HMAX s[25]
#define PACKED_ROWS (int(control[144])*16)
#define USE_PACKED (PACKED_ROWS < p.n/2)
#define EAST p.colour
#define NORTH (EAST+p.n)
#define INV (NORTH+p.n)
#define RHS (INV+p.n)
#define DELTA (RHS+p.n)
#define WORK (DELTA+p.n)
#define DIR (WORK+p.n)
#define AP (DIR+p.n)
#define MASK (AP+p.n)
#define PARTS (MASK+p.n)
#define STAT (p.bc+66)

bool inBand(int k) {
    return LOCAL && BAND && k>=0 && k<p.n && (LINEARIZED?d[p.col+k]:d[MASK+k])!=0.0LF;
}
double jumpAt(int a,int b) {
    return (d[FIRST+b]-d[FIRST+a])+(d[BED+b]-d[BED+a]);
}
bool smoothWater(int a,int b,double jump) {
    double h=min(d[FIRST+a],d[FIRST+b]);
    return h>DRY && abs(jump)<0.05LF*h && abs(d[BED+b]-d[BED+a])<h;
}
double exposure(int a,int b,int prev) {
    if(b<0) return 0.0LF;
    double ha=d[FIRST+a],hb=d[FIRST+b],dz=d[BED+b]-d[BED+a];
    double jump=hb-ha+dz;
    if(!smoothWater(a,b,jump)) return max(ha-max(dz,0.0LF),hb+min(dz,0.0LF));
    if(prev<0 || d[FIRST+prev]<=DRY) return 0.0LF;
    double curvature=abs(jump-jumpAt(prev,a));
    return min(min(ha,hb),min(d[FIRST+prev],125.0LF*curvature));
}
dvec4 screenCell(int k) {
    if(LOCAL && LINEARIZED && k<p.n) d[p.col+k]=0.0LF;
    if(!TILED && LOCAL && k<p.n) {d[MASK+k]=0.0LF;d[AP+k]=0.0LF;}
    if(!liveCell(k)) return dvec4(0.0LF);
    dvec3 q=stateAt(FIRST,k);
    int w=k+k/NX,b=FX+k;
    double exposed=0.0LF;
    if(indices[p.n+w]>=2 || indices[p.n+w+1]>=2 ||
       indices[p.n+b]>=2 || indices[p.n+b+NX]>=2) exposed=q.x;
    for(int axis=0;axis<2;axis++)
        exposed=max(exposed,exposure(k,neighbor(k,axis,1),neighbor(k,axis,-1)));
    if(LOCAL) d[AP+k]=exposed;
    double speed=(abs(q.y)+abs(q.z))*d[RECIP+k];
    return dvec4(q.x,max(G*exposed,0.25LF*speed*speed),
                 speed*speed>0.25LF*G*q.x?1.0LF:0.0LF,speed);
}
shared dvec4 grPartial[256];
dvec4 combineGravity(dvec4 value,bool sumFirst) {
    grPartial[lane]=value;
    barrier();
    for(int j=128;j>0;j/=2) {
        if(lane<j) {
            dvec4 a=grPartial[lane],b=grPartial[lane+j];
            dvec4 v4=max(a,b);
            if(sumFirst) v4.x=a.x+b.x;
#ifdef SW_GR_MATRIX
            v4.z=double(uint(a.z)|uint(b.z));
#endif
            grPartial[lane]=v4;
        }
        barrier();
    }
    return grPartial[0];
}
// Only the hydraulic screen can omit retired tiles. The pressure
// residual uses a full-raster reduction even for a packed solve.
#if defined(SW_GR_SCREEN) || defined(SW_GR_CHOOSE)
#define GR_GROUPS (TILED?int(control[4]):blocks)
#else
#define GR_GROUPS blocks
#endif
void writePart(dvec4 value) {
    if(lane==0) for(int i=0;i<4;i++) d[PARTS+i*GR_GROUPS+group]=value[i];
}
dvec4 reduceGravity(bool sumFirst) {
    dvec4 acc=dvec4(0.0LF);
    for(int i=lane;i<GR_GROUPS;i+=256) {
        dvec4 v4=dvec4(d[PARTS+i],d[PARTS+GR_GROUPS+i],d[PARTS+2*GR_GROUPS+i],d[PARTS+3*GR_GROUPS+i]);
        double total=acc.x+v4.x;
        acc=max(acc,v4);
        if(sumFirst) acc.x=total;
    }
    return combineGravity(acc,sumFirst);
}
void chooseGravity(dvec4 sig) {
    HMAX=sig.x;
    double cap=0.5LF*CFL*d[0]/d[5];
    bool candidate=sig.z==0.0LF && HMAX>DRY && G*HMAX>=16.0LF*cap*cap;
    s[20]=candidate && G*HMAX>=16.0LF*sig.y?1.0LF:0.0LF;
    BOUND=HMAX>DRY?d[0]/max(sig.w/CFL,0.5LF*sqrt(G*HMAX)):1.e100LF;
    s[22]=0.0LF;
    s[26]=candidate && !PROJECT?1.0LF:0.0LF;
    s[27]=0.0LF;
    control[136]=0u;control[137]=0u;control[144]=0u;
}
// True means that the face is complete. All other faces use the original
// hydrostatic contact-HLL function and enter the same continuity equation.
bool gravityFace(int f,int a,int b,int base,int axis) {
    bool left=liveCell(a),right=liveCell(b);
    int links=axis==0?EAST:NORTH;
    if(a>=0 && a<p.n) d[links+a]=0.0LF;
    if(inBand(a) || inBand(b)) return true;
    if(left && right) {
        double jump=jumpAt(a,b);
        if(!smoothWater(a,b,jump) || min(d[MID+a],d[MID+b])<=DRY) return false;
        double tau=0.5LF*DT/d[0];
        double h=0.5LF*(d[MID+a]+d[MID+b]);
        double scale=tau*G*h;
        int normal=MID+(axis+1)*p.n;
        double m=0.5LF*(d[normal+a]+d[normal+b]);
        m+=0.5LF*tau*G*(d[FIRST+a]*d[base+a]+d[FIRST+b]*d[base+b]);
        double residual=jump-0.5LF*(d[base+a]+d[base+b]);
        d[links+a]=scale*tau;
        d[FACES+f]=m-0.5LF*abs(m/h)*residual-scale*jump;
        return true;
    }
    if(indices[p.n+f]>1) return false;
    for(int j=0;j<5;j++) d[FACES+j*NF+f]=0.0LF;
    return true;
}
double diagonal(int k) {
    double value=1.0LF+d[EAST+k]+d[NORTH+k];
    if(k%NX!=0) value+=d[EAST+k-1];
    if(k>=NX) value+=d[NORTH+k-NX];
    return value;
}
// Differentiate the converged projection A u = b with A = I + L.
// Keep topology fixed. A perturbation on an absent link has no effect.
// MASK holds the accepted u while the existing solver computes du or
// the adjoint w. The pressure matrix is symmetric in cell coordinates.
double linkDirection(int i,int j,int links,int direction) {
    if(d[links+i]==0.0LF) return 0.0LF;
    return d[direction+i]*(d[MASK+i]-d[MASK+j]);
}
double pressureDirection(int k) {
    if(p.option>=3) return d[WORK+k];
    double rhs=d[FACES+k];
    if(p.option==2) return rhs;
    if(k%NX!=0) rhs+=linkDirection(k-1,k,EAST,FACES+p.n);
    if((k+1)%NX!=0) rhs-=linkDirection(k,k+1,EAST,FACES+p.n);
    if(k>=NX) rhs+=linkDirection(k-NX,k,NORTH,FACES+2*p.n);
    if(k+NX<p.n) rhs-=linkDirection(k,k+NX,NORTH,FACES+2*p.n);
    return rhs;
}
double linkCotangent(int i,int j,int links) {
    if(d[links+i]==0.0LF) return 0.0LF;
    return -(d[DELTA+i]-d[DELTA+j])*(d[MASK+i]-d[MASK+j]);
}
dvec4 matrixCell(int k) {
    double diag=diagonal(k);
    int w=k+k/NX,b=FX+k;
    double rhs=0.0LF;
    if(p.option!=0) rhs=pressureDirection(k);
    else if(liveCell(k) && !inBand(k)) rhs=(DT/d[0])*((d[FACES+w]-d[FACES+w+1])+(d[FACES+b]-d[FACES+b+NX]));
    d[RHS+k]=rhs;
    d[INV+k]=1.0LF/diag;
    // Solve isolated rows exactly in both ping-pong vectors. No
    // coupled row can read a skipped value through a nonzero link.
    d[DELTA+k]=diag==1.0LF?rhs:0.0LF;
    d[WORK+k]=rhs*d[INV+k];
    uint bit=diag>1.0LF?1u<<uint(lane/16):0u;
    return dvec4(rhs*rhs,diag,double(bit),0.0LF);
}
#ifdef SW_GR_MATRIX
// A segment is 16 adjacent rows. Reserve them once per workgroup while
// reducing the RHS. The PCG direction vector is dead on polynomial steps.
shared uint segmentBase;
void packPressure(uint mask) {
    if(mask==0u) return;
    if(lane==0) segmentBase=atomicAdd(control[144],uint(bitCount(mask)));
    barrier();
    if(lane<16 && (mask & (1u<<lane))!=0u) {
        int prior=bitCount(mask & ((1u<<lane)-1u));
        d[DIR+int(segmentBase)+prior]=double(group*256+lane*16);
    }
}
#endif

int pressureRow(int slot) {
    if(!USE_PACKED) return slot;
    if(slot>=PACKED_ROWS) return p.n;
    return int(d[DIR+slot/16])+slot%16;
}
double pressureAction(int i,int x) {
    double c=d[x+i],v0=c;
    if(i%NX!=0) v0+=d[EAST+i-1]*(c-d[x+i-1]);
    if((i+1)%NX!=0) v0+=d[EAST+i]*(c-d[x+i+1]);
    if(i>=NX) v0+=d[NORTH+i-NX]*(c-d[x+i-NX]);
    if(i+NX<p.n) v0+=d[NORTH+i]*(c-d[x+i+NX]);
    return v0;
}
void selectGravity(dvec4 metric) {
    // A derivative direction can be arbitrarily small. Use a relative
    // residual there so changing its scale does not drop small actions.
    double floor2=p.option==0?1.e-24LF*double(p.n):tiny;
    TOL2=max(floor2,1.e-18LF*metric.x);
    DEGREE=0.0LF;
    if(!finite64(metric.x+metric.y)) {atomicOr(control[0],1u);return;}
    if(metric.x<=TOL2) return;
    // D^-1 A has spectrum in [1-r,1+r], r=1-1/max(D). A fixed
    // polynomial removes per-iteration reductions. Check b-Ax afterwards.
    double radius=0.4LF;
    if(metric.y<=1.0LF/0.6LF) DEGREE=14.0LF;
    else if(metric.y<=1.0LF/0.21LF && (p.n>4096 || (OPTIONS&512)!=0)) {
        radius=0.79LF;DEGREE=32.0LF;
    } else if(metric.y<=6.25LF && p.n>4096) {
        radius=0.84LF;DEGREE=40.0LF;
    } else {
        DEGREE=-1.0LF;
        return;
    }
    double weight=2.0LF;
    for(int i=1;i<int(DEGREE);i++) {
        weight=1.0LF/(1.0LF-0.25LF*radius*radius*weight);
        s[40+i]=weight;
    }
    d[STAT+2]+=DEGREE;
    if(USE_PACKED) {
        d[STAT+8]+=1.0LF;
        d[STAT+9]+=double(PACKED_ROWS);
    }
}
void sweepGravity(int i) {
    int x=(p.pass%2==1)?WORK:DELTA;
    int previous=(p.pass%2==1)?DELTA:WORK;
    double sum=0.0LF;
    if(i>0) sum+=d[EAST+i-1]*d[x+i-1];
    if(i+1<p.n) sum+=d[EAST+i]*d[x+i+1];
    if(i>=NX) sum+=d[NORTH+i-NX]*d[x+i-NX];
    if(i+NX<p.n) sum+=d[NORTH+i]*d[x+i+NX];
    double update=d[INV+i]*(d[RHS+i]+sum);
    d[previous+i]=update+(s[40+p.pass]-1.0LF)*(update-d[previous+i]);
}

#ifdef SW_GR_PCG
// Small or unusually stiff systems. A single workgroup can synchronize
// the full recurrence without fences or a host convergence loop.
shared double sums[256];
double dotSum(double value) {
    sums[lane]=value;
    barrier();
    for(int j=128;j>0;j/=2) {
        if(lane<j) sums[lane]+=sums[lane+j];
        barrier();
    }
    double result=sums[0];
    barrier();
    return result;
}
void pressurePCG() {
    double rho=0.0LF;
    for(int i=lane;i<p.n;i+=256) {
        double r=d[RHS+i];
        d[DELTA+i]=0.0LF;
        d[WORK+i]=r;
        d[DIR+i]=d[INV+i]*r;
        rho+=r*d[DIR+i];
    }
    memoryBarrierBuffer();
    rho=dotSum(rho);
    for(int j=0;j<200;j++) {
        double denominator=0.0LF;
        for(int i=lane;i<p.n;i+=256) {
            double t=pressureAction(i,DIR);
            d[AP+i]=t;
            denominator+=t*d[DIR+i];
        }
        denominator=dotSum(denominator);
        if(denominator<=0.0LF || !finite64(denominator)) break;
        double stepSize=rho/denominator,rr=0.0LF,rhoNext=0.0LF;
        for(int i=lane;i<p.n;i+=256) {
            d[DELTA+i]+=stepSize*d[DIR+i];
            double r=d[WORK+i]-stepSize*d[AP+i];
            d[WORK+i]=r;
            rr+=r*r;
            rhoNext+=r*r*d[INV+i];
        }
        if(lane==0) d[STAT+1]+=1.0LF;
        rr=dotSum(rr);
        if(rr<=TOL2 || !finite64(rr)) break;
        rhoNext=dotSum(rhoNext);
        double coeff=rhoNext/rho;
        for(int i=lane;i<p.n;i+=256)
            d[DIR+i]=d[WORK+i]*d[INV+i]+coeff*d[DIR+i];
        memoryBarrierBuffer();
        barrier();
        rho=rhoNext;
    }
}
#endif
double halfForce(int a,int b,double weight) {
    if(weight==0.0LF) return 0.0LF;
    return weight*(jumpAt(a,b)+0.5LF*(d[DELTA+b]-d[DELTA+a]));
}
dvec4 midpointCell(int i) {
    double residual=d[RHS+i]-pressureAction(i,DELTA);
    if(p.option!=0) {
        d[WORK+i]=d[DELTA+i];
        if(p.option==2) {
            d[DIR+i]=linkCotangent(i,i+1,EAST);
            d[AP+i]=linkCotangent(i,i+NX,NORTH);
        }
        return dvec4(residual*residual,0.0LF,0.0LF,0.0LF);
    }
    if(inBand(i)) return dvec4(residual*residual,0.0LF,0.0LF,0.0LF);
    double change=d[INV+i]==1.0LF?d[RHS+i]:d[DELTA+i];
    double h=d[FIRST+i]+0.5LF*change;
    dvec2 u=dvec2(0.0LF);
    if(d[FIRST+i]>DRY && h>DRY) {
        dvec2 force=dvec2(halfForce(i,i+1,d[EAST+i]),halfForce(i,i+NX,d[NORTH+i]));
        if(i%NX!=0) force.x+=halfForce(i-1,i,d[EAST+i-1]);
        if(i>=NX) force.y+=halfForce(i-NX,i,d[NORTH+i-NX]);
        double kick=0.5LF*DT*G*d[FIRST+i]/d[0];
        u=(stateAt(MID,i).yz+kick*dvec2(d[SX+i],d[SY+i])-force*d[0]/DT)/h;
    }
    if(LINEARIZED) {
        d[p.part+i]=d[MID+p.n+i];d[p.part+p.n+i]=d[MID+2*p.n+i];
    }
    d[MID+p.n+i]=u.x;
    d[MID+2*p.n+i]=u.y;
    bool reject=h<0.0LF || !finite64(h+u.x+u.y);
    return dvec4(residual*residual,abs(u.x)+abs(u.y),reject?1.0LF:0.0LF,0.0LF);
}
void checkGravity(dvec4 metrics) {
    if(metrics.y>0.0LF) BOUND=min(BOUND,d[0]*CFL/metrics.y);
    double ratio=metrics.x/TOL2;
    bool failed=!finite64(ratio) || ratio>1.01LF;
    if(failed || metrics.z!=0.0LF) BOUND=min(BOUND,0.5LF*DT);
    if(failed) d[STAT+3]+=1.0LF;
    if(DT<=BOUND && control[0]==0u) {
        d[STAT]+=1.0LF;
        if(BAND) {
            d[STAT+5]+=1.0LF;
            d[STAT+6]+=double(control[136]);
            d[STAT+7]=max(d[STAT+7],double(control[136]));
        }
        d[STAT+4]=max(d[STAT+4],sqrt(ratio));
    }
}
void correctGravity(int f) {
    bool alongY=f>=FX;
    int b=f-FX,a=b-NX;
    if(!alongY) {
        int col=f%(NX+1);
        b=f-f/(NX+1);
        a=col==0?-1:b-1;
        if(col==NX) b=-1;
    }
    if(inBand(a) || inBand(b)) return;
    int base=alongY?SY:SX;
    double weight=a<0?0.0LF:d[(alongY?NORTH:EAST)+a];
    if(weight==0.0LF) {
        bool left=liveCell(a);
        if(left!=liveCell(b) && indices[p.n+f]<=1) {
            int cell=left?a:b;
            double h=d[FIRST+cell]+0.5LF*d[DELTA+cell];
            double ref=0.5LF*G*d[MID+cell]*d[MID+cell];
            d[FACES+(alongY?2:1)*NF+f]=0.5LF*G*h*h;
            d[FACES+3*NF+f]=ref;
            d[FACES+4*NF+f]=ref;
        }
        return;
    }
    double diff=d[DELTA+b]-d[DELTA+a];
    double water=d[FACES+f]-weight*(d[0]/DT)*diff;
    int donor=water>=0.0LF?a:b;
    double side=donor==a?0.5LF:-0.5LF;
    dvec2 u=stateAt(MID,donor).yz+side*slopesAt(base,donor).zw;
    double ha=d[FIRST+a]+0.5LF*d[DELTA+a],hb=d[FIRST+b]+0.5LF*d[DELTA+b];
    double press=0.25LF*G*(ha*ha+hb*hb);
    double pa=d[MID+a]+0.5LF*d[base+a],pb=d[MID+b]-0.5LF*d[base+b];
    double force=0.25LF*G*(ha+hb)*(jumpAt(a,b)+0.5LF*diff);
    d[FACES+f]=water;
    d[FACES+NF+f]=water*u.x+(alongY?0.0LF:press);
    d[FACES+2*NF+f]=water*u.y+(alongY?press:0.0LF);
    d[FACES+3*NF+f]=press-force+0.5LF*G*(pa-ha)*(pa+ha);
    d[FACES+4*NF+f]=press+force+0.5LF*G*(pb-hb)*(pb+hb);
}
