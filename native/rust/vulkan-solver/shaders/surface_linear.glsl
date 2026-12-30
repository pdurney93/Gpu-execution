// SPDX-License-Identifier: AGPL-3.0-only
// Fixed-clock linearization of FloodWarp's Hancock step. All decisions
// (including the dry threshold and shock sensor) use primal values.
// The optional workspace is disjoint from the checkpointed state.
#define AQ p.src
#define ASOIL (AQ+3*p.n)
#define ABED (ASOIL+p.n)
#define AN (ABED+p.n)
#define ARAIN (AN+p.n)
#define ASINK (ARAIN+p.n)
#define AMULT (ASINK+p.n)
#define AF0 (AMULT+p.n)
#define AFD (AF0+p.n)
#define AK (AFD+p.n)
#define ASTAGE (AK+p.n)
#define ARATES (ASTAGE+NF)
#define ALEVELX (ARATES+p.anchor)
#define ALEVELY (ALEVELX+p.b)
#define ADIS (ALEVELY+p.x)
#define AVOL (ADIS+NF)
#define ALINK (AVOL+NF)
#define AFIRST (ALINK+14*p.offset)
#define ATAKEN (AFIRST+3*p.n)
#define AMID (ATAKEN+p.n)
#define ASX (AMID+3*p.n)
#define ASY (ASX+4*p.n)
#define ALIMIT (ASY+4*p.n)
#define AFACES (ALIMIT+p.n)

void saveWeights(int slot,int base,int i) {
    s[slot]=double(i<0?-1:i-base);
    if(i>=0) {
        s[slot+1]=(s[16]-d[i])/(d[i+1]-d[i]);
        s[slot+2]=DT/(d[i+1]-d[i]);
    }
}
double linearCurve(int slot,int curve,double frac) {
    int i=int(s[slot]);
    if(i<0) return 0.0LF;
    double w=s[slot+1]+frac*s[slot+2];
    return mix(d[curve+i],d[curve+i+1],w);
}

// Jacobian of the split source. Each coefficient is reused by its transpose.
struct SourceMap {
    double scale;
    double first; // partial of second uptake wrt the first uptake
    dvec3 damper; // partials wrt initial depth, input, loss
    dvec3 take;   // partials wrt initial depth, input, constant sink rate
    dvec4 soil;   // partials wrt history, f0, fd, conductivity
};
SourceMap sourceMap(int k,dvec3 q,bool second) {
    double halfDt=0.5LF*DT;
    double added=halfDt*rainAt(k,second?s[12]:s[11]);
    double carry=unmetContact(k,second,halfDt);
    double loss=d[SINK+k]+carry,available=q.x+added;
    double wet=0.0LF,sink=1.0LF;
    dvec4 ds=dvec4(0.0LF);
    if(p.parent!=0) {
        double f0=d[SOIL_PARAMS+k],fd=d[SOIL_PARAMS+p.n+k],cond=d[SOIL_PARAMS+2*p.n+k];
        loss+=cond;ds.w=1.0LF;
        if(f0!=cond && available>0.0LF) {
            double history=d[SOIL+k]+(second?d[TAKEN+k]:0.0LF);
            double decay=attenuation(history/fd),initial=(f0-cond)*decay;
            dvec4 di=dvec4(-initial/fd,decay,initial*history/(fd*fd),-decay);
            double demand=halfDt*(loss+initial);
            double mid=0.5LF*min(available,demand);
            double factor=attenuation(mid/fd),extra=initial*factor;
            loss+=extra;
            ds+=factor*di;
            ds.z+=extra*mid/(fd*fd);
            if(available<demand) wet=-0.5LF*extra/fd;
            else {
                sink-=0.5LF*halfDt*extra/fd;
                ds-=0.5LF*halfDt*extra/fd*(di+dvec4(0.,0.,0.,1.));
            }
        }
    }
    double taken=min(available,halfDt*loss);
    SourceMap m;
    m.take=halfDt*dvec3(wet,wet,sink);
    m.soil=halfDt*ds;
    if(available<halfDt*loss) {m.take=dvec3(1.,1.,0.);m.soil=dvec4(0.);}
    m.first=0.0LF;
    if(carry>0.0LF && available>=halfDt*loss) {
        m.first=-1.0LF;
        m.take.z+=halfDt;
    }
    m.scale=0.0LF;m.damper=dvec3(0.);
    double h=available-taken;
    if(h<=DRY || q.x==0.0LF) return m;
    if(taken==0.0LF) {m.scale=1.0LF;return m;}
    if(added<=0.0LF) {
        m.scale=h/q.x;
        m.damper=dvec3(1.0LF-m.scale,1.,-1.)/q.x;
        return m;
    }
    double diff=added-taken,inv=2.0LF/(q.x+h);
    dvec3 dd=dvec3(0.,1.,-1.);
    dvec3 dinv=-0.5LF*inv*inv*dvec3(2.,1.,-1.);
    if(abs(diff)>1.e-5LF*q.x) {
        double r=0.5LF*diff*inv;
        if(abs(r)<0.01LF) {
            double rr=r*r,poly=1.0LF+rr*(1.0LF/3.0LF+rr*(0.2LF+rr/7.0LF));
            dinv=poly*dinv+inv*r*(1.0LF/3.0LF+rr*(0.4LF+rr*3.0LF/7.0LF))*(diff*dinv+inv*dd);
            inv*=poly;
        } else {
            inv=logRatio(h/q.x)/diff;
            dinv=(dvec3(-diff/(h*q.x),1.0LF/h,-1.0LF/h)-inv*dd)/diff;
        }
    }
    m.scale=attenuation(taken*inv);
    m.damper=-m.scale*(taken*dinv+dvec3(0.,0.,inv));
    return m;
}
dvec3 linearSource(int k,dvec3 q,dvec3 dq,bool second,out double dtaken) {
    SourceMap m=sourceMap(k,q,second);
    double rate=d[ARAIN+k];
    if(p.anchor>0) rate+=d[AMULT+k]*(second?s[12]:s[11])
        +d[MULTIPLIER+k]*linearCurve(80,ARATES,second?0.75LF:0.25LF);
    double added=0.5LF*DT*rate;
    double history=d[ASOIL+k]+(second?d[ATAKEN+k]:0.0LF);
    dtaken=dot(m.take,dvec3(dq.x,added,d[ASINK+k]))
        +dot(m.soil,dvec4(history,d[AF0+k],d[AFD+k],d[AK+k]));
    if(second && ROUTED_CONTACT) dtaken+=m.first*d[ATAKEN+k];
    double ds=dot(m.damper,dvec3(dq.x,added,dtaken));
    return dvec3(dq.x+added-dtaken,m.scale*dq.yz+ds*q.yz);
}
dvec3 linearDrag(int k,dvec3 q,dvec3 dq,double dn) {
    if(q.x<=DRY) return dvec3(dq.x,0.,0.);
    double n=d[ROUGH+k],speed=length(q.yz);
    if(n==0.0LF || speed==0.0LF) return dq;
    double t=0.5LF*DT*G*n*n*speed/power73(q.x);
    double dt=t*(2.0LF*dn/n+dot(q.yz,dq.yz)/(speed*speed)-(7.0LF/3.0LF)*dq.x/q.x);
    double m=1.0LF/(1.0LF+t);
    return dvec3(dq.x,m*(dq.yz-m*dt*q.yz));
}
void linearStart(int k) {
    dvec3 q=stateAt(WATER,k);
    double taken,dtaken;
    dvec3 dq=linearSource(k,q,stateAt(AQ,k),false,dtaken);
    putState(AFIRST,k,linearDrag(k,source(q,k,false,taken),dq,d[AN+k]));
    d[ATAKEN+k]=dtaken;
}

// A slope uses either centered neighbours or a one-sided open boundary
// stencil. Keep its stencil and limiter weights for gather-only pullbacks.
struct SlopeMap {
    int i,j,l;
    double left,right;
    bool single;
    bool oneSided;
    dvec4 dl,dr;
    dvec2 cap;
};
bool slopeMap(int k,int axis,dvec3 q,dvec2 u,out SlopeMap m) {
    int rule=(int(d[p.scale+k])>>(14*axis))&16383;
    if(rule==0) return false;
    int i=neighbor(k,axis,-1),l=neighbor(k,axis,1);
    m.oneSided=i<0 || l<0;
    m.single=false;
    if(m.oneSided) {
        int side=i>=0?1:-1;
        m.i=k;m.j=i>=0?i:l;
        m.l=neighbor(m.j,axis,-side);
        m.left=-double(side)*incrementScale(k,k,m.j,axis);
        m.single=m.l<0 || d[FIRST+m.l]<=DRY;
        m.right=m.single?0.0LF:-double(side)*incrementScale(k,m.j,m.l,axis);
    } else {
        m.i=i;m.j=k;m.l=l;
        m.left=incrementScale(k,k,i,axis);
        m.right=incrementScale(k,k,l,axis);
    }
    for(int j=0;j<4;j++) {
        int code=(rule>>(3*j))&7;
        m.dl[j]=code==1?1.0LF:(code==3?2.0LF:(code==5?0.5LF:0.0LF));
        m.dr[j]=code==2?1.0LF:(code==4?2.0LF:(code==5?0.5LF:0.0LF));
    }
    m.cap=dvec2(0.);
    if((rule>>12)!=0) {
        dvec4 a,b;
        bool compressed;
        if(!slopeInputs(k,axis,q,u,a,b,compressed)) return false;
        dvec2 h=m.dl.xy*a.xy+m.dr.xy*b.xy;
        double cap=min(abs(a.y),abs(b.y));
        double ratio=cap/abs(h.y);
        m.cap=-ratio*h.x/h.y*dvec2(m.dl.y,m.dr.y);
        m.dl.x*=ratio;m.dr.x*=ratio;
        m.dl.y=double((rule>>12)==1);m.dr.y=1.0LF-m.dl.y;
        m.cap+=h.x/h.y*dvec2(m.dl.y,m.dr.y);
    }
    return true;
}
dvec4 linearPrimitive(int k) {
    dvec3 q=stateAt(FIRST,k),dq=stateAt(AFIRST,k);
    double dz=d[ABED+k];
    return dvec4(dq.x+dz,dz,(dq.yz-dq.x*velocity(q,k))*d[RECIP+k]);
}
dvec4 linearSlope(int k,int axis,dvec3 q,dvec2 u) {
    SlopeMap m;
    if(!slopeMap(k,axis,q,u,m)) return dvec4(0.);
    dvec4 center=linearPrimitive(m.j);
    dvec4 a=m.left*(center-linearPrimitive(m.i));
    dvec4 b=m.single?a:m.right*(linearPrimitive(m.l)-center);
    dvec4 t=m.dl*a+m.dr*b;
    t.x+=dot(m.cap,dvec2(a.y,b.y));
    if(m.oneSided) t.zw=dvec2(0.);
    return t;
}
void linearPredict(int k,double duration) {
    dvec3 q=stateAt(FIRST,k),dq=stateAt(AFIRST,k);
    dvec4 dx=dvec4(0.),dy=dvec4(0.);
    if(q.x>DRY && d[p.scale+k]!=0.0LF) {
        dvec4 a=slopesAt(SX,k),b=slopesAt(SY,k);
        dvec2 u=velocity(q,k),du=(dq.yz-u*dq.x)*d[RECIP+k];
        dx=linearSlope(k,0,q,u);
        dy=linearSlope(k,1,q,u);
        dvec2 h=-0.5LF*duration/dvec2(xSize(k),ySize(k));
        dvec2 jump=dvec2(a.x-a.y,b.x-b.y);
        dvec2 djump=dvec2(dx.x-dx.y,dy.x-dy.y);
        double dh=dot(h,u*jump+q.x*dvec2(a.z,b.w));
        double ddh=dot(h,du*jump+u*djump+dq.x*dvec2(a.z,b.w)+q.x*dvec2(dx.z,dy.w));
        dvec2 dv=h.x*u.x*a.zw+h.y*u.y*b.zw+G*h*dvec2(a.x,b.x);
        dvec2 ddv=h.x*(u.x*dx.zw+du.x*a.zw)+h.y*(u.y*dy.zw+du.y*b.zw)+G*h*dvec2(dx.x,dy.x);
        dq+=dvec3(ddh,du*dh+u*ddh+dq.x*dv+q.x*ddv);
    }
    putState(AMID,k,dq);putSlopes(ASX,k,dx);putSlopes(ASY,k,dy);
}

// Directional and reverse actions share this gradient with respect to
// the two wet traces (hL, uL, hR, uR). The selected fan straddles zero.
dvec4 pressureGradient(double hl,double u,double hr,double w,
                       double cl,double cr,double sl,double sr) {
    double left=abs(u)/cl,right=abs(w)/cr,theta=max(left,right);
    if(theta>=1.0LF) return dvec4(0.);
    dvec4 sensor=left>right?dvec4(-0.5LF*left/hl,sign(u)/cl,0.,0.)
                              :dvec4(0.,0.,-0.5LF*right/hr,sign(w)/cr);
    dvec4 low=u-cl<w-cr?dvec4(-0.5LF*G/cl,1.,0.,0.):dvec4(0.,0.,-0.5LF*G/cr,1.);
    dvec4 high=u+cl>w+cr?dvec4(0.5LF*G/cl,1.,0.,0.):dvec4(0.,0.,0.5LF*G/cr,1.);
    double width=sr-sl, factor=-sl*sr/width, h=0.5LF*(hl+hr);
    dvec4 df=(sl*sl*high-sr*sr*low)/(width*width);
    dvec4 dp=h*df+factor*dvec4(.5,0.,.5,0.);
    return (w-u)*((1.0LF-theta)*dp-h*factor*sensor)
        +(1.0LF-theta)*h*factor*dvec4(0.,-1.,0.,1.);
}

// Linearize the HLL contact flux on the accepted wave and upwind branches.
dvec3 linearContact(dvec3 l,dvec3 r,dvec3 dl,dvec3 dr) {
    dvec2 u=l.x>DRY?l.yz:dvec2(0.),w=r.x>DRY?r.yz:dvec2(0.);
    dvec2 du=l.x>DRY?dl.yz:dvec2(0.),dw=r.x>DRY?dr.yz:dvec2(0.);
    double cl=sqrt(G*l.x),cr=sqrt(G*r.x);
    double dcl=cl>0.0LF?0.5LF*G*dl.x/cl:0.0LF;
    double dcr=cr>0.0LF?0.5LF*G*dr.x/cr:0.0LF;
    double sl=min(u.x-cl,w.x-cr),sr=max(u.x+cl,w.x+cr);
    double dsl=u.x-cl<w.x-cr?du.x-dcl:dw.x-dcr;
    double dsr=u.x+cl>w.x+cr?du.x+dcl:dw.x+dcr;
    if(l.x>DRY && r.x<=DRY) {
        sl=u.x-cl;sr=u.x+2.0LF*cl;dsl=du.x-dcl;dsr=du.x+2.0LF*dcl;
    }
    if(l.x<=DRY && r.x>DRY) {
        sl=w.x-2.0LF*cr;sr=w.x+cr;dsl=dw.x-2.0LF*dcr;dsr=dw.x+dcr;
    }
    dl.yz=l.x*dl.yz+dl.x*l.yz;
    dr.yz=r.x*dr.yz+dr.x*r.yz;
    l.yz*=l.x;r.yz*=r.x;
    dvec3 fl=dvec3(l.y,l.y*u.x+0.5LF*G*l.x*l.x,l.y*u.y);
    dvec3 fr=dvec3(r.y,r.y*w.x+0.5LF*G*r.x*r.x,r.y*w.y);
    dvec3 dfl=dvec3(dl.y,l.y*du+dl.y*u);dfl.y+=G*l.x*dl.x;
    dvec3 dfr=dvec3(dr.y,r.y*dw+dr.y*w);dfr.y+=G*r.x*dr.x;
    if(sl>=0.0LF) return dfl;
    if(sr<=0.0LF) return dfr;
    dvec3 f=(sr*fl-sl*fr+sl*sr*(r-l))/(sr-sl);
    dvec3 df=(dsr*(fl-f)-dsl*(fr-f)+sr*dfl-sl*dfr+
        (dsl*sr+sl*dsr)*(r-l)+sl*sr*(dr-dl))/(sr-sl);
    double a=l.x*(u.x-sl),b=r.x*(sr-w.x);
    if(a+b>0.0LF) df.z=sr*a+sl*b>=0.0LF?df.x*u.y+f.x*du.y:df.x*w.y+f.x*dw.y;
    if(LOW_FROUDE && l.x>DRY && r.x>DRY)
        df.y+=dot(pressureGradient(l.x,u.x,r.x,w.x,cl,cr,sl,sr),dvec4(dl.x,du.x,dr.x,dw.x));
    return df;
}
struct FaceMap {
    int a,b,axis,kind;
    double rise;
    dvec3 l,r;
    dvec4 ga,gb;
    dmat3x4 stageMap;
};
bool faceMap(int f,out FaceMap m) {
    faceCells(f,m.a,m.b);
    bool left=liveCell(m.a),right=liveCell(m.b),vertical=f>=FX;
    if(!left && !right) return false;
    if(!left) m.a=-1;
    if(!right) m.b=-1;
    m.axis=int(vertical);m.kind=indices[p.n+f];
    bool wetA=left && d[MID+m.a]>0.0LF,wetB=right && d[MID+m.b]>0.0LF;
    if(!wetA && !wetB && (m.kind!=3 || left==right)) return false;
    int base=vertical?SY:SX;
    m.ga=wetA?slopesAt(base,m.a):dvec4(0.);
    m.gb=wetB?slopesAt(base,m.b):dvec4(0.);
    m.rise=left && right?(d[BED+m.b]-d[BED+m.a])-0.5LF*(m.ga.y+m.gb.y):0.0LF;
    if(left) m.l=traceAt(m.a,m.ga,0.5LF,m.rise,vertical);
    if(right) m.r=traceAt(m.b,m.gb,-0.5LF,-m.rise,vertical);
    if(left!=right) {
        dvec3 inside=left?m.l:m.r,ghost=inside;
        if(m.kind<=1) ghost.y=-ghost.y;
        if(m.kind==3) {
            double level=d[STAGE+f];
            if(vertical && p.x>0) level=s[14];
            if(!vertical && p.b>0) level=s[13];
            double h=max(0.0LF,level-d[BED+(left?m.a:m.b)]-0.5LF*(m.ga.y-m.gb.y));
            ghost=stageTrace(inside,h,left?1.0LF:-1.0LF,m.stageMap);
        }
        if(left) m.r=ghost;else m.l=ghost;
    }
    return true;
}
dvec3 linearTrace(int k,dvec4 grad,dvec4 dg,double side,double rise,double drise,bool vertical) {
    if(k<0 || d[MID+k]==0.0LF) return dvec3(0.);
    dvec3 q=stateAt(MID,k),dq=stateAt(AMID,k);
    double delta=side*(grad.x-grad.y),dd=side*(dg.x-dg.y);
    double h=q.x+delta-max(0.0LF,rise);
    double dh=h>0.0LF?dq.x+dd-(rise>0.0LF?drise:0.0LF):0.0LF;
    dvec2 du=dvec2(0.);
    if(q.x+delta>DRY && q.x>DRY) {
        dvec2 u=(q.yz+side*(q.x-delta)*grad.zw)*d[MID_RECIP+k];
        du=(dq.yz+side*((dq.x-dd)*grad.zw+(q.x-delta)*dg.zw)-dq.x*u)*d[MID_RECIP+k];
    }
    return dvec3(dh,vertical?du.yx:du);
}
bool closedOutflow(FaceMap m) {
    if(m.kind!=2 || (m.a>=0 && m.b>=0)) return false;
    double speed;
    double water=contactFlux(m.l,m.r,dvec2(0.),speed).x;
    return m.a>=0?water<0.0LF:water>0.0LF;
}
void linearFace(int f) {
    FaceMap m;
    if(!faceMap(f,m)) {
        for(int i=0;i<5;i++) d[AFACES+i*NF+f]=0.0LF;
        return;
    }
    bool left=m.a>=0,right=m.b>=0,vertical=m.axis==1;
    int base=vertical?ASY:ASX;
    dvec4 a=left && d[MID+m.a]>0.0LF?slopesAt(base,m.a):dvec4(0.);
    dvec4 b=right && d[MID+m.b]>0.0LF?slopesAt(base,m.b):dvec4(0.);
    double dr=left && right?d[ABED+m.b]-d[ABED+m.a]-0.5LF*(a.y+b.y):0.0LF;
    dvec3 l=linearTrace(m.a,m.ga,a,0.5LF,m.rise,dr,vertical);
    dvec3 r=linearTrace(m.b,m.gb,b,-0.5LF,-m.rise,-dr,vertical);
    if(left!=right) {
        dvec3 ghost=left?l:r;
        if(m.kind<=1) ghost.y=-ghost.y;
        if(m.kind==3) {
            double level=d[ASTAGE+f];
            if(vertical && p.x>0) level=linearCurve(86,ALEVELY,0.5LF);
            if(!vertical && p.b>0) level=linearCurve(83,ALEVELX,0.5LF);
            double dh=level-d[ABED+(left?m.a:m.b)]-0.5LF*(a.y-b.y);
            ghost=dvec4(ghost,dh)*m.stageMap;
        }
        if(left) r=ghost;else l=ghost;
    }
    dvec2 pressure=G*dvec2(m.l.x*l.x,m.r.x*r.x);
    dvec3 q=linearContact(m.l,m.r,l,r);
    if(left!=right && m.kind<=1) q.xz=dvec2(0.);
    if(closedOutflow(m)) q=dvec3(0.,left?pressure.x:pressure.y,0.);
    d[AFACES+f]=q.x;
    d[AFACES+NF+f]=vertical?q.z:q.y;
    d[AFACES+2*NF+f]=vertical?q.y:q.z;
    d[AFACES+3*NF+f]=pressure.x;d[AFACES+4*NF+f]=pressure.y;
}

dvec4 outward(int k,int base) {
    int w=k+k/NX,b=FX+k;
    return dvec4(-d[base+w],d[base+w+1],-d[base+b],d[base+b+NX]);
}
dvec4 drainWeights(int k) {
    return dvec4(DT/xSize(k),DT/xSize(k),DT/ySize(k),DT/ySize(k));
}
void linearLimit(int k) {
    double value=0.0LF;
    if(d[LIMITER+k]<1.0LF) {
        dvec4 flows=outward(k,FACES),weights=drainWeights(k);
        double loss=dot(max(flows,0.0LF),weights);
        double change=dot(mix(dvec4(0.),outward(k,AFACES),greaterThan(flows,dvec4(0.))),weights);
        value=((1.0LF-2e-15LF)*d[AFIRST+k]-d[LIMITER+k]*change)/loss;
    }
    d[ALIMIT+k]=value;
}
dvec3 faceVector(int base,int f) {
    return dvec3(d[base+f],d[base+NF+f],d[base+2*NF+f]);
}
dvec3 linearLimited(int f,int a,int b) {
    dvec3 q=faceVector(FACES,f),dq=faceVector(AFACES,f);
    int donor=q.x>=0.0LF?a:b;
    return donor<0?dq:dq*d[LIMITER+donor]+q*d[ALIMIT+donor];
}
dvec3 beforeDrag(int k) {
    int w=k+k/NX,b=FX+k;
    return transported(k,limitedFlux(w,neighbor(k,0,-1),k),limitedFlux(w+1,k,neighbor(k,0,1)),
        limitedFlux(b,neighbor(k,1,-1),k),limitedFlux(b+NX,k,neighbor(k,1,1)));
}
void postLinear(int f,double value,double width) {
    d[ADIS+f]=value;
    d[AVOL+f]+=DT*width*value;
}
void linearUpdate(int k) {
    int w=k+k/NX,b=FX+k;
    int east=neighbor(k,0,1),north=neighbor(k,1,1);
    dvec3 fw=linearLimited(w,neighbor(k,0,-1),k),fe=linearLimited(w+1,k,east);
    dvec3 fs=linearLimited(b,neighbor(k,1,-1),k),fn=linearLimited(b+NX,k,north);
    fw.y-=d[AFACES+4*NF+w];fe.y-=d[AFACES+3*NF+w+1];
    fs.z-=d[AFACES+4*NF+b];fn.z-=d[AFACES+3*NF+b+NX];
    double x=DT/xSize(k),yy=DT/ySize(k);
    dvec3 dq=stateAt(AFIRST,k)+x*(fw-fe)+yy*(fs-fn);
    if(d[MID+k]>0.0LF) {
        dq.y-=x*G*(d[AMID+k]*d[SX+k]+d[MID+k]*d[ASX+k]);
        dq.z-=yy*G*(d[AMID+k]*d[SY+k]+d[MID+k]*d[ASY+k]);
    }
    dvec3 q=beforeDrag(k);
    double dtaken;
    dq=linearSource(k,drag(q,k),linearDrag(k,q,dq,d[AN+k]),true,dtaken);
    putState(AQ,k,dq);d[ASOIL+k]+=d[ATAKEN+k]+dtaken;
    postLinear(w,fw.x,ySize(k));postLinear(b,fs.x,xSize(k));
    if(east<0) postLinear(w+1,fe.x,ySize(k));
    if(north<0) postLinear(b+NX,fn.x,xSize(k));
}
