// SPDX-License-Identifier: AGPL-3.0-only
// FloodWarp by Lincoln Agritech Ltd and Patrick Durney.
// Shared by rectangular and signed-grid actions on a fixed branch.
void exchangePartials(dvec3 q,double added,double taken,out double scale,out dvec3 damper) {
    scale=0.0LF;damper=dvec3(0.);
    double h=(q.x+added)-taken;
    if(h<=DRY || q.x==0.0LF) return;
    if(taken==0.0LF) {scale=1.0LF;return;}
    if(added<=0.0LF) {
        scale=h/q.x;
        damper=dvec3(1.0LF-scale,1.,-1.)/q.x;
        return;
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
    scale=attenuation(taken*inv);
    damper=-scale*(taken*dinv+dvec3(0.,0.,inv));
}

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
void pullContact(dvec3 aTrace,dvec3 bTrace,dvec3 seed,out dvec3 l,out dvec3 r) {
    dvec2 u=aTrace.x>DRY?aTrace.yz:dvec2(0.),w=bTrace.x>DRY?bTrace.yz:dvec2(0.);
    double cl=sqrt(G*aTrace.x),cr=sqrt(G*bTrace.x);
    double sl=min(u.x-cl,w.x-cr),sr=max(u.x+cl,w.x+cr);
    bool dryRight=aTrace.x>DRY && bTrace.x<=DRY,dryLeft=aTrace.x<=DRY && bTrace.x>DRY;
    if(dryRight) {sl=u.x-cl;sr=u.x+2.0LF*cl;}
    if(dryLeft) {sl=w.x-2.0LF*cr;sr=w.x+cr;}
    dvec3 zero=dvec3(0.);
    if(sl>=0.0LF) {l=pullPhysical(aTrace,zero,seed,dvec2(0.),0.0LF);r=zero;return;}
    if(sr<=0.0LF) {r=pullPhysical(bTrace,zero,seed,dvec2(0.),0.0LF);l=zero;return;}
    dvec3 left=dvec3(aTrace.x,aTrace.x*aTrace.yz),right=dvec3(bTrace.x,bTrace.x*bTrace.yz);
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
    l=pullPhysical(aTrace,-sl*sr*t,sr*t,du,dl);
    r=pullPhysical(bTrace,sl*sr*t,-sl*t,dw,dr);
    if(LOW_FROUDE && aTrace.x>DRY && bTrace.x>DRY) {
        dvec4 dp=seed.y*pressureGradient(aTrace.x,u.x,bTrace.x,w.x,cl,cr,sl,sr);
        l.xy+=dp.xy;r.xy+=dp.zw;
    }
}
