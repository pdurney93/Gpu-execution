// SPDX-License-Identifier: AGPL-3.0-only
// Shared FloodWarp rectangular and leaf Hancock physics.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
// Only the Manning exponent uses the native optional single-precision
// shortcut. Retain range-safe FP64 arithmetic elsewhere.
double positiveRoot(double h) {
    if(h==0.0LF) return 0.0LF;
    int e;
    double m=frexp(h,e);
    // [3/3] Pade approximation of cbrt(m) about 1, followed by one
    // cubic Halley correction. Bound the seed error below 6e-8 by
    // keeping the mantissa between sqrt(1/2) and sqrt(2).
    if(m<0.7071067811865475244LF) {m+=m;e--;}
    double a=((7.0LF*m+42.0LF)*m+30.0LF)*m+2.0LF;
    double b=((2.0LF*m+30.0LF)*m+42.0LF)*m+7.0LF;
    double root=a/b,cube=root*root*root;
    root*=(cube+2.0LF*m)/(2.0LF*cube+m);
    int q=e/3;
    if(q*3>e) q--;
    int rem=e-3*q;
    if(rem==1) root*=1.2599210498948731648LF;
    if(rem==2) root*=1.5874010519681994748LF;
    return ldexp(root,q);
}
double power73(double h) {
    if(p.inv!=0 && h>=8.881784197001252e-16LF && h<=1.125899906842624e15LF)
        return double(pow(float(h),7.0/3.0));
    return h*h*positiveRoot(h);
}
dvec3 dragFor(dvec3 q,double n,double interval) {
    if(q.x<=DRY) return dvec3(q.x,0.0LF,0.0LF);
    if(n==0.0LF || (q.y==0.0LF && q.z==0.0LF)) return q;
    return dvec3(q.x,q.yz/(1.0LF+interval*G*n*n*length(q.yz)/power73(q.x)));
}
// log and exp have no double overload in Vulkan GLSL. Reduce arguments
// to a short interval for the exact constant-rate momentum integral.
double logRatio(double value) {
    int e;
    double m=frexp(value,e);
    if(m<0.7071067811865475LF) {m*=2.0LF;e--;}
    double u=(m-1.0LF)/(m+1.0LF),u2=u*u,sum=u;
    for(int i=3;i<=21;i+=2) {u*=u2;sum+=u/double(i);}
    return 2.0LF*sum+double(e)*0.6931471805599453094LF;
}
double attenuation(double amount) {
    // FloodWarp's fifth-order short-interval expansion has error
    // below 5e-18 here. Avoid a general exponential on most wet cells.
    if(amount<0.00390625LF)
        return 1.0LF-amount*(1.0LF-amount*(0.5LF-amount*((1.0LF/6.0LF)
            -amount*((1.0LF/24.0LF)-amount*(1.0LF/120.0LF)))));
    if(amount>745.0LF) return 0.0LF;
    int e=int(round(amount*1.4426950408889634LF));
    double a=double(e)*0.6931471805599453094LF-amount;
    double v0=1.0LF;
    for(int i=14;i>0;i--) v0=1.0LF+a*v0/double(i);
    return ldexp(v0,-e);
}
dvec3 integrateSource(dvec3 q,double added,double taken) {
    double h=(q.x+added)-taken;
    if(h<=DRY || q.x==0.0LF) return dvec3(h,0.0LF,0.0LF);
    if(taken==0.0LF) return dvec3(h,q.yz);
    double scale;
    if(added>0.0LF) {
        double diff=added-taken;
        double inv=2.0LF/(q.x+h);
        if(abs(diff)>1.e-5LF*q.x) {
            double r=0.5LF*diff*inv;
            if(abs(r)<0.01LF) {
                double rr=r*r;
                inv*=1.0LF+rr*(1.0LF/3.0LF+rr*(0.2LF+rr/7.0LF));
            } else inv=logRatio(h/q.x)/diff;
        }
        scale=attenuation(taken*inv);
    } else scale=h/q.x;
    return dvec3(h,q.yz*scale);
}

dvec3 contactFlux(dvec3 l,dvec3 r,dvec2 pressure,out double speed) {
    dvec2 u=l.x>DRY?l.yz:dvec2(0.0LF);
    dvec2 w=r.x>DRY?r.yz:dvec2(0.0LF);
    double cl=sqrt(G*l.x),cr=sqrt(G*r.x);
    double sl=min(u.x-cl,w.x-cr),sr=max(u.x+cl,w.x+cr);
    if(l.x>DRY && r.x<=DRY) {sl=u.x-cl;sr=u.x+2.0LF*cl;}
    if(l.x<=DRY && r.x>DRY) {sl=w.x-2.0LF*cr;sr=w.x+cr;}
    speed=max(abs(sl),abs(sr));
    l.yz*=l.x;r.yz*=r.x;
    dvec3 fl=dvec3(l.y,l.y*u.x+pressure.x,l.y*u.y);
    dvec3 fr=dvec3(r.y,r.y*w.x+pressure.y,r.y*w.y);
    if(sl>=0.0LF) return fl;
    if(sr<=0.0LF) return fr;
    dvec3 flux=(sr*fl-sl*fr+sl*sr*(r-l))/(sr-sl);
    double dl=l.x*(u.x-sl),dr=r.x*(sr-w.x);
    if(dl+dr>0.0LF) flux.z=flux.x*((sr*dl+sl*dr>=0.0LF)?u.y:w.y);
#ifdef LOW_FROUDE
    if(LOW_FROUDE && l.x>DRY && r.x>DRY) {
        double theta=min(1.0LF,max(abs(u.x)/cl,abs(w.x)/cr));
        double penalty=-sl*sr/(sr-sl)*0.5LF*(l.x+r.x);
        flux.y+=(1.0LF-theta)*penalty*(w.x-u.x);
    }
#endif
    return flux;
}
