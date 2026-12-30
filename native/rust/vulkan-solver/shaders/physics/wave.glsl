// SPDX-License-Identifier: AGPL-3.0-only
// Rectangular kinematic wave following DarcyWarp physics/sfr_kernels.py.
// A step's accepted inlet and outlet are immutable throughout the next
// groundwater solve, including every local slope and backtracking probe.
double continuity(dvec2 before,dvec2 now,dvec2 area,double source,
                  double length,double dt,double weight,bool fast) {
    if(fast) return (now.y-now.x)/length+area.x/dt-source;
    return (weight*(now.y-now.x)+(1.0LF-weight)*(before.y-before.x))/length
        +0.5LF*(area.y+area.x)/dt-source;
}

dvec3 kinematic(Reach r,double h,double inlet,double lateral,dvec2 old,
                double length,double width,double dt,double weight,int picard,
                out double release,out double courant) {
    const dvec3 failed=dvec3(-1.0LF);
    double dq=0.999LF*r.tol, qtol=2.0LF*dq;
    double dc=depthAt(r,inlet), aa=width*depthAt(r,old.x), ac=width*dc;
    double q=old.y==0.0LF?0.5LF*inlet:old.y;
    double dd=depthAt(r,q);
    double depth=0.5LF*(dc+dd);
    double total=inlet+lateral;
    double gain=max(exchange(r,h,depth),-total);
    double flow=total+gain;
    courant=0.0LF;
    release=0.0LF;
    if(flow>0.0LF) {
        double base=width*depthAt(r,flow);
        double perturbed=width*depthAt(r,flow+dq);
        if(perturbed>base) courant=dq/(perturbed-base)*dt/length;
    }
    bool fast=courant>1.0LF;
    double ab=fast?0.0LF:width*depthAt(r,old.y);
    double ad=fast?0.0LF:width*dd;
    if(r.bed==0.0LF) picard=1;
    for(int it=0;it<picard;it++) {
        double last=depth;
        double source=(lateral+gain)/length;
        double scale=(abs(inlet)+abs(q)+abs(lateral)+abs(gain))/length;
        double bound=min(qtol,1.e-12LF/length+1.e-10LF*scale);
        bool solved=false;
        for(int j=0;j<r.limit;j++) {
            double residual=continuity(old,dvec2(inlet,q),dvec2(ac-aa,ad-ab),source,length,dt,weight,fast);
            double next=fast?ad:width*depthAt(r,q+dq);
            double probe=continuity(old,dvec2(inlet,q+dq),dvec2(ac-aa,next-ab),source,length,dt,weight,fast);
            double derivative=(probe-residual)/dq;
            double step=derivative>0.0LF?-residual/derivative:0.0LF;
            if(q+step<1.e-30LF) step=-q;
            q+=step;
            if(!fast) {dd=depthAt(r,q);ad=width*dd;}
            if(abs(step)<qtol && abs(continuity(old,dvec2(inlet,q),dvec2(ac-aa,ad-ab),
                    source,length,dt,weight,fast))<=bound) {solved=true;break;}
        }
        if(!solved) return failed;
        if(fast) dd=depthAt(r,q);
        depth=0.5LF*(dc+dd);
        double prior=gain;
        gain=max(exchange(r,h,depth),-total);
        double residual=continuity(old,dvec2(inlet,q),dvec2(ac-aa,ad-ab),
                                   (lateral+gain)/length,length,dt,weight,fast);
        if((r.bed==0.0LF || abs(depth-last)<=r.tol) && abs(gain-prior)<qtol && abs(residual)<=bound) {
            release=(fast?aa-ac:0.5LF*((aa+ab)-(ac+ad)))*length/dt;
            if(!finite64(release) || !finite64(courant)) return failed;
            return dvec3(depth,q,gain);
        }
    }
    return failed;
}
