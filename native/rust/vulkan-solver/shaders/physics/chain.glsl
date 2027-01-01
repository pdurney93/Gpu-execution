// SPDX-License-Identifier: AGPL-3.0-only
// One group owns a chain. Solve a tile's nonlinear reach maps in
// parallel, then predict inlet corrections by composing affine maps.
// The predictor is NEVER used to accept an answer. Each committed
// inlet must equal the actual outlet above it plus the local forcing.
shared dvec2 corrections[256];
shared int upstreamLane[256];
shared int extent;
shared int prefix;

void routeChain(int start,int history,int first) {
    if(d[start+10*first+1]==0.0LF) return;
    double incoming=0.0LF;
    for(int base=first;base<p.pass;base+=256) {
        int k=base+lane;
        if(lane==0) extent=min(256,p.pass-base);
        barrier();
        if(k>first && k<p.pass && d[start+10*k+1]!=0.0LF) atomicMin(extent,lane);
        barrier();
        int count=extent;
        if(count==0) return;
        bool live=lane<count;
        double localFlow=live?d[start+10*k+6]:0.0LF;
        // Break the predictor at non-unit edges. The actual inlet always
        // gathers every upstream edge in the original priority order.
        int parentLane=lane-1;
        if(live && p.parent!=0) {
            int edge=indices[p.parent+k];
            parentLane=-1;
            if(indices[p.parent+k+1]==edge+3 && indices[edge+2]>=0 &&
                    packDouble2x32(uvec2(indices[edge+1],indices[edge+2]))==1.0LF)
                parentLane=indices[edge]-base;
        }
        double inlet=incoming+localFlow;
        double slope=1.0LF;
        double lastIn=0.0LF,lastOut=0.0LF;
        int accepted=0;
        for(int it=0;accepted<count;++it) {
            bool activeReach=live && lane>=accepted;
            if(lane==0) prefix=count;
            dvec3 storage,value;
            if(activeReach) {
                value=evaluate(start,history,k,inlet,0.0LF,storage);
                outlets[lane]=value.y;
            }
            barrier();
            double exact=0.0LF;
            if(activeReach) {
                double flow=p.parent==0?(lane==0?incoming:outlets[lane-1]):
                    routedFlow(start,history,k,history+3,5,false,base);
                exact=flow+localFlow;
                if(!finite64(exact)) atomicOr(control[0],512u);
                else if(inlet!=exact) atomicMin(prefix,lane);
            }
            barrier();
            int end=prefix;
            if(activeReach && lane<end) {
                if(value.x<0.0LF || value.y<0.0LF || !finite64(value.x+value.y+value.z))
                    atomicOr(control[0],512u);
                int state=history+5*k;
                int outbase=history+5*p.pass+3*k;
                d[state]=inlet;
                d[state+1]=value.x;
                d[state+2]=value.z;
                d[state+3]=value.y;
                d[outbase]=storage.x;
                d[outbase+1]=storage.y;
                d[outbase+2]=storage.z;
            }
            if(end==count) break;
            // Residual b_i = q_(i-1) + forcing_i - inlet_i.
            // delta_i = b_i + slope_(i-1) * delta_(i-1).
            if(activeReach && it>0 && abs(inlet-lastIn)>1.e-10LF*max(1.0LF,inlet)) {
                double candidate=(value.y-lastOut)/(inlet-lastIn);
                if(finite64(candidate) && abs(candidate)<=1.0LF) slope=candidate;
            }
            lastIn=inlet;
            if(activeReach) lastOut=value.y;
            corrections[lane]=dvec2(slope,0.0LF);
            barrier();
            // A breadth-first listing interleaves tributaries. Double
            // distance along actual unit edges, independent of row order.
            int ancestor=live && parentLane>=end ? parentLane : -1;
            dvec2 pair=dvec2(0.0LF,exact-inlet);
            if(ancestor>=0) pair.x=corrections[ancestor].x;
            for(int stride=1;stride<count-end;stride*=2) {
                barrier();
                corrections[lane]=pair;
                upstreamLane[lane]=ancestor;
                barrier();
                if(ancestor>=0) {
                    dvec2 left=corrections[ancestor];
                    pair=dvec2(pair.x*left.x,pair.y+pair.x*left.y);
                    ancestor=upstreamLane[ancestor];
                }
            }
            barrier();
            // The first mismatch always advances, even across dry fronts
            // or discontinuous Courant switches with poor predictions.
            if(lane==end) inlet=exact;
            else if(lane>end && live) {
                double guess=inlet+pair.y;
                inlet=finite64(guess) && guess>=0.0LF?guess:0.0LF;
            }
            accepted=end;
        }
        if(count<256) return;
        incoming=outlets[255];
        if(p.parent!=0) memoryBarrierBuffer();
        barrier();
    }
}
