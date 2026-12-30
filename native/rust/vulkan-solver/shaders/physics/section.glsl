// SPDX-License-Identifier: AGPL-3.0-only
// DarcyWarp physics/sfr_xsections.py. Slices use the left bank's
// roughness multiplier. Include adjacent vertical walls in the wetted
// perimeter, independently of the exposed width used for evaporation.
dvec4 section(Reach r,double depth) {
    dvec4 value=dvec4(0.0LF);
    for(int i=r.first;i<r.last-3;i+=3) {
        double lo=min(d[i+1],d[i+4]),hi=max(d[i+1],d[i+4]);
        double wet=max(min(depth,hi)-lo,0.0LF);
        double width=depth<=lo?0.0LF:d[i+3]-d[i];
        if(depth>lo && depth<hi) width*=wet/(hi-lo);
        double perimeter=sqrt(width*width+wet*wet);
        if(i>r.first && d[i-3]==d[i] && d[i-2]>d[i+1])
            perimeter+=min(depth,d[i-2])-d[i+1];
        if(i+6<r.last && d[i+6]==d[i+3] && d[i+7]>d[i+4])
            perimeter+=min(depth,d[i+7])-d[i+4];
        double area=width*(max(depth-hi,0.0LF)+0.5LF*wet);
        double conveyance=0.0LF;
        if(area>0.0LF && perimeter>0.0LF) {
            double root=rootOf(area/perimeter,3);
            conveyance=area*root*root/d[i+2];
        }
        value+=dvec4(area,perimeter,width,conveyance);
    }
    value.w*=r.manning;
    return value;
}

// Invert the smoothed rating on a certified bracket. A nonzero bed
// coefficient includes midpoint leakage in the same scalar equation.
// Interpolate the last interval to retain the Courant probe slope.
dvec3 sectionRoot(Reach r,double h,double total,double mid) {
    double lo=0.0LF,hi=1.0LF,lower=-mid,upper=-1.0LF;
    int remaining=r.limit;
    double depth=hi;
    bool finish=false;
    for(int it=0;it<2*r.limit+2;it++) {
        dvec4 shape=section(r,depth);
        double wet=smoothBed(depth);
        double gain=max(-total,wet*r.bed*shape.y*(max(h,r.top-r.thickness)-r.top-depth));
        double residual=wet*shape.w-mid-0.5LF*gain;
        if(!finite64(residual+depth+gain)) break;
        if(finish || residual==0.0LF) return dvec3(depth,total+gain,gain);
        if(residual<0.0LF) {
            lo=depth;
            lower=residual;
            if(upper<0.0LF) {
                if(it>=r.limit) break;
                hi*=2.0LF;
                depth=hi;
                continue;
            }
        } else {
            upper=residual;
            hi=depth;
        }
        if(hi-lo<=r.tol) {
            depth=lo-(hi-lo)*(lower/(upper-lower));
            finish=true;
        } else {
            if(remaining--<=0) break;
            depth=0.5LF*(lo+hi);
        }
    }
    atomicOr(control[0],512u);
    return dvec3(-1.0LF);
}
