// SPDX-License-Identifier: AGPL-3.0-only
// Immutable DIS fields can be shared across steps. Stage publishes
// their addresses in state slots 19 and 28..31. The CSR offsets and
// per-entry (c, level, bed, kind) are a single verified block.
struct Boundary {
    double ghb;
    double drain;
    double river;
    double stream;
    double tangent;
    double gross;
};
Boundary boundary(int ghbBase,int ghbHead,int offsets,int row,double h) {
    double c=d[ghbBase+row];
    double lo=0.0LF;
#if HEAD_PAIR
    lo=d[LOW_HEAD+indices[p.dis+row]];
#endif
    double ghb=c*((h-d[ghbHead+row])+lo);
    Boundary value=Boundary(ghb,0.0LF,0.0LF,0.0LF,c,abs(ghb));
    int first=int(d[offsets+row]);
    int end=int(d[offsets+row+1]);
    for(int k=first;k<end;k++) {
        int entry=offsets+p.n+1+4*k;
        c=d[entry];
        double level=d[entry+1];
        double bottom=d[entry+2];
#ifdef STAGE
        // At an exact switch the implicit derivative is undefined.
        if(p.xc!=0 && d[entry+3]<2.0LF && c>0.0LF && h==(d[entry+3]==0.0LF?level:bottom)
#if DIRECTED
           && d[p.h0+indices[p.dis+row]]==0.0LF
#endif
        )
            atomicOr(control[0],64u);
#endif
        if (d[entry+3]==0.0LF) {
            double rise=(h-level)+lo;
            if (rise>0.0LF) {
                double multiplier=1.0LF, derivative=1.0LF;
#if STREAMS
                if(bottom!=0.0LF && rise<abs(bottom)) {
                    double x=rise/abs(bottom);
                    multiplier=bottom>0.0LF ? x*x*(2.0LF-x) : x;
                    derivative=bottom>0.0LF ? x*x*(6.0LF-4.0LF*x) : 2.0LF*x;
                }
#endif
                double q=c*multiplier*rise;
                value.drain+=q;
                value.tangent+=c*derivative;
                value.gross+=abs(q);
            }
        } else if (d[entry+3]==1.0LF) {
            double q=c*(max(h,bottom)-level);
            value.river+=q;
            if (h>bottom) value.tangent+=c;
            value.gross+=abs(q);
#if CONVERTIBLE && !DIRECTED
        } else if (d[entry+3]==2.0LF) {
            double width=level-bottom;
            double t=clamp(((h-bottom)+lo)/width,0.0LF,1.0LF);
            double q=c*t*t*(3.0LF-2.0LF*t);
            value.drain+=q;
            value.gross+=abs(q);
            value.tangent+=c*6.0LF*t*(1.0LF-t)/width;
        } else {
            // An EVT curve owns its surface record and all internal knots.
            double depth=level-h;
            double fraction=d[entry+4];
            int count=int(d[entry+5]);
            k+=1+count;
#ifdef STAGE
            if(p.xc!=0 && c>0.0LF && (depth==0.0LF || depth==bottom))
                atomicOr(control[0],64u);
#endif
            double q=0.0LF;
            if(depth<=0.0LF) {
                q=c*fraction;
            } else if(depth<bottom) {
                double above=0.0LF;
                double rate=count==0 ? 1.0LF : fraction;
                for(int j=0;j<=count;j++) {
                    int knot=entry+8+4*j;
                    double below=j<count ? d[knot] : 1.0LF;
                    double nextRate=j<count ? d[knot+1] : 0.0LF;
                    if(depth<=below*bottom) {
#ifdef STAGE
                        if(p.xc!=0 && c>0.0LF && depth==below*bottom)
                            atomicOr(control[0],64u);
#endif
                        double slope=c*(rate-nextRate)/((below-above)*bottom);
                        q=c*rate-slope*(depth-above*bottom);
                        value.tangent+=slope;
                        break;
                    }
                    above=below;
                    rate=nextRate;
                }
            }
            value.drain+=q;
            value.gross+=abs(q);
#endif
        }
    }
#if STREAMS
#ifdef STAGE
    // The derivative pass binds the analytical exchange diagonal after
    // restoring the archived head. The forward slope is local only.
    if(p.xc!=0) return value;
#endif
    for(int slot=indices[p.row+row];slot>=0;slot=indices[p.row-1-slot]) {
        int state=int(s[23])+5*slot;
        value.stream+=d[state+2];
        value.gross+=abs(d[state+2]);
        value.tangent+=d[state+4];
    }
#endif
    return value;
}

#if CONVERTIBLE
// Geometry follows the immutable principal diagonal, in free DIS order
// then prescribed order. Negative thickness denotes a confined cell.
int geometryCount() { return p.src-1; }
int geometryRow(int j) { return j>=0 ? indices[p.colour+j] : p.n-2-j; }
double bottomAt(int r) {return d[p.h0+3*p.n+r];}
double heightAt(int r) {return d[p.h0+3*p.n+geometryCount()+r];}

// The 1e-6 quadratic end caps match saturation_pair in npf662_kernels.
dvec2 saturation(int r,double h,double lo) {
    double dz=heightAt(r);
    if (dz<0.0LF) return dvec2(1.0LF,0.0LF);
    double t=clamp(((h-bottomAt(r))+lo)/dz,0.0LF,1.0LF);
    const double eps=1.e-6LF;
    const double a=1.0LF/(1.0LF-eps);
    if(t<eps) return dvec2(a*0.5LF*t*t/eps,a*t/eps/dz);
    if(t<1.0LF-eps) return dvec2(a*t+0.5LF*(1.0LF-a),a/dz);
    double u=1.0LF-t;
    return dvec2(1.0LF-a*0.5LF*u*u/eps,a*u/eps/dz);
}

// The two coefficients already include area*thickness/dt. Elastic
// storage is referenced to the layer bottom. The old state is invariant
// across every Newton trial, including shortened steps.
dvec2 storagePair(int r,double h,double old,double elastic,double yieldRate) {
    double lo=0.0LF, prior=0.0LF;
#if HEAD_PAIR && !DIRECTED
    int i=indices[p.dis+r];
    lo=d[LOW_HEAD+i];
    prior=d[LOW_PREVIOUS+i];
#endif
    double dh=(h-old)+(lo-prior);
    if(heightAt(r)<0.0LF) return dvec2(elastic*dh,elastic);
    dvec2 now=saturation(r,h,lo);
    double before=saturation(r,old,prior).x;
    double change=now.x-before;
    double dz=heightAt(r);
    double rate=elastic*(now.x*dh+change*((old-bottomAt(r))+prior-0.5LF*dz*(now.x+before)))
                +yieldRate*change;
    double tangent=elastic*(now.x+now.y*((h-bottomAt(r))+lo-dz*now.x))+yieldRate*now.y;
    return dvec2(rate,tangent);
}

// Lines update the horizontal weights in place. Their immutable
// full-saturation copies are x+, y+, x-, y- immediately before head.
double fullWeight(int i,int dir) {
    int side=dir%3+2*(dir/3);
    return d[p.head-4*p.n+side*p.n+i];
}

int slopeBase(int t,int dir) {
    // x+, x-, y+, y- in the same order as the physical row.
    int side=2*(dir%3)+dir/3;
    return p.h0-8*p.n+2*side*p.n+t;
}

// The derivative of a live face conductance with respect to log K
// uses saturation once. The other factor is the full harmonic weight.
double logFactor(int t,int j,int dir,double h,double other) {
    double c=weight(t,dir);
    if(dir%3==2) return c*c;
    if(p.row!=0) return fullWeight(t,dir)*c;
    int donor=h>other?t:j;
    return (c*c)*saturation(geometryRow(donor),max(h,other),0.0LF).x;
}

double linearizeFace(int t,int j,int dir,double h,double other,double diff,double full,inout double fixedSlope) {
    double c=0.0LF, extra=0.0LF;
    bool centre=diff>0.0LF || (diff==0.0LF && (dir==1 || dir==3));
    if(full>0.0LF && j!=-1) {
        int donor=centre?t:j;
        double lo=0.0LF;
#if HEAD_PAIR
        if(donor>=0) lo=d[LOW_HEAD+donor];
#endif
        dvec2 pair=saturation(geometryRow(donor),centre?h:other,lo);
        c=full*pair.x;
        extra=full*pair.y*diff;
    }
#if DIRECTED
    // The reverse row uses the same donor and opposite head difference.
    // Its coupling gives this row's own derivative by conservation.
    if(j < -1) {
        // Only the free endpoint can vary. A vanishing conductance
        // cannot supply a physical restraint via the derivative alone.
        if(c==0.0LF && extra!=0.0LF) atomicOr(control[0],256u);
        fixedSlope+=centre?c+extra:c;
    }
    double w=centre?c:c-extra;
    if(!finite64(w) || w<0.0LF) atomicOr(control[0],256u);
    d[p.weight+dir*p.n+t]=w;
#else
    int base=slopeBase(t,dir);
    d[base]=centre?c+extra:c;
    d[base+p.n]=centre?-c:extra-c;
#endif
    return c;
}
#endif
