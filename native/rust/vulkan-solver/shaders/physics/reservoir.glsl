// SPDX-License-Identifier: AGPL-3.0-only
// GLSL has no FP64 pow. Factor out an exact power of two, then use
// positive Newton iterates for the cube and fifth roots. The reduced
// arguments are in [0.5,4) or [0.5,16), even for negative exponents.
double rootOf(double a, int degree) {
    if(a<=0.0LF || !finite64(a)) return a;
    int exponent;
    double m=frexp(a,exponent);
    int q=exponent/degree;
    if(q*degree>exponent) q--;
    double t=ldexp(m,exponent-q*degree);
    double x=1.0LF+((degree==3)?0.2LF:0.0625LF)*(t-1.0LF);
    for(int it=0;it<8;it++) {
        double power=x*x;
        if(degree==5) power*=power;
        x+=(t/power-x)/double(degree);
    }
    return ldexp(x,q);
}

#if defined(MIXED_ROUTE) || defined(MIXED_WAVE_ROUTE) || defined(LAKE_BALANCE) || defined(UZF_BALANCE) || defined(UZF_SOURCES)
// Both lists use slot zero as the sentinel. The worker verifies the
// exact links, including increasing right order and earlier providers.
void distribute(int start,int history,int slot,double available) {
    double left=available;
    while(slot!=0) {
        int b=start+10*slot;
        int rule=int(d[b+2]);
        double x=d[b+3];
        double q=rule==0 ? min(left,x*available) :
                 rule==1 ? max(0.0LF,left-x) :
                 rule==2 ? (left>=x ? x : 0.0LF) : min(x,left);
        d[history+5*slot]=q;
        for(int j=1;j<5;++j) d[history+5*slot+j]=0.0LF;
        left-=q;
        slot=int(d[b+4]);
    }
}
double receipts(int start,int history,int slot) {
    double total=0.0LF;
    while(slot!=0) {
        total+=d[history+5*slot];
        slot=int(d[start+10*slot+5]);
    }
    return total;
}
#endif
