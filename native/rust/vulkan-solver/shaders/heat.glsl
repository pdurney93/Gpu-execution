// SPDX-License-Identifier: AGPL-3.0-only
// FP64 temperature increments. Geometry and rates are SI. The endpoint
// face stencil and water-capacity weighted flow feed the scalar action.
#define areas (9*p.n)
#define constants (p.dis-32)
#define cw d[p.dis-4]
#define inverseDt d[p.dis-3]
#define incoming (p.dis+faces)
#define prescribed (incoming+faces)
#define surface (prescribed+faces)
#define beginWater (surface+faces)
#define theta (beginWater+p.n)
#define injected (theta+p.n)
#define extracted (injected+p.n)
#define inlet (extracted+p.n)
#define power (inlet+p.n)

double capacity(int i) {
    return (d[p.n+i]+cw*d[endVolume+i])*inverseDt;
}
double conduction(int f,bool updated) {
    double rate=d[endOffset+f];
    for(int j=indices[pointers+f];j<indices[pointers+f+1];j++) {
        int i=indices[pointers+faces+1+j];
        double t=d[accepted+i];
        if(updated) t+=d[(p.pass==0?p.delta:p.adj+intermediate)+i];
        rate+=d[endOffset+faces+j]*t;
    }
    return rate;
}

void main() {
    int i=id;
#if defined(HT_BULK)
    if(i>=p.n) return;
    if(i==0) control[0]=0u;
    // Scalar water, source and power values use seven doubles instead
    // of seven cell planes. Dense forcing uses the same assembly below.
    if(stage!=0) {
        for(int j=0;j<7;j++)
            d[beginWater+j*p.n+i]=d[constants+21+j];
    }
    d[intermediate+i]=d[2*p.n+i]+d[3*p.n+i]*d[theta+i];
#elif defined(HT_FACES)
    if(i>=faces) return;
    int j=indices[pointers+i];
    int a=indices[faceIds+3*i], b=indices[faceIds+3*i+1], axis=indices[faceIds+3*i+2];
    if(stage!=0) {
        int side=2*axis+(a<0?0:1);
        bool boundary=a<0 || b<0;
        d[p.dis+i]=d[constants+axis];
        d[incoming+i]=boundary?d[constants+3+side]:0.0LF;
        d[prescribed+i]=d[constants+9+side];
        d[surface+i]=boundary?d[constants+15+side]:0.0LF;
    }
    d[p.dis+i]*=cw;
    d[surface+i]*=d[areas+i];
    d[endOffset+i]=0.0LF;
    if(j==indices[pointers+i+1]) return;
    double g=2.0LF*d[areas+i];
    if(a>=0 && b>=0) {
        g/=d[4*p.n+3*a+axis]/d[intermediate+a]+d[4*p.n+3*b+axis]/d[intermediate+b];
        d[endOffset+faces+j]=g;
        d[endOffset+faces+j+1]=-g;
    } else {
        int k=max(a,b);
        if(finite64(d[prescribed+i])) {
            g*=d[intermediate+k]/d[4*p.n+3*k+axis];
            if(a<0) g=-g;
            d[endOffset+i]=-g*d[prescribed+i];
        } else g=0.0LF;
        d[endOffset+faces+j]=g;
    }
#elif defined(HT_ASSEMBLE)
    if(i>=p.n) return;
    if(i==0) d[p.src]=1.0LF;
    d[p.delta+i]=0.0LF;
    d[p.rhs+i]=0.0LF;
    d[p.scale+i]=1.0LF;
    d[p.h0+i]=-1.0LF;
    if(p.pass!=0) {
        d[intermediate+i]=0.0LF;
        d[p.adj+intermediate+i]=0.0LF;
    }
    if(!activeRow(i)) return;
    double start=d[beginWater+i], end=d[endVolume+i];
    double supply=d[injected+i], sink=d[extracted+i];
    double change=(end-start)*inverseDt, balance=change-supply+sink;
    double scale=abs(change)+supply+sink;
    double added=supply>0.0LF?supply*d[inlet+i]:0.0LF;
    double b=d[power+i]+cw*(added-(sink+change)*d[accepted+i]);
    double base=capacity(i)+cw*sink, diag=base;
    for(int side=0;side<6;side++) {
        int f=indices[6*i+side];
        double sign=(side&1)==0?-1.0LF:1.0LF;
        double flow=d[p.dis+f], q=sign*flow;
        balance+=q/cw;
        scale+=abs(q/cw);
        int cell=donor(f,flow);
        if(q!=0.0LF) b-=q*(cell<0?d[incoming+f]:d[accepted+cell]);
        diag+=max(q,0.0LF);
        b+=d[surface+f]-sign*conduction(f,false);
        for(int j=indices[pointers+f];j<indices[pointers+f+1];j++)
            if(indices[pointers+faces+1+j]==i) diag+=sign*d[endOffset+faces+j];
    }
    if(start<0.0LF || end<0.0LF || supply<0.0LF || sink<0.0LF ||
       d[theta+i]<0.0LF || d[theta+i]>d[8*p.n+i]+1.e-12LF) atomicOr(control[0],2u);
    if(abs(balance)>d[p.dis-2]+d[p.dis-1]*scale) atomicOr(control[0],4u);
    if(!finite64(b) || !finite64(diag) || !finite64(balance) || diag<=0.0LF) {
        atomicOr(control[0],8u);
        return;
    }
    d[p.h0+i]=base;
    d[p.scale+i]=diag;
    d[p.rhs+i]=b;
    if(p.pass!=0) d[intermediate+i]=b;
#elif defined(HT_BUDGET)
    double storage=0.0LF, income=0.0LF, expense=0.0LF, boundary=0.0LF, applied=0.0LF;
    if(i<p.n) {
        double old=d[accepted+i], delta=d[(p.pass==0?p.delta:p.adj+intermediate)+i], t=old+delta;
        d[candidate+i]=t;
        d[p.adj+candidate+i]=d[endVolume+i];
        if(activeRow(i)) {
            storage=capacity(i)*delta+cw*(d[endVolume+i]-d[beginWater+i])*inverseDt*old;
            if(d[injected+i]>0.0LF) income=cw*d[injected+i]*d[inlet+i];
            expense=cw*d[extracted+i]*t;
            applied=d[power+i];
            for(int side=0;side<6;side++) {
                int f=indices[6*i+side];
                if(indices[faceIds+3*f]>=0 && indices[faceIds+3*f+1]>=0) continue;
                double sign=(side&1)==0?-1.0LF:1.0LF;
                double q=sign*d[p.dis+f];
                if(q<0.0LF) income-=q*d[incoming+f];
                else expense+=q*t;
                boundary+=d[surface+f]-sign*conduction(f,true);
            }
        }
    }
    reduceAccount(0,storage);
    reduceAccount(1,income);
    reduceAccount(2,expense);
    reduceAccount(3,boundary);
    reduceAccount(4,applied);
    reduceAccount(5,abs(storage)+abs(income)+abs(expense)+abs(boundary)+abs(applied));
#endif
}
