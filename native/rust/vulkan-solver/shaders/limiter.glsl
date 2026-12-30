// SPDX-License-Identifier: AGPL-3.0-only
// Native DarcyWarp _heat_tvd. Keep the old temperature and its increment
// separate when differencing. Reuse the idle inventory slot for the trial.
#define trial (p.adj+intermediate)
double jump(int a,int b) {
    return (d[accepted+a]-d[accepted+b])+(d[trial+a]-d[trial+b]);
}
void main() {
    int f=id;
#ifdef TVD_TRIAL
    if(f>=p.n) return;
    double factor=packDouble2x32(uvec2(p.diag,p.inv));
    d[trial+f]=fma(factor,d[p.delta+f],d[factors+f]);
#else
    if(f>=faces) return;
    int j=p.pass+3*f;
    d[rates+f]=0.0LF;
    d[j]=-1.0LF;
    double q=d[p.dis+f];
    int a=donor(f,q), b=donor(f,-q);
    if(q==0.0LF || a<0 || b<0 || !activeRow(a) || !activeRow(b)) return;
    int axis=indices[faceIds+3*f+2];
    int side=2*axis+(q<0.0LF?1:0);
    bool strongest=p.row!=0;
    if(strongest) {
        double best=0.0LF;
        side=-1;
        for(int k=0;k<6;k++) {
            int cell=indices[6*p.n+6*a+k];
            if(cell<0 || !activeRow(cell)) continue;
            double incoming=((k&1)==0?1.0LF:-1.0LF)*d[p.dis+indices[6*a+k]];
            if(incoming>best) {best=incoming;side=k;}
        }
        if(side<0) return;
    }
    int u=indices[6*p.n+6*a+side];
    if(u<0 || !activeRow(u)) return;
    double supply=strongest?1.0LF:min(1.0LF,d[p.dis+indices[6*a+side]]/q);
    if(supply<=0.0LF) return;
    double back=jump(a,u), ahead=jump(b,a);
    if(!((back>0.0LF && ahead>0.0LF) || (back<0.0LF && ahead<0.0LF))) return;
    double width=d[4*p.n+3*a+axis];
    double front=width+d[4*p.n+3*b+axis];
    double rear=d[4*p.n+3*a+side/2]+d[4*p.n+3*u+side/2];
    if(strongest) width=0.5LF*front;
    double left=width/rear, right=width/front;
    double x=left*back, y=right*ahead;
    if(x+y==0.0LF) return;
    double l=y/(x+y), r=x/(x+y);
    dvec3 term=dvec3(2.0LF*x*l,2.0LF*left*l*l,2.0LF*right*r*r);
    if(!strongest && abs(term.x)>=min(abs(ahead),supply*abs(back)))
        term=abs(ahead)<supply*abs(back)?dvec3(ahead,0.0LF,1.0LF):dvec3(supply*back,supply,0.0LF);
    d[rates+f]=q*term.x;
    d[j]=double(u);
    d[j+1]=q*term.y;
    d[j+2]=q*term.z;
#endif
}
