// SPDX-License-Identifier: AGPL-3.0-only
// FloodWarp local_subcycling.py. Fast faces own the interface. Slow
// neighbours hold one midpoint trace and reserve their outgoing water
// until all short steps and interface signals have been accepted.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
#define BACKUP p.scale
#define AVAILABLE (BACKUP+7*FAST_N)
#define OWNED_VOLUME (AVAILABLE+p.w)
#define INTEGRAL (OWNED_VOLUME+FAST_M)
#define CROSSING(f) indices[p.rhs+(f)]
#define IN_FLIGHT s[25]
#define OUTER_DT s[26]
#define INNER_TIME s[27]
#define INNER_COMP s[28]
#define INNER_STEPS s[29]
#define INNER_RETRY s[30]
#define INNER_CAP s[31]
#define RESTORE s[32]
#define CROSS_N p.src
#define FACE_CAP s[39]
#define SAVED_CAP s[40]

double interfaceCap(int i) {
    int f=indices[p.h0+i],a=indices[LEFT+f],b=indices[RIGHT+f];
    int fast=indices[p.delta+a]!=0?a:b;
    int slow=a+b-fast,axis=indices[AXIS+f];
    dvec3 q=stateAt(WATER,fast);
    if(q.x<=DRY) return 1e300LF;
    double wave=sqrt(G*q.x);
    if(d[WATER+slow]<=DRY) wave*=2.0LF;
    return (OUTER?0.45LF:0.5LF)*CFL*d[WIDTH+axis*p.n+slow]/(wave+abs(q[1+axis])/q.x);
}
void rejectOuter(double cap){
    s[5]+=1.0LF;s[7]+=1.0LF;s[8]=0.95LF*cap;
    if(s[7]>=12.0LF || cap<=0.0LF) s[0]=2.0LF;
}
void subcycleDecision(double cap) {
    s[14]+=double(COUNT);s[15]+=double(LINKS);
    if(DT>cap) {
        if(OUTER) rejectOuter(cap);
        else {
            s[13]+=1.0LF;INNER_RETRY+=1.0LF;INNER_CAP=0.95LF*cap;
            if(INNER_RETRY>=12.0LF || cap<=0.0LF) s[0]=2.0LF;
        }
        return;
    }
    s[10]=1.0LF;s[11]=double((COUNT+255)/256);
    if(OUTER) {
        SAVED_CAP=FACE_CAP;
        IN_FLIGHT=1.0LF;OUTER_DT=DT;INNER_TIME=0.0LF;INNER_COMP=0.0LF;
        INNER_STEPS=0.0LF;INNER_RETRY=0.0LF;
    } else if(d[11]!=0.0LF) {
        // The face signal may be more restrictive than the pressure-row
        // cell estimate. Carry the *unclipped* bound across short remainders.
        // Every proposal still reconstructs and tests all fast faces.
        FACE_CAP=cap;
    }
}
void innerVolume(int f,int slot) {
    d[OWNED_VOLUME+slot]+=d[FACES+f]*d[GEOM+f]*DT;
    if(slot<CROSS_N) for(int j=0;j<5;j++) d[INTEGRAL+j*CROSS_N+slot]+=DT*d[FACES+j*M+f];
}
void cycleStep(){
#ifdef LF_SC_ENTER
    if(id!=0) return;
    RESTORE=0.0LF;
    s[9]=0.0LF;s[10]=0.0LF;
    bool run=s[0]==0.0LF && IN_FLIGHT==0.0LF && s[1]<d[5] && s[3]<d[6] && (d[10]==0.0LF || s[3]<s[34]);
    dispatchSize(40,run?(COUNT+255)/256:0);
    dispatchSize(44,run?(CROSS_N+255)/256:0);
    dispatchSize(48,run?blocks:0);
    dispatchSize(52,run?max(1,(LINKS+255)/256):0);
    dispatchSize(56,run?(FAST_M+255)/256:0);
    dispatchSize(60,run?(FAST_N+255)/256:0);
    if(run) s[9]=1.0LF;
#elif defined(LF_SC_CAP)
    double value=1e300LF;
    if(id<COUNT) {
        int k=cellIndex();
        value=cellCap(k,stateAt(WATER,k));
    }
    double cap=minimumCap(value);
    if(lane==0) d[LIMITS+group]=cap;
#elif defined(LF_SC_WAVE)
    if(!OUTER && s[10]==0.0LF) return;
    double cap=minimumCap(id<CROSS_N?interfaceCap(id):1e300LF);
    if(lane==0) d[BOUNDS+group]=cap;
#elif defined(LF_SC_BEGIN)
    if(OUTER && s[9]==0.0LF) return;
    if(!OUTER && (s[0]!=0.0LF || IN_FLIGHT==0.0LF || s[6]!=0.0LF)) {
        if(id==0){s[9]=0.0LF;s[10]=s[6];}
        return;
    }
    double cap=min(d[4],bound(LIMITS,(COUNT+255)/256));
    barrier();
    if(OUTER) cap=min(cap,bound(BOUNDS,(CROSS_N+255)/256));
    if(lane==0) {
        s[9]=1.0LF;s[10]=0.0LF;
        if(OUTER) {
            if(s[7]!=0.0LF) cap=min(cap,s[8]);
            DT=min(cap,(d[5]-s[1])+s[4]);
        } else {
            if(INNER_RETRY!=0.0LF) cap=min(cap,INNER_CAP);
            else if(FACE_CAP>0.0LF && cap>FACE_CAP) cap=0.95LF*FACE_CAP;
            // Match the native channel cap after face prediction and
            // retries. Keep the slow-cell clock and its reserve unchanged.
            DT=min(min(cap,d[14]),(OUTER_DT-INNER_TIME)+INNER_COMP);
        }
        if(DT<=0.0LF || !finite64(DT)){s[0]=1.0LF;s[9]=0.0LF;}
    }
#elif defined(LF_SC_CLEAR)
    if(s[10]==0.0LF || id>=FAST_M) return;
    d[OWNED_VOLUME+id]=0.0LF;
    if(id<CROSS_N){
        int f=indices[p.h0+id];
        d[FACES+f]=0.0LF;
        for(int j=0;j<5;j++) d[INTEGRAL+j*CROSS_N+id]=0.0LF;
    }
#elif defined(LF_SC_SAVE)
    // Capture the first short-step CFL bound while the fast state is
    // already in registers. Every accepted LF_UPDATE writes the next
    // bound for precisely the same cells. A rejection keeps both.
    if(s[10]==0.0LF) return;
    double value=1e300LF;
    if(id<FAST_N) {
        int k=indices[p.head+id];
        dvec3 q=stateAt(WATER,k);
        value=cellCap(k,q);
        for(int j=0;j<3;j++) d[BACKUP+j*FAST_N+id]=q[j];
        for(int j=3;j<7;j++) d[BACKUP+j*FAST_N+id]=d[WATER+j*p.n+k];
    }
    double cap=minimumCap(value);
    if(lane==0) d[LIMITS+group]=cap;
#elif defined(LF_SC_RESTORE)
    if(id>=FAST_N || RESTORE==0.0LF) return;
    int k=indices[p.head+id];
    for(int j=0;j<7;j++) d[WATER+j*p.n+k]=d[BACKUP+j*FAST_N+id];
#elif defined(LF_SC_RESERVE) || defined(LF_SC_LIMIT)
    if(s[10]==0.0LF || id>=p.w) return;
    int k=indices[p.part+id];
    double demand=0.0LF;
    for(int e=rowBegin(k);e<rowBegin(k+1);e++){
        int linkId=edgeAt(e),f=abs(linkId)-1;
        if((CROSSING(f)!=0)==OUTER) continue;
        double rate=d[FACES+f]*d[GEOM+f];
        demand+=DT*max(linkId>0?rate:-rate,0.0LF);
    }
    double available=OUTER?d[FIRST+k]*d[AREA+k]:d[AVAILABLE+id];
    if(!OUTER) d[THETA+k]=demand>available?available/demand:1.0LF;
    d[AVAILABLE+id]=max(0.0LF,available-demand);
#elif defined(LF_SC_CLOCK)
    if(lane==0){dispatchSize(64,0);dispatchSize(68,0);}
    if(s[10]==0.0LF) return;
    double cap=bound(BOUNDS,(CROSS_N+255)/256);
    if(lane!=0) return;
    s[10]=0.0LF;
    if(OUTER_DT>cap){
        FACE_CAP=SAVED_CAP;
        RESTORE=1.0LF;IN_FLIGHT=0.0LF;
        rejectOuter(cap);
        return;
    }
    double step=DT-INNER_COMP,end=INNER_TIME+step;
    INNER_COMP=(end-INNER_TIME)-step;
    if(end<=INNER_TIME){s[0]=1.0LF;return;}
    INNER_TIME=end;INNER_STEPS+=1.0LF;INNER_RETRY=0.0LF;
    if(OUTER_DT-end>8.881784197001252e-16LF*OUTER_DT){
        if(DT<d[3]) s[0]=3.0LF;
        return;
    }
    DT=OUTER_DT;step=DT-s[4];end=s[1]+step;
    s[4]=(end-s[1])-step;
    if(end<=s[1]){s[0]=1.0LF;return;}
    if(d[5]-end<=8.881784197001252e-16LF*d[5]) end=d[5];
    if(end<d[5] && DT<d[3]){s[0]=3.0LF;return;}
    s[10]=1.0LF;s[7]=0.0LF;s[1]=end;s[3]+=1.0LF;
    s[12]+=INNER_STEPS;IN_FLIGHT=0.0LF;
    s[11]=double((p.n-FAST_N+255)/256);
    dispatchSize(64,FACE_BLOCKS);
    dispatchSize(68,(p.n-FAST_N+255)/256);
#elif defined(LF_SC_INTEGRAL)
    if(id>=M) return;
    int f=indices[p.h0+id];
    if(id<FAST_M){
        d[VOLUME+f]+=d[OWNED_VOLUME+id];
        if(id<CROSS_N) for(int j=0;j<5;j++) d[FACES+j*M+f]=d[INTEGRAL+j*CROSS_N+id]/DT;
    } else d[VOLUME+f]+=d[FACES+f]*d[GEOM+f]*DT;
#endif
}
