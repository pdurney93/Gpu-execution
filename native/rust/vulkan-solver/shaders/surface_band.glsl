// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp hancock_local.py. Copyright (C) 2026
// Lincoln Agritech Ltd. Developed by Patrick Durney.
// The band is bounded by one quarter of active cells. Reuse dormant
// pressure vectors for all face sums, the original cell state and its
// gross donor budget. Only the shared macro update can post a volume.
#define CAPACITY p.head
#define BAND_CELLS (WORK+6*CAPACITY)
#define BAND_SPEED (WORK+7*CAPACITY)
#define BAND_SIZE int(control[136])
#define SUB_DT (DT/10.0LF)

void dilateX(int k) {
    int column=k%NX;
    double peak=0.0LF;
    for(int i=max(-column,-5);i<=min(5,NX-1-column);i++) peak=max(peak,d[AP+k+i]);
    d[INV+k]=peak*16.0LF>HMAX?1.0LF:0.0LF;
}
void packBand(int k) {
    int row=k/NX;
    double peak=0.0LF;
    for(int j=max(-row,-5);j<=min(5,NY-1-row);j++) peak=max(peak,d[INV+k+j*NX]);
    if(peak==0.0LF) return;
    int w=p.n+k+k/NX,b=p.n+FX+k;
    bool unsafeCell=indices[w]==3 || indices[w+1]==3 || indices[b]==3 || indices[b+NX]==3;
    unsafeCell=unsafeCell || d[FIRST+k]<=2.0LF*DRY;
    for(int j=0;j<4;j++) {
        int other=neighbor(k,j/2,2*(j%2)-1);
        if(other>=0 && d[FIRST+other]<=2.0LF*DRY) unsafeCell=true;
    }
    if(unsafeCell) atomicOr(control[137],1u);
    d[MASK+k]=1.0LF;
    int slot=int(atomicAdd(control[136],1u));
    if(slot>=CAPACITY) return;
    if(LINEARIZED){
        d[p.col+k]=double(slot+1);
        d[(p.col+p.n)+slot]=double(k);
    }
    d[BAND_CELLS+slot]=double(k);
    int record=WORK+6*slot;
    for(int j=0;j<3;j++) {
        d[record+j]=d[FIRST+j*p.n+k];
        d[record+3+j]=0.0LF;
    }
    d[record+5]=d[FIRST+k];
}
void enableBand() {
    bool local=s[9]!=0.0LF && CANDIDATE && BAND_SIZE>0 && BAND_SIZE<=CAPACITY && control[137]==0u;
    if(s[9]!=0.0LF && CANDIDATE) s[20]=local?1.0LF:0.0LF;
    s[27]=local?1.0LF:0.0LF;
    control[138]=0u;
    control[140]=local && DT<=BOUND?uint((BAND_SIZE+255)/256):0u;
    control[141]=1u;control[142]=1u;
}
int bandFace(int k,int side) {
    int axis=side/2;
    if(side%2==1 && inBand(neighbor(k,axis,1))) return -1;
    return axis==0?k+k/NX+side:FX+k+(side%2)*NX;
}
void localFlux(int slot,int k) {
    double rate=d[BAND_SPEED+slot];
    for(int side=0;side<4;side++) {
        int f=bandFace(k,side);
        if(f<0) continue;
        rate=max(rate,face(f));
        int index=EAST+slot+side*CAPACITY;
        for(int j=0;j<5;j++) {
            double prev=p.pass==0?0.0LF:d[index+j*p.n];
            d[index+j*p.n]=prev+d[FACES+j*NF+f];
        }
    }
    d[BAND_SPEED+slot]=rate;
}
dvec3 bandFlux(int f,int axis,bool low) {
    dvec3 value=dvec3(d[FACES+f],d[FACES+NF+f],d[FACES+2*NF+f]);
    value[axis+1]-=d[FACES+(low?4:3)*NF+f];
    return value;
}
void advanceBand(int slot,int k) {
    int w=k+k/NX,b=FX+k;
    dvec3 west=bandFlux(w,0,true),east=bandFlux(w+1,0,false);
    dvec3 south=bandFlux(b,1,true),north=bandFlux(b+NX,1,false);
    double scale=SUB_DT/d[0];
    dvec3 q=stateAt(FIRST,k)+scale*(west-east)+scale*(south-north);
    dvec2 force=d[MID+k]*dvec2(d[SX+k],d[SY+k]);
    q.yz-=scale*G*force;
    int balance=WORK+6*slot+3;
    d[balance]+=force.x;
    d[balance+1]+=force.y;
    double outflow=max(0.0LF,east.x)-min(0.0LF,west.x)+max(0.0LF,north.x)-min(0.0LF,south.x);
    d[balance+2]-=scale*outflow;
    double speed=abs(q.y)+abs(q.z);
    if(d[balance+2]<=0.0LF || q.x<=DRY || !finite64(q.x+q.y+q.z) ||
       speed*speed>0.64LF*G*q.x*q.x*q.x) {
        atomicOr(control[138],1u);
    } else {
        putState(FIRST,k,q);
        d[RECIP+k]=1.0LF/q.x;
    }
}
void averageBand(int slot,int k) {
    int record=WORK+6*slot;
    dvec3 start=dvec3(d[record],d[record+1],d[record+2]);
    putState(FIRST,k,start);
    putState(MID,k,start);
    if(LINEARIZED) d[RECIP+k]=1.0LF/start.x;
    double factor=0.1LF/start.x;
    putSlopes(SX,k,dvec4(factor*d[record+3],0.0LF,0.0LF,0.0LF));
    putSlopes(SY,k,dvec4(factor*d[record+4],0.0LF,0.0LF,0.0LF));
    for(int side=0;side<4;side++) {
        int f=bandFace(k,side);
        if(f<0) continue;
        int index=EAST+slot+side*CAPACITY;
        for(int j=0;j<5;j++) d[FACES+j*NF+f]=0.1LF*d[index+j*p.n];
    }
}

// Compact local tape for one accepted macro step. Pressure assembly
// overwrites the primal packing scratch before the derivative action.
#define LOCAL_STEP(step) ((p.col+p.n)+(1+4*(step))*CAPACITY)
#define RUNNING ((p.col+p.n)+41*CAPACITY)
#define AUX (RUNNING+3*CAPACITY)
int bandSlot(int k){return int(d[p.col+k])-1;}
dvec3 bandState(int base,int i){
    return dvec3(d[base+i],d[base+CAPACITY+i],d[base+2*CAPACITY+i]);
}
void putBandState(int base,int i,dvec3 value){
    for(int j=0;j<3;j++) d[base+j*CAPACITY+i]=value[j];
}
