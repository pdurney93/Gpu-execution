// SPDX-License-Identifier: AGPL-3.0-only
// Conditional derivatives of FloodWarp's ten short Hancock steps.
// Only the band moves. The exterior midpoint and exterior primitive
// stencil inputs stay frozen throughout the shared macro interval.
void rewindBand(int i,int k) {
    dvec3 q=bandState(LOCAL_STEP(p.pass),i);
    putState(FIRST,k,q);
    d[RECIP+k]=1.0LF/q.x;
    if(p.delta!=0){
        if(p.pass==9) putBandState(RUNNING,i,dvec3(0.));
    } else if(p.pass==0){
        putBandState(RUNNING,i,stateAt(AFIRST,k));
        d[AUX+i]=d[SX+k];d[AUX+CAPACITY+i]=d[SY+k];
        d[AUX+2*CAPACITY+i]=0.0LF;d[AUX+3*CAPACITY+i]=0.0LF;
    }
}
int sumOffset(int slot,int side){
    return AUX+(4+5*side)*CAPACITY+slot;
}
void linearBandFlux(int i,int k){
    for(int side=0;side<4;side++){
        int f=bandFace(k,side);
        if(f<0) continue;
        linearFace(f);
        for(int j=0;j<5;j++){
            int pos=sumOffset(i,side)+j*CAPACITY;
            d[pos]=(p.pass==0?0.0LF:d[pos])+d[AFACES+j*NF+f];
        }
    }
}
dvec3 linearBandValue(int f,int axis,bool low){
    dvec3 value=faceVector(AFACES,f);
    value[axis+1]-=d[AFACES+(low?4:3)*NF+f];
    return value;
}
void linearBandUpdate(int i,int k){
    int w=k+k/NX,b=FX+k;
    dvec3 dq=stateAt(AFIRST,k);
    double scale=SUB_DT/d[0];
    dq+=scale*(linearBandValue(w,0,true)-linearBandValue(w+1,0,false));
    dq+=scale*(linearBandValue(b,1,true)-linearBandValue(b+NX,1,false));
    dvec2 force=d[AMID+k]*dvec2(d[SX+k],d[SY+k])+d[MID+k]*dvec2(d[ASX+k],d[ASY+k]);
    d[AUX+2*CAPACITY+i]+=force.x;d[AUX+3*CAPACITY+i]+=force.y;
    dq.yz-=scale*G*force;
    putState(AFIRST,k,dq);
}
void averageBandDirection(int i,int k){
    dvec3 q=bandState(LOCAL_STEP(0),i),dq=bandState(RUNNING,i);
    putState(FIRST,k,q);putState(MID,k,q);
    putState(AFIRST,k,dq);putState(AMID,k,dq);
    d[RECIP+k]=1.0LF/q.x;
    for(int j=0;j<2;j++){
        double value=d[AUX+j*CAPACITY+i];
        double grad=(0.1LF*d[AUX+(2+j)*CAPACITY+i]-value*dq.x)/q.x;
        putSlopes(j==0?SX:SY,k,dvec4(value,0.,0.,0.));
        putSlopes(j==0?ASX:ASY,k,dvec4(grad,0.,0.,0.));
    }
    for(int side=0;side<4;side++){
        int f=bandFace(k,side);
        if(f<0) continue;
        for(int j=0;j<5;j++) d[AFACES+f+j*NF]=0.1LF*d[sumOffset(i,side)+j*CAPACITY];
    }
}
void pullBandFaces(int k){
    for(int side=0;side<4;side++){
        int f=bandFace(k,side);
        if(f<0) continue;
        FaceMap m;
        if(!faceMap(f,m)) continue;
        dvec3 a=inBand(m.a)?bandState(RUNNING,bandSlot(m.a)):dvec3(0.);
        dvec3 b=inBand(m.b)?bandState(RUNNING,bandSlot(m.b)):dvec3(0.);
        double scale=SUB_DT/d[0];
        dvec3 flow=faceVector(AFACES,f)+scale*(b-a);
        dvec2 pressure=dvec2(d[AFACES+3*NF+f],d[AFACES+4*NF+f]);
        pressure+=scale*dvec2(a[1+m.axis],-b[1+m.axis]);
        TraceSeed left,right;
        pullTraces(f,m,flow,pressure,left,right);
        if(p.pass<9){
            if(m.a>=0 && !inBand(m.a)) gatherFace(f,0,left.q,left.grad,left.bed);
            if(m.b>=0 && !inBand(m.b)) gatherFace(f,1,right.q,right.grad,right.bed);
        }
        storeTrace(f,0,left);storeTrace(f,1,right);
        if(p.pass==0){d[AFACES+f]=0.0LF;d[AFACES+NF+f]=0.0LF;}
    }
}
