// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp hancock_structures.py and structure_kernels.py.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
// Sparse passive links act on the committed state after the second source
// half-step. The pressure and face ledgers exclude these internal transfers.
#define LINK_COUNT p.offset
#define END_COUNT p.row
#define LINK(j,i) d[p.restart+16*(j)+(i)]
#define NODE_BASE (p.restart+16*LINK_COUNT)
#define NODE(i) int(d[NODE_BASE+(i)])
#define ROW_BASE (NODE_BASE+END_COUNT)
#define ROW(i) int(d[ROW_BASE+(i)])
#define SIDES (ROW_BASE+END_COUNT+1)
#define SIDE(i) int(d[SIDES+(i)])
#define RECORDS (SIDES+2*LINK_COUNT)
#define LOG_VALUE(j,i) d[RECORDS+7*(j)+(i)]
#define ACTUAL (RECORDS+7*LINK_COUNT)
#define REQUEST (ACTUAL+LINK_COUNT)
#define ROOM (REQUEST+LINK_COUNT)
#define OLD_PEAK (ROOM+LINK_COUNT)
#define DONATE (OLD_PEAK+END_COUNT)
#define RECEIVE (DONATE+END_COUNT)

#define POST_LINK_INPUT (RECEIVE+END_COUNT)
double beforeLink(int slot){
    return p.delta!=0?d[POST_LINK_INPUT+slot]:d[WATER+NODE(slot)];
}
double cellArea(int k){return xSize(k)*ySize(k);}

// acos has no FP64 overload in GLSL. Halve the angle twice to evaluate
// the atan series on [0,tan(pi/8)]. Preserve resolution at both ends.
double pipeAngle(double x){
    double c=abs(x);
    double u=sqrt((1.0LF-c)/(1.0LF+c));
    double t=u/(1.0LF+sqrt(1.0LF+u*u));
    double term=t,total=t;
    for(int j=3;j<=41;j+=2){
        term*=-t*t;
        total+=term/double(j);
    }
    double angle=4.0LF*total;
    return x<0.0LF?3.14159265358979323846LF-angle:angle;
}

// Opening derivatives are evaluated only for the action dispatch.
// Keep the geometric and energy-loss branches common with the primal.
struct Law {
    dvec2 head;
    double control[12];
};
double linkDischarge(int j,double a,double b,out Law slope){
#ifdef SW_AD_LINK_REQUEST
    slope.head=dvec2(0.);
    for(int f=0;f<12;f++) slope.control[f]=0.0LF;
#endif
    double diff=a-b;
    if(diff==0.0LF || (LINK(j,14)==1.0LF && diff<0.0LF)) return 0.0LF;
    double up=max(a,b),down=min(a,b),rate;
    int kind=int(LINK(j,2));
    double signQ=sign(diff);
    int high=diff>0.0LF?0:1,low=1-high;
    if(kind==2 || kind==3){
        double crest=LINK(j,11);
        double head=up-crest;
        if(head<=0.0LF) return 0.0LF;
        double sub=clamp((down-crest)/head,0.0LF,1.0LF);
        double ratio=1.0LF-sub*sqrt(sub);
        if(ratio<=0.0LF) return 0.0LF;
        double correction=attenuation(-0.385LF*logRatio(ratio));
        rate=LINK(j,13)*LINK(j,12)*head*sqrt(head)*correction;
#ifdef SW_AD_LINK_REQUEST
        double partialLow=-0.385LF*1.5LF*sqrt(sub)*rate/(ratio*head);
        slope.head[high]=signQ*(1.5LF*rate/head-sub*partialLow);
        slope.head[low]=signQ*partialLow;
        slope.control[4]=-slope.head.x-slope.head.y;
        double factor=signQ*head*sqrt(head)*correction;
        slope.control[9]=factor*LINK(j,12);
        slope.control[10]=factor*LINK(j,13);
#endif
    }else{
        double w=LINK(j,3),h=LINK(j,4);
        double depth=min(h,up-LINK(j,diff>0.0LF?5:6));
        if(depth<=0.0LF) return 0.0LF;
        double area=w*depth,perimeter=w+2.0LF*depth;
        dvec2 areaSlope=dvec2(depth,w), perimeterSlope=dvec2(1.,2.);
        if(kind==0){
            double radius=w*0.5LF;
            if(depth>=h){
                area=0.78539816339744830962LF*w*w;
                perimeter=3.14159265358979323846LF*w;
                areaSlope=dvec2(0.5LF*perimeter,0.);
                perimeterSlope=dvec2(3.14159265358979323846LF,0.);
            }else{
                double x=clamp((radius-depth)/radius,-1.0LF,1.0LF);
                double angle=pipeAngle(x);
                double halfChord=sqrt(max(0.0LF,(w-depth)*depth));
                area=radius*radius*angle-(radius-depth)*halfChord;
                perimeter=w*angle;
#ifdef SW_AD_LINK_REQUEST
                // Differentiate the circular segment at fixed diameter
                // and recover the other partial by homogeneity.
                areaSlope=dvec2(radius*angle-halfChord,2.0LF*halfChord);
                perimeterSlope=dvec2(angle-depth/halfChord,w/halfChord);
#endif
            }
        }
        if(area<=1.e-12LF || perimeter<=1.e-12LF) return 0.0LF;
        double radius=area/perimeter,n=LINK(j,8);
        double loss=1.0LF+LINK(j,9)+LINK(j,10);
        // Warp widens the result of the literal FP32 division 4/3.
        // Keep the radius and power in FP64, including the small correction.
        // glslang folds a nested FP32 division at double precision.
        const double shift=1.33333337306976318359375LF-4.0LF/3.0LF;
        double power=radius*positiveRoot(radius)*attenuation(-shift*logRatio(radius));
        double friction=2.0LF*G*n*n*LINK(j,7)/power;
        loss+=friction;
        rate=area*sqrt(2.0LF*G*abs(diff)/max(1.0LF,loss));
#ifdef SW_AD_LINK_REQUEST
        double lossSlope=-0.5LF*signQ*rate/loss;
        double exponent=1.33333337306976318359375LF;
        dvec2 geom=(signQ*rate/area)*areaSlope
                   -lossSlope*friction*exponent*(areaSlope/area-perimeterSlope/perimeter);
        slope.control[0]=geom.x;
        slope.head=dvec2(1.,-1.)*(0.5LF*rate/abs(diff));
        if(h<up-LINK(j,5+high)) slope.control[1]=geom.y;
        else {
            slope.head[high]+=geom.y;
            slope.control[2+high]=-geom.y;
        }
        slope.control[5]=lossSlope*4.0LF*G*n*LINK(j,7)/power;
        slope.control[6]=lossSlope*2.0LF*G*n*n/power;
        slope.control[7]=lossSlope;
        slope.control[8]=lossSlope;
#endif
    }
#ifdef SW_AD_LINK_REQUEST
    if(rate>=LINK(j,15)){
        slope.head=dvec2(0.);
        for(int f=0;f<11;f++) slope.control[f]=0.0LF;
        slope.control[11]=signQ;
    }
#endif
    return signQ*min(rate,LINK(j,15));
}

// Record which constraint bound the forward minimum. Unused fields are
// eliminated in forward-only pipelines. Ties prefer the last candidate.
struct LinkBudget {
    int prefix,sendRoom,receiveRoom;
    double prefixTotal,inflow,give,receive;
};
LinkBudget limitsAt(int slot){
    LinkBudget b=LinkBudget(-1,-1,-1,0.0LF,0.0LF,1.0LF,1.0LF);
    int outgoingRoom=-1,incomingRoom=-1;
    int k=NODE(slot);
    double depth=beforeLink(slot),outflow=0.0LF,inflow=0.0LF;
    double donor=1.0LF,sendLimit=1.e100LF,receiveLimit=1.e100LF;
    // FloodWarp orders the signed incidences by decreasing sill height.
    for(int i=ROW(slot);i<ROW(slot+1);i++){
        int side=SIDE(i),j=abs(side)-1;
        double v0=double(sign(side))*d[REQUEST+j];
        if(v0>0.0LF){
            outflow+=v0;
            if(d[ROOM+j]<=sendLimit){sendLimit=d[ROOM+j];outgoingRoom=i;}
            double sill=LINK(j,side>0?5:6);
            double available=clamp(d[BED+k]+depth-sill,0.0LF,depth)*cellArea(k);
            if(outflow>=available){
                double candidate=(1.0LF-2.e-15LF)*available/outflow;
                if(candidate<=donor){
                    donor=candidate;
                    b.prefix=i;
                    b.prefixTotal=outflow;
                }
            }
        }else if(v0<0.0LF){
            inflow-=v0;
            if(d[ROOM+j]<=receiveLimit){receiveLimit=d[ROOM+j];incomingRoom=i;}
        }
    }
    b.give=donor;
    if(outflow>sendLimit && sendLimit/outflow<=donor){
        b.give=sendLimit/outflow;
        b.sendRoom=outgoingRoom;
        b.prefix=ROW(slot+1)-1;
        b.prefixTotal=outflow;
    }
    if(inflow>receiveLimit){
        b.receive=receiveLimit/inflow;
        b.receiveRoom=incomingRoom;
        b.inflow=inflow;
    }
    return b;
}

void linkStep(){
    if(s[10]==0.0LF) return;
#ifdef SW_LINK_SAVE
    if(id<END_COUNT) d[OLD_PEAK+id]=d[PEAK+NODE(id)];
#elif defined(SW_LINK_REQUEST)
    if(id>=LINK_COUNT) return;
    int a=NODE(int(LINK(id,0))),b=NODE(int(LINK(id,1)));
    double ea=max(d[BED+a]+beforeLink(int(LINK(id,0))),LINK(id,5));
    double eb=max(d[BED+b]+beforeLink(int(LINK(id,1))),LINK(id,6));
    Law unused;
    double volume=DT*linkDischarge(id,ea,eb,unused);
    double aa=cellArea(a),ab=cellArea(b),dh=abs(ea-eb);
    double room=aa==ab?dh*0.5LF*aa:dh/(1.0LF/aa+1.0LF/ab);
    if(!finite64(volume) || !finite64(room)) atomicOr(control[0],1u);
    d[ROOM+id]=room;
    d[REQUEST+id]=sign(volume)*min(abs(volume),room);
    if(p.delta!=0) return;
    LOG_VALUE(id,4)=max(LOG_VALUE(id,4),dh);
    LOG_VALUE(id,6)=volume;
#elif defined(SW_LINK_BUDGET)
    if(id>=END_COUNT) return;
    LinkBudget b=limitsAt(id);
    d[DONATE+id]=b.give;
    d[RECEIVE+id]=b.receive;
#elif defined(SW_LINK_ACCEPT)
    if(id>=LINK_COUNT) return;
    double v0=d[REQUEST+id];
    int from=int(LINK(id,v0>=0.0LF?0:1)),to=int(LINK(id,v0>=0.0LF?1:0));
    v0*=min(d[DONATE+from],d[RECEIVE+to]);
    d[ACTUAL+id]=v0;
    if(p.delta!=0) return;
    LOG_VALUE(id,0)=v0/DT;
    LOG_VALUE(id,1)+=max(v0,0.0LF);
    LOG_VALUE(id,2)-=min(v0,0.0LF);
    LOG_VALUE(id,3)=max(LOG_VALUE(id,3),abs(v0/DT));
    if(abs(LOG_VALUE(id,6))>abs(v0)) LOG_VALUE(id,5)+=1.0LF;
#elif defined(SW_LINK_APPLY)
    if(id>=END_COUNT) return;
    int k=NODE(id);
    double outflow=0.0LF,inflow=0.0LF;
    for(int i=ROW(id);i<ROW(id+1);i++){
        int side=SIDE(i);
        double v0=double(sign(side))*d[ACTUAL+abs(side)-1];
        outflow+=max(0.0LF,v0);inflow-=min(0.0LF,v0);
    }
    dvec3 q=stateAt(WATER,k);
    double area=cellArea(k),left=max(0.0LF,q.x-outflow/area);
    if(outflow>0.0LF && q.x>0.0LF) q.yz*=left/q.x;
    q.x=left+inflow/area;
    if(q.x<=DRY) q.yz=dvec2(0.);
    if(!finite64(q.x+q.y+q.z)) atomicOr(control[0],1u);
    putState(WATER,k,q);
    d[PEAK+k]=max(d[OLD_PEAK+id],q.x);
#endif
}
