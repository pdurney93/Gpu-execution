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
#define REQUEST (RECORDS+7*LINK_COUNT)
#define ROOM (REQUEST+LINK_COUNT)
#define ACTUAL (ROOM+LINK_COUNT)
#define OLD_PEAK (ACTUAL+LINK_COUNT)
#define DONATE (OLD_PEAK+END_COUNT)
#define RECEIVE (DONATE+END_COUNT)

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

double linkDischarge(int j,double a,double b){
    double diff=a-b;
    if(diff==0.0LF || (LINK(j,14)==1.0LF && diff<0.0LF)) return 0.0LF;
    double up=max(a,b),down=min(a,b),rate;
    int kind=int(LINK(j,2));
    if(kind==2 || kind==3){
        double crest=LINK(j,11);
        double head=up-crest;
        if(head<=0.0LF) return 0.0LF;
        double sub=clamp((down-crest)/head,0.0LF,1.0LF);
        double ratio=1.0LF-sub*sqrt(sub);
        if(ratio<=0.0LF) return 0.0LF;
        double correction=attenuation(-0.385LF*logRatio(ratio));
        rate=LINK(j,13)*LINK(j,12)*head*sqrt(head)*correction;
    }else{
        double w=LINK(j,3),h=LINK(j,4);
        double depth=min(h,up-LINK(j,diff>0.0LF?5:6));
        if(depth<=0.0LF) return 0.0LF;
        double area=w*depth,perimeter=w+2.0LF*depth;
        if(kind==0){
            double radius=w*0.5LF;
            if(depth>=h){
                area=0.78539816339744830962LF*w*w;
                perimeter=3.14159265358979323846LF*w;
            }else{
                double x=clamp((radius-depth)/radius,-1.0LF,1.0LF);
                double angle=pipeAngle(x);
                area=radius*radius*angle-(radius-depth)*sqrt(max(0.0LF,(w-depth)*depth));
                perimeter=w*angle;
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
        loss+=2.0LF*G*n*n*LINK(j,7)/power;
        rate=area*sqrt(2.0LF*G*abs(diff)/max(1.0LF,loss));
    }
    return sign(diff)*min(rate,LINK(j,15));
}

void linkStep(){
    if(s[10]==0.0LF) return;
#ifdef SW_LINK_SAVE
    if(id<END_COUNT) d[OLD_PEAK+id]=d[PEAK+NODE(id)];
#elif defined(SW_LINK_REQUEST)
    if(id>=LINK_COUNT) return;
    int a=NODE(int(LINK(id,0))),b=NODE(int(LINK(id,1)));
    double ea=max(d[BED+a]+d[WATER+a],LINK(id,5));
    double eb=max(d[BED+b]+d[WATER+b],LINK(id,6));
    double volume=DT*linkDischarge(id,ea,eb);
    double aa=cellArea(a),ab=cellArea(b),dh=abs(ea-eb);
    double room=aa==ab?dh*0.5LF*aa:dh/(1.0LF/aa+1.0LF/ab);
    if(!finite64(volume) || !finite64(room)) atomicOr(control[0],1u);
    d[ROOM+id]=room;
    d[REQUEST+id]=sign(volume)*min(abs(volume),room);
    LOG_VALUE(id,4)=max(LOG_VALUE(id,4),dh);
    LOG_VALUE(id,6)=volume;
#elif defined(SW_LINK_BUDGET)
    if(id>=END_COUNT) return;
    int k=NODE(id);
    double depth=d[WATER+k],outflow=0.0LF,inflow=0.0LF;
    double donor=1.0LF,sendLimit=1.e100LF,receiveLimit=1.e100LF;
    // FloodWarp orders the signed incidences by decreasing sill height.
    for(int i=ROW(id);i<ROW(id+1);i++){
        int side=SIDE(i),j=abs(side)-1;
        double v0=double(sign(side))*d[REQUEST+j];
        if(v0>0.0LF){
            outflow+=v0;
            sendLimit=min(sendLimit,d[ROOM+j]);
            double sill=LINK(j,side>0?5:6);
            double available=clamp(d[BED+k]+depth-sill,0.0LF,depth)*cellArea(k);
            if(outflow>=available) donor=min(donor,(1.0LF-2.e-15LF)*available/outflow);
        }else if(v0<0.0LF){
            inflow-=v0;
            receiveLimit=min(receiveLimit,d[ROOM+j]);
        }
    }
    d[DONATE+id]=outflow>sendLimit?min(donor,sendLimit/outflow):donor;
    d[RECEIVE+id]=inflow>receiveLimit?receiveLimit/inflow:1.0LF;
#elif defined(SW_LINK_ACCEPT)
    if(id>=LINK_COUNT) return;
    double v0=d[REQUEST+id];
    int from=int(LINK(id,v0>=0.0LF?0:1)),to=int(LINK(id,v0>=0.0LF?1:0));
    v0*=min(d[DONATE+from],d[RECEIVE+to]);
    d[ACTUAL+id]=v0;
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
