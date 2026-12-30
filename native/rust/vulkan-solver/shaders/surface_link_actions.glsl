// SPDX-License-Identifier: AGPL-3.0-only
// Passive Hancock exchanges, based on FloodWarp hancock_structure_adjoint.py.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
// All actions condition on the accepted step, ordering and hydraulic branches.
// Edge and endpoint kernels exchange contributions through signed incidences.
// No endpoint atomics or trajectory-sized structure arrays are needed.
#define REVERSE_LINK (p.delta!=0)
#define SEND_BAR (POST_LINK_INPUT+3*END_COUNT)
#define GET_BAR (SEND_BAR+END_COUNT)
#define DREQUEST (GET_BAR+END_COUNT)
#define DROOM (DREQUEST+LINK_COUNT)
#define PAIR_R (DROOM+LINK_COUNT)
#define PAIR_H (PAIR_R+2*LINK_COUNT)
#define PAIR_Z (PAIR_H+2*LINK_COUNT)
#define CHANGE_LINK(j,f) d[ALINK+(f)*LINK_COUNT+(j)]
#define DV(j) CHANGE_LINK(j,12)
#define DQ(j) CHANGE_LINK(j,13)

dvec3 linkInput(int slot){
    if(!REVERSE_LINK) return stateAt(WATER,NODE(slot));
    return dvec3(d[POST_LINK_INPUT+slot],d[POST_LINK_INPUT+END_COUNT+slot],
                 d[POST_LINK_INPUT+2*END_COUNT+slot]);
}
int sillField(int j,int endId){
    int kind=int(LINK(j,2));
    if(kind==2 || kind==3) return 4;
    return kind==4?2:2+endId;
}

#ifdef SW_AD_LINK_REQUEST
void requestAction(int j){
    int a=int(LINK(j,0)),b=int(LINK(j,1));
    int ca=NODE(a),cb=NODE(b);
    dvec2 stage=dvec2(d[BED+ca]+beforeLink(a),d[BED+cb]+beforeLink(b));
    dvec2 invert=dvec2(LINK(j,5),LINK(j,6)),level=max(stage,invert);
    Law slope;
    double volume=DT*linkDischarge(j,level.x,level.y,slope);
    double aa=cellArea(ca),ab=cellArea(cb);
    double factor=aa==ab?0.5LF*aa:1.0LF/(1.0LF/aa+1.0LF/ab);
    dvec2 roomSlope=factor*sign(level.x-level.y)*dvec2(1.,-1.);
    // Match the accepted min(abs(request), head_room) including ties.
    bool freeFlow=abs(volume)<d[ROOM+j];
    double weight=freeFlow?DT:0.0LF;
    dvec2 headSlope=freeFlow?DT*slope.head:sign(volume)*roomSlope;
    if(int(LINK(j,2))==0){
        slope.control[0]+=slope.control[1];
        slope.control[1]=0.0LF;
    }else if(int(LINK(j,2))==4){
        slope.control[2]+=slope.control[3];
        slope.control[3]=0.0LF;
    }
    if(REVERSE_LINK){
        double req=d[DREQUEST+j]+d[PAIR_R+2*j]+d[PAIR_R+2*j+1];
        double room=d[PAIR_H+2*j]+d[PAIR_H+2*j+1];
        dvec2 seed=req*headSlope+room*roomSlope;
        for(int f=0;f<12;f++) CHANGE_LINK(j,f)+=req*weight*slope.control[f];
        for(int e=0;e<2;e++){
            bool clamped=stage[e]<=invert[e];
            CHANGE_LINK(j,sillField(j,e))+=d[PAIR_Z+2*j+e]+(clamped?seed[e]:0.0LF);
            d[PAIR_R+2*j+e]=clamped?0.0LF:seed[e];
        }
    }else{
        dvec2 dh=dvec2(d[AQ+ca]+d[ABED+ca],d[AQ+cb]+d[ABED+cb]);
        for(int e=0;e<2;e++) if(stage[e]<=invert[e]) dh[e]=CHANGE_LINK(j,sillField(j,e));
        double direct=0.0LF;
        for(int f=0;f<12;f++) direct+=slope.control[f]*CHANGE_LINK(j,f);
        d[DREQUEST+j]=dot(headSlope,dh)+weight*direct;
        d[DROOM+j]=dot(roomSlope,dh);
    }
}
#endif

#ifdef SW_AD_LINK_UPDATE
void endpointAction(int slot){
    int k=NODE(slot);
    dvec3 q=linkInput(slot),v=stateAt(AQ,k);
    double area=cellArea(k);
    double incoming=0.0LF,outgoing=0.0LF,di=0.0LF,du=0.0LF;
    for(int i=ROW(slot);i<ROW(slot+1);i++){
        int side=SIDE(i),j=abs(side)-1;
        double signV=double(sign(side)),value=signV*d[ACTUAL+j];
        outgoing+=max(0.0LF,value);
        incoming-=min(0.0LF,value);
        if(!REVERSE_LINK){
            if(value>=0.0LF) du+=signV*DV(j);
            if(value<=0.0LF) di-=signV*DV(j);
        }
    }
    double raw=q.x-outgoing/area,left=max(0.0LF,raw);
    bool moving=left+incoming/area>DRY;
    bool debit=outgoing>0.0LF && q.x>0.0LF;
    if(REVERSE_LINK){
        if(!moving) v.yz=dvec2(0.);
        double remain=v.x,base=0.0LF;
        d[GET_BAR+slot]=-v.x/area;
        if(debit){
            double change=dot(v.yz,q.yz)/q.x;
            remain+=change;
            base=-change*left/q.x;
            v.yz*=left/q.x;
        }
        if(raw<0.0LF) remain=0.0LF;
        d[SEND_BAR+slot]=-remain/area;
        v.x=base+remain;
    }else{
        double delta=raw<0.0LF?0.0LF:v.x-du/area;
        if(!moving) v.yz=dvec2(0.);
        else if(debit) v.yz=(left/q.x)*v.yz+q.yz*((delta-(left/q.x)*v.x)/q.x);
        v.x=delta+di/area;
    }
    putState(AQ,k,v);
}
#endif

#ifdef SW_AD_LINK_ACCEPT
double debitSeed(int slot,double signedVolume){
    return (signedVolume>=0.0LF?d[SEND_BAR+slot]:0.0LF)
           +(signedVolume<=0.0LF?d[GET_BAR+slot]:0.0LF);
}
void acceptedAction(int j){
    double request=d[REQUEST+j];
    int origin=request>=0.0LF?0:1;
    int donor=int(LINK(j,origin)),receiver=int(LINK(j,1-origin));
    bool send=d[DONATE+donor]<d[RECEIVE+receiver];
    double factor=min(d[DONATE+donor],d[RECEIVE+receiver]);
    if(REVERSE_LINK){
        double actual=d[ACTUAL+j];
        double seed=DV(j)+DQ(j)/DT+debitSeed(int(LINK(j,0)),actual)
                                      -debitSeed(int(LINK(j,1)),-actual);
        d[DREQUEST+j]=factor*seed;
        d[PAIR_R+2*j+origin]=send?request*seed:0.0LF;
        d[PAIR_R+2*j+1-origin]=send?0.0LF:request*seed;
        DV(j)=0.0LF;
        DQ(j)=0.0LF;
    }else{
        double df=send?d[SEND_BAR+donor]:d[GET_BAR+receiver];
        DV(j)=d[DREQUEST+j]*factor+request*df;
        DQ(j)=DV(j)/DT;
    }
}
#endif

#ifdef SW_AD_LINK_BUDGET
void budgetAction(int slot){
    int k=NODE(slot);
    LinkBudget b=limitsAt(slot);
    double send=0.0LF,receive=0.0LF;
    if(REVERSE_LINK){
        for(int i=ROW(slot);i<ROW(slot+1);i++){
            int side=SIDE(i),j=abs(side)-1;
            double value=double(sign(side))*d[REQUEST+j];
            double seed=d[PAIR_R+2*j+int(side<0)];
            if(value>0.0LF) send+=seed;
            if(value<0.0LF) receive+=seed;
        }
    }
    for(int i=ROW(slot);i<ROW(slot+1);i++){
        int side=SIDE(i),j=abs(side)-1,e=int(side<0);
        int pos=2*j+e;
        double signV=double(sign(side)),value=signV*d[REQUEST+j];
        // Derivatives of the binding numerator and denominator only.
        double request=0.0LF,room=0.0LF,depth=0.0LF,stage=0.0LF;
        if(value>0.0LF && i<=b.prefix){
            request=-signV*b.give/b.prefixTotal;
            if(i==b.sendRoom) room=1.0LF/b.prefixTotal;
            else if(b.sendRoom<0 && i==b.prefix){
                double h=beforeLink(slot),available=d[BED+k]+h-LINK(j,5+e);
                double scale=(1.0LF-2.e-15LF)*cellArea(k)/b.prefixTotal;
                if(h<max(0.0LF,available)) depth=scale;
                else if(available>=0.0LF) stage=scale;
            }
        }else if(value<0.0LF && b.receiveRoom>=0){
            request=signV*b.receive/b.inflow;
            if(i==b.receiveRoom) room=1.0LF/b.inflow;
        }
        if(REVERSE_LINK){
            double seed=value>0.0LF?send:receive;
            d[PAIR_R+pos]=request*seed;
            d[PAIR_H+pos]=room*seed;
            d[PAIR_Z+pos]=-stage*seed;
            d[AQ+k]+=(depth+stage)*seed;
            d[ABED+k]+=stage*seed;
        }else{
            double response=request*d[DREQUEST+j]+room*d[DROOM+j]
                +(depth+stage)*d[AQ+k]+stage*(d[ABED+k]-CHANGE_LINK(j,sillField(j,e)));
            if(value>0.0LF) send+=response;
            if(value<0.0LF) receive+=response;
        }
    }
    if(!REVERSE_LINK){
        d[SEND_BAR+slot]=send;
        d[GET_BAR+slot]=receive;
    }
}
#endif

void linkAction(){
#ifdef SW_AD_LINK_STATE
    if(id>=END_COUNT) return;
    int k=NODE(id);
    double taken;
    dvec3 q=source(drag(beforeDrag(k),k),k,true,taken);
    for(int a=0;a<3;a++) d[POST_LINK_INPUT+a*END_COUNT+id]=q[a];
#elif defined(SW_AD_LINK_REQUEST)
    if(id<LINK_COUNT) requestAction(id);
#elif defined(SW_AD_LINK_BUDGET)
    if(id<END_COUNT) budgetAction(id);
#elif defined(SW_AD_LINK_ACCEPT)
    if(id<LINK_COUNT) acceptedAction(id);
#elif defined(SW_AD_LINK_UPDATE)
    if(id<END_COUNT) endpointAction(id);
#elif defined(SW_AD_LINK_GATHER)
    if(id>=END_COUNT) return;
    double contribution=0.0LF;
    for(int i=ROW(id);i<ROW(id+1);i++){
        int side=SIDE(i);
        contribution+=d[PAIR_R+2*(abs(side)-1)+int(side<0)];
    }
    d[AQ+NODE(id)]+=contribution;
    d[ABED+NODE(id)]+=contribution;
#endif
}
