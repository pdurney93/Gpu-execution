// SPDX-License-Identifier: AGPL-3.0-only
// Adapted from FloodWarp full_swe_pumps.py and fv1_intakes.py.
// Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
// Each endpoint belongs to exactly one active pump and no passive links.
#define HAS_PUMPS ((OPTIONS & 131072)!=0)
#define PUMPS p.col
#define PUMP(i,j) d[p.part+12*(i)+(j)]
#define RECORD(i,j) d[p.part+12*PUMPS+8*(i)+(j)]
#define ENABLED(i) d[p.part+20*PUMPS+(i)]
#define START_PEAK(i) d[p.part+21*PUMPS+(i)]
#define CURVE(i,j) d[p.part+22*PUMPS+2*(i)+(j)]

double segmentVolume(double rate,double slope,double dt){
    double x=slope*dt;
    if(x<1.e-5LF) return rate*dt*(1.0LF-x*(0.5LF-x/6.0LF));
    return rate*((1.0LF-attenuation(x))/slope);
}
double curveVolume(int i,double lift,double change,double dt){
    double capacity=PUMP(i,8);
    double head=max(lift,0.0LF);
    double remaining=max(dt+min(lift,0.0LF)/(capacity*change),0.0LF);
    double volume=capacity*(dt-remaining);
    for(int j=int(PUMP(i,10));j<int(PUMP(i,11)) && remaining>0.0LF;j++){
        double end=CURVE(j+1,0),last=CURVE(j+1,1);
        if(head>=end) continue;
        double gradient=(CURVE(j,1)-last)/(end-CURVE(j,0));
        double rate=last+gradient*(end-head);
        double slope=gradient*change,span=(end-head)/change;
        double next=segmentVolume(rate,slope,remaining);
        if(next<span || last==0.0LF){
            volume+=min(span,next);
            break;
        }
        double ratio=(rate-last)/last;
        double elapsed=span/rate;
        if(ratio>1.e-6LF) elapsed=logRatio(rate/last)/slope;
        else if(slope>0.0LF) elapsed=span/last*(1.0LF-ratio*0.5LF+ratio*ratio/3.0LF);
        volume+=span;
        remaining-=elapsed;
        head=end;
    }
    return volume;
}
double screwVolume(int i,double h,double dt){
    double area=PUMP(i,2),stop=PUMP(i,6),capacity=PUMP(i,8),full=PUMP(i,9);
    double volume=max(h-full,0.0LF)*area;
    if(volume>=capacity*dt) return capacity*dt;
    double slope=capacity/(area*(full-stop));
    double rate=slope*area*(min(h,full)-stop);
    return volume+segmentVolume(rate,slope,dt-volume/capacity);
}
double debit(inout dvec3 q,double area,double amount,double reserve){
    if(q.x<=reserve || amount<=0.0LF) return 0.0LF;
    precise double after=max(reserve,q.x-amount/area);
    precise double removed=(q.x-after)*area;
    if(removed>amount){
        uvec2 bits=unpackDouble2x32(after);
        bits.x++;
        if(bits.x==0u) bits.y++;
        after=packDouble2x32(bits);
        removed=(q.x-after)*area;
    }
    if(removed>amount){
        after=max(reserve,q.x-(amount/area)*0.9999999999999991LF);
        removed=(q.x-after)*area;
    }
    if(removed<=0.0LF || removed>amount) return 0.0LF;
    q.yz*=after>DRY?after/q.x:0.0LF;
    q.x=after;
    return removed;
}
void pumpStep(int i){
    if(s[10]==0.0LF || i>=PUMPS) return;
    int a=int(PUMP(i,0)),b=int(PUMP(i,1));
#ifdef SW_PUMP_SAVE
    START_PEAK(i)=d[PEAK+a];
#elif defined(SW_PUMP_APPLY)
    dvec3 donor=stateAt(WATER,a);
    double h=donor.x,bed=d[BED+a],area=PUMP(i,2);
    double change=1.0LF/area,tail=PUMP(i,4);
    if(b>=0){
        tail=d[BED+b]+d[WATER+b];
        change+=1.0LF/PUMP(i,3);
    }
    double lift=tail-(bed+h);
    double stop=PUMP(i,6),head=PUMP(i,7);
    double tolerance=1.7763568394002505e-15LF*max(max(abs(tail),abs(bed)),max(h,head));
    RECORD(i,0)=0.0LF;
    RECORD(i,4)=max(lift,0.0LF);
    if(ENABLED(i)==0.0LF || h<=stop || head-lift<=tolerance){
        RECORD(i,7)=0.0LF;
        return;
    }
    if(RECORD(i,7)==0.0LF){
        if(h<PUMP(i,5)) return;
        RECORD(i,7)=1.0LF;
        RECORD(i,3)+=1.0LF;
    }
    double request=PUMP(i,8)*DT;
    if(PUMP(i,11)>PUMP(i,10)) request=curveVolume(i,lift,change,DT);
    else if(PUMP(i,9)>stop) request=screwVolume(i,h,DT);
    double allowed=min((h-stop)*area,(head-lift)/change);
    if(!finite64(request) || !finite64(allowed)){atomicOr(control[0],1u);return;}
    dvec3 next=donor;
    double volume=debit(next,area,min(request,allowed),stop);
    if(b>=0 && volume>0.0LF){
        double received=d[WATER+b]+volume/PUMP(i,3);
        if(!finite64(received)){atomicOr(control[0],1u);return;}
        if(received==d[WATER+b]){next=donor;volume=0.0LF;}
        else{
            d[WATER+b]=received;
            d[PEAK+b]=max(d[PEAK+b],received);
        }
    }
    putState(WATER,a,next);
    d[PEAK+a]=max(START_PEAK(i),next.x);
    RECORD(i,0)=volume/DT;
    precise double inc=volume-RECORD(i,2);
    precise double total=RECORD(i,1)+inc;
    precise double correction=(total-RECORD(i,1))-inc;
    RECORD(i,2)=correction;
    RECORD(i,1)=total;
    RECORD(i,5)=max(RECORD(i,5),volume/DT);
    if(request>=allowed || next.x<=stop || head-lift-volume*change<=tolerance){
        RECORD(i,6)+=1.0LF;
        RECORD(i,7)=0.0LF;
    }
#endif
}
