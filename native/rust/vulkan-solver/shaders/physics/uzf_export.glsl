// SPDX-License-Identifier: AGPL-3.0-only
// After the complete trajectory has passed its physical checks, the older
// of the two rolling trial planes is dead. Use its front for the exported
// waves and its tail for offsets, leaving the committed seed untouched.
shared int offsets[256];

int prefixSum(int n) {
    offsets[lane]=n;
    barrier();
    for(int step=1;step<256;step*=2) {
        int add=lane>=step?offsets[lane-step]:0;
        barrier();
        offsets[lane]+=add;
        barrier();
    }
    return offsets[lane];
}

int width(int i) {
    // The host checks the count in the already requested exchange rows.
    // The two sentinels are part of the checkpoint format.
    return 4*(int(d[p.col+20*i])+2);
}

// Equal live counts let us skip the scan. Preserve a full, contiguous
// export for a device rebind. Encode a separate copy in unused tail
// space only if it is smaller and cannot overlap the offsets.
shared uint varyingBits;

void uniformWaves() {
    int w=width(0);
    int templateStart=p.src;
    int total=p.n*w;
    if(p.option==3) {
        if(lane==0) varyingBits=0u;
        barrier();
        uint bits=0u;
        if(id<p.n) {
            for(int j=0;j<w;j++) {
                double value=d[p.src+id*p.red+j];
                d[p.offset+id*w+j]=value;
                if(any(notEqual(unpackDouble2x32(value),unpackDouble2x32(d[templateStart+j]))))
                    bits|=1u<<j;
            }
        }
        atomicOr(varyingBits,bits);
        barrier();
        if(lane==0) d[p.part+group]=double(varyingBits);
    } else if(p.option==4) {
        if(lane==0) varyingBits=0u;
        barrier();
        uint bits=0u;
        for(int i=lane;i<blocks;i+=256)
            bits|=uint(d[p.part+i]);
        atomicOr(varyingBits,bits);
        memoryBarrierBuffer();
        barrier();
        if(lane==0) {
            // The command copies this private report to the usual
            // staging slot. Leave the Newton report untouched.
            d[p.part]=0.;
            d[p.part+1]=double(varyingBits);
        }
    } else if(id<p.n) {
        uint mask=uint(d[p.part+1]);
        int fields=bitCount(mask);
        int packedStart=p.offset+total;
        int size=1+w+p.n*fields;
        if(size>=total || size>p.part-packedStart) return;
        if(id==0) d[packedStart]=double(mask);
        if(id<w) d[packedStart+1+id]=d[templateStart+id];
        int outIndex=packedStart+1+w+id*fields;
        while(mask!=0u) {
            int j=findLSB(mask);
            d[outIndex++]=d[p.src+id*p.red+j];
            mask&=mask-1u;
        }
    }
}

void main() {
    if(p.option>=3) {
        uniformWaves();
        return;
    }
    int totals=p.part+p.n;
    if(p.option==0) {
        int size=id<p.n?width(id):0;
        int end=prefixSum(size);
        if(id<p.n) d[p.part+id]=double(end-size);
        if(lane==255) d[totals+group]=double(end);
    } else if(p.option==1) {
        // One workgroup scans tile totals in order. The carry only
        // changes after every lane has loaded the previous block sum.
        int carry=0;
        for(int first=0;first<blocks;first+=256) {
            int k=first+lane;
            int size=k<blocks?int(d[totals+k]):0;
            int end=prefixSum(size);
            if(k<blocks) d[totals+k]=double(carry+end-size);
            carry+=offsets[255];
            barrier();
        }
    } else {
        // Eight lanes cooperate on each row. Grid stride keeps even a
        // very wide regional layer within the original dispatch extent.
        for(int i=id/8;i<p.n;i+=int(gl_NumWorkGroups.x)*32) {
            int dst=p.offset+int(d[totals+i/256])+int(d[p.part+i]);
            int count=width(i);
            for(int j=id%8;j<count;j+=8)
                d[dst+j]=d[p.src+i*p.red+j];
        }
    }
}
