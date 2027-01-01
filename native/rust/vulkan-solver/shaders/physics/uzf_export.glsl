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

void main() {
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
