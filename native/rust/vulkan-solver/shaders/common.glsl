// SPDX-License-Identifier: AGPL-3.0-only
// All offsets are in elements. Keep the 128-byte layout in sync with model.rs.
layout(push_constant) uniform Config {
    int n, red, adj, weight, diag, inv, anchor, b;
    int x, parent, kids, nc, xc, bc, ac, wc;
    int dis, colour, head, h0, src, scale, rhs, delta;
    int w, part, col, row, pass, restart, offset, option;
} p;
#if defined(SW_GR_PCG) || defined(WAVE_ROUTE)
// Both tiled routing and PCG read directions from other invocations in the same dispatch.
// memoryBarrierBuffer and barrier order coherent storage accesses.
layout(std430, binding=0) coherent buffer Doubles { double d[]; };
#else
layout(std430, binding=0) buffer Doubles { double d[]; };
#endif
layout(std430, binding=1) readonly buffer Indices { int indices[]; };
#ifdef GROUNDING
// Before Arnoldi starts the V buffer is dead and can hold 2*n uints.
layout(std430, binding=2) buffer Connectivity { uint root[]; };
#else
layout(std430, binding=2) buffer Basis { double v[]; };
#endif
#if Z_WIDTH == 32
layout(std430, binding=3) buffer Preconditioned { float z[]; };
#else
layout(std430, binding=3) buffer Preconditioned { double z[]; };
#endif
layout(std430, binding=4) buffer State { double s[]; };
layout(std430, binding=5) buffer Control { uint control[]; };
#if HEAD_PAIR
#if DIRECTED
#define LOW_HEAD p.h0
#else
#define LOW_HEAD (p.head-5*p.n)
#define LOW_PREVIOUS (p.head-6*p.n)
#define LOW_SEED (p.head-7*p.n)
#endif
#endif
#define id int(gl_GlobalInvocationID.x)
#define lane int(gl_LocalInvocationID.x)
#define group int(gl_WorkGroupID.x)
#define blocks ((p.n+255)/256)
#define beta s[1]
#define target s[2]
#define estimate s[3]
#define product s[4]
#define columns s[5]
#define stopped s[6]
#define iterations s[7]
#define norm s[8]
#define alpha s[16]
#define maxDelta s[17]
#define cs(i) s[32+(i)]
#define sn(i) s[96+(i)]
#define g(i) s[160+(i)]
#define y(i) s[226+(i)]
#define H(r,c) s[300+65*(c)+(r)]
const double tiny=2.2250738585072014e-308LF;
bool finite64(double x) {return !isnan(x) && !isinf(x);}
int link(int t,int k) {
    // Directed planes omit links 2 and 5. Keep the same logical
    // direction identifiers as the complete DIS operator.
#if DIRECTED
    if(k==2 || k==5) return -1;
    if(k>=3) k--;
#endif
    return indices[p.adj+k*p.n+t];
}
double weight(int t,int k) {return d[p.weight+k*p.n+t];}

// Only preconditioner stores round down. The Jacobian and the final
// correction must consume identical promoted Z entries.
void storeZ(int pos,double value) {
#if Z_WIDTH == 32
    float rounded=float(value);
    if(isinf(rounded) || isnan(rounded)) atomicOr(control[0],16u);
    z[pos]=rounded;
#else
    z[pos]=value;
#endif
}
