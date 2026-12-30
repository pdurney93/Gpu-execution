// SPDX-License-Identifier: AGPL-3.0-only
//! Four uniform interior correctors on FloodWarp's unit-donor branch.
//! Copyright (C) 2026 Lincoln Agritech Ltd. Developed by Patrick Durney.
use super::contact::columns;
use super::*;
use std::arch::x86_64::*;

type V=__m256d;

#[inline(always)]
unsafe fn faces<const AXIS: usize,const SIDE: usize>(src:&[[Face;2]])->[V;4] {
    let mut rows=[_mm256_setzero_pd();4];
    for j in 0..4 {
        let f=&src[j][AXIS];
        rows[j]=_mm256_setr_pd(f.flux[0],f.flux[1],f.flux[2],f.pressure[SIDE]);
    }
    let mut q=columns(rows);
    q[AXIS+1]=_mm256_sub_pd(q[AXIS+1],q[3]);
    q
}

#[inline(always)]
unsafe fn axis<const AXIS:usize>(ctx:&Update,k:usize,q:&mut [V;4],size:f64)->(V,V) {
    let d=ctx.grid.width(AXIS);
    let lo=faces::<AXIS,1>(&ctx.faces[k..]);
    let hi=faces::<AXIS,0>(&ctx.faces[k+d..]);
    let dt_dx=_mm256_set1_pd(ctx.trial.dt/size);
    for i in 0..3 {
        q[i]=_mm256_add_pd(q[i],_mm256_mul_pd(dt_dx,_mm256_sub_pd(lo[i],hi[i])));
    }
    let zero=_mm256_setzero_pd();
    let drain=_mm256_sub_pd(_mm256_max_pd(hi[0],zero),_mm256_min_pd(lo[0],zero));
    (lo[0],_mm256_div_pd(drain,_mm256_set1_pd(size)))
}

#[inline(always)]
unsafe fn four(ctx:&Update,k:usize,out:&mut [Water],b:&mut Block,capacity:&mut Capacity) {
    let zero=_mm256_setzero_pd();
    let mut rows=[zero;4];
    for j in 0..4 {
        let f=ctx.first[k+j].q;
        rows[j]=_mm256_setr_pd(f[0],f[1],f[2],0.);
    }
    let mut q=columns(rows);
    let h=q[0];
    let dt=ctx.trial.dt;
    let [dx,dy]=ctx.grid.geo[k].size;
    let (fx,x)=axis::<0>(ctx,k,&mut q,dx);
    let (fy,y)=axis::<1>(ctx,k,&mut q,dy);
    let loss=_mm256_mul_pd(_mm256_set1_pd(dt),_mm256_add_pd(x,y));
    let limited=_mm256_and_pd(_mm256_cmp_pd::<_CMP_NEQ_OQ>(h,zero),_mm256_cmp_pd::<_CMP_GE_OQ>(loss,h));
    if _mm256_movemask_pd(limited)!=0 {
        b.limited=true;
        return;
    }
    for j in 0..4 {
        let t=&ctx.mid[k+j];
        rows[j]=_mm256_setr_pd(t.mid[0],t.slopes[0][0],t.slopes[1][0],0.);
    }
    let trace=columns(rows);
    for (m,size) in [(1,dx),(2,dy)] {
        let factor=_mm256_set1_pd(dt/size*ctx.grid.gravity);
        let slope=_mm256_mul_pd(_mm256_mul_pd(factor,trace[0]),trace[m]);
        q[m]=_mm256_sub_pd(q[m],slope);
    }
    let state=columns(q);
    let mut xrate=[0.;4];
    let mut yrate=[0.;4];
    _mm256_storeu_pd(xrate.as_mut_ptr(),fx);
    _mm256_storeu_pd(yrate.as_mut_ptr(),fy);
    for (j,w) in out.iter_mut().enumerate() {
        let mut row=[0.;4];
        _mm256_storeu_pd(row.as_mut_ptr(),state[j]);
        *w=ctx.state.water[k+j];
        w.flux=[xrate[j],yrate[j]];
        w.volume[0]+=dt*dy*xrate[j];
        w.volume[1]+=dt*dx*yrate[j];
        // Leave the branchy loss law in cell order so adjacent cells can
        // reuse the scalar exponential capacity and the same powf policy.
        finish(ctx,k+j,[row[0],row[1],row[2]],w,b,capacity);
    }
}

#[target_feature(enable="avx2")]
pub(super) unsafe fn propose(ctx:&Update,start:usize,out:&mut [Water],b:&mut Block) {
    b.pending_wet=false;
    let mut capacity=Capacity::default();
    for (j,group) in out.chunks_exact_mut(4).enumerate() {
        four(ctx,start+4*j,group,b,&mut capacity);
        if b.limited {return;}
    }
}

#[test]
fn positive_and_draining_proposals_match_the_scalar_update() {
    if !std::is_x86_feature_detected!("avx2") { return; }
    let mut grid=super::contact::fixture();
    let n=grid.geo.len();
    let start=grid.stride+2;
    let mut first=vec![First::default();n];
    let mut mid=vec![Trace::default();n];
    let mut faces=vec![[Face::default();2];n];
    let mut controls=vec![Control::default();n];
    let mut water=vec![Water::default();n];
    for k in 0..n {
        let x=k as f64;
        let h=0.31+0.3*(x*0.17).sin();
        first[k].q=[h, 0.03*h, -0.07*h];
        first[k].taken=0.00002;
        mid[k].mid=first[k].q;
        mid[k].slopes[0][0]=0.002*x.sin();
        mid[k].slopes[1][0]=0.003*x.cos();
        water[k].q=first[k].q;
        water[k].volume=[0.31*x, -0.2];
        water[k].peak=h*1.01;
        controls[k]=Control { n:0.032, mult:1., f0:0.00002,fd:0.001,cond:0.00001,..Control::default() };
        for axis in 0..2 {
            let t=x+axis as f64;
            faces[k][axis]=Face {
                flux:[0.01*t.sin(),0.03,-0.04],
                pressure:[0.15+0.01*t.cos(),0.16],
            };
        }
    }
    let state=State {
        records: Default::default(),water,hazard: Vec::new(), controls:controls.into(),
        bed: Default::default(),curves:Default::default(),initial:0.,time:0.,steps:0,next:0.,
    };
    let trial=Trial {dt:0.137,rain:[0.003,0.001], ..Trial::default()};
    for mixed in [false,true] {
        grid.mixed=mixed;
        for drain in [false,true] {
            let old=faces[start+16][0].flux[0];
            if drain {faces[start+16][0].flux[0]=100.;}
            let ctx=Update { grid:&grid,state:&state,first:&first,mid:&mid,faces:&faces,donor:&[],trial };
            let mut scalar=[Water::default();BLOCK];
            let mut vector=scalar;
            let mut a=Block::default();
            let mut b=Block::default();
            correct::<true,false,true>(&ctx,start,&mut scalar,&mut a);
            unsafe {propose(&ctx,start,&mut vector,&mut b);}
            assert_eq!(a.limited,drain);
            assert_eq!(b.limited,drain);
            if !drain {
                assert!(!a.invalid && !b.invalid && a.pending_wet && b.pending_wet);
                for (lhs,rhs) in scalar.iter().zip(vector) {
                    assert_eq!(lhs.q,rhs.q);
                    assert_eq!(lhs.volume,rhs.volume);
                    assert_eq!(lhs.flux,rhs.flux);
                    assert_eq!([lhs.peak,lhs.added,lhs.soil],[rhs.peak,rhs.added,rhs.soil]);
                }
            }
            faces[start+16][0].flux[0]=old;
        }
    }
}
