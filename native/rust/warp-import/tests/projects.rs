// SPDX-License-Identifier: AGPL-3.0-only
//! Differential test with trusted user-supplied Python modules. The
//! synthetic host here contains no model kernel or reference implementation.
use std::{env, fs, path::PathBuf, process::Command};

const MODEL_INPUTS: &str = r#"
import os, sys, json
import numpy as np, warp as wp
from shanz.coupling.local_inertial_lead_in import collect_sources
from richardswarp.parflow.kernels import temporal_increment
from richardswarp.local_exchange import _mix
from floodwarp.local_inertial_kernels import set_scaled_rainfall_kernel, predict_depth_for_cfl_kernel, max_active_depth_kernel, accumulate_max_active_depth_kernel
from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import gather_vector, scatter_vector, masked_copy
dev, oracle, report = sys.argv[1:]
assert hasattr(wp, 'device_stats') == bool(report)
if report:
    wp.start_kernel_trace(dev)
shape=(7,11)
n=77
rng=np.random.default_rng(923)
def data(a,ty=wp.float64):
    return wp.array(a,dtype=ty,device=dev)
def zeros(dims=shape):
    return wp.zeros(dims,dtype=wp.float64,device=dev)
def launch(k,dims,*args):
    wp.launch(k,dim=dims,inputs=list(args),device=dev)
w=data(rng.uniform(.2,1.2,shape))
active=data(rng.integers(0,2,shape),wp.int32)
depth=data(rng.random(shape))
rain,soil,r_sum,s_sum,peak,maxcell,pred=zeros(),data(rng.random(shape)*.0001),zeros(),zeros(),zeros(1),zeros(),zeros()
launch(set_scaled_rainfall_kernel,shape,rain,w,wp.float64(1.e-4))
for _ in range(5):
    launch(predict_depth_for_cfl_kernel,shape,depth,rain,soil,rain,active,wp.float64(0.2),pred)
    launch(max_active_depth_kernel,shape,pred,active,peak)
    launch(accumulate_max_active_depth_kernel,shape,pred,active,maxcell)
    launch(collect_sources,shape,rain,soil,r_sum,s_sum)
    depth,pred=pred,depth
rain1=data(rng.random(n))
total=data(rng.random(n)+.25)
bnd=data(rng.random(n))
con=data(rng.random(n))
delta=zeros(n)
cap=data(rng.random(n))
launch(_mix,n,rain1,total,bnd,con)
launch(temporal_increment,n,con,bnd,wp.float64(1.5),wp.float64(.5),delta,cap)
ix=data(rng.permutation(n)[:31],wp.int32)
packed=zeros(31)
out=zeros(n)
copy=zeros(n)
mask=data(np.arange(n)%2,wp.int32)
launch(gather_vector,31,delta,packed,ix)
launch(scatter_vector,31,packed,out,ix)
launch(masked_copy,n,out,mask,copy,wp.float64(-.125))
output=dict(rain=rain.numpy().copy(),soil=s_sum.numpy().copy(),sum=r_sum.numpy().copy(),depth=depth.numpy().copy(),peak=peak.numpy().copy(),maxcell=maxcell.numpy().copy(),mixture=con.numpy().copy(),delta=delta.numpy().copy(),cap=cap.numpy().copy(),packed=packed.numpy().copy(),out=out.numpy().copy(),copy=copy.numpy().copy())

from DARCY_WARP_PACKAGE.solvers.npf662_fgmres import masked_axpy,accumulate_correction,RestartState
for kind in (wp.float32, wp.float64):
    for length in (0, n):
        key=str(kind.__name__)+str(length)
        state=RestartState()
        state.columns=data([4],wp.int32)
        state.weights=data(np.array([2.,-.5,1.25,.125]))
        basis=data(rng.standard_normal((4,n)),kind)
        m=data(rng.integers(0,2,length),wp.int32)
        coeff=data(rng.normal(size=n),kind)
        y=data(rng.standard_normal(n))
        launch(masked_axpy,n,y,coeff,m,wp.float64(.03125))
        output["axpy"+key]=y.numpy().copy()
        launch(accumulate_correction,n,y,basis,m,state)
        output["correct"+key]=y.numpy().copy()
from richardswarp.fv3d import nmpfa_krylov as kry
from shanz.coupling.multiresolution.device_supply import RoutedSupply,relax_exchange
from floodwarp.local_inertial_kernels import apply_limiter_qx_kernel,apply_limiter_qy_kernel,store_cfl_timestep_control_kernel
group=kry.NmpfaKrylovData()
for name in ["candidate","x","rhs","solution","residual","equilibrated_residual","physical_direction","w"]:
    setattr(group,name,zeros(n))
group.normalization=data([0.,1.3,.75])
group.cycle=data([0.,2.,-.5])
diag=data(rng.uniform(.2,2.4,n))
launch(kry.initialize,n,group,delta,1)
launch(kry.equilibrate_rhs,n,group,diag,1)
launch(kry.physical_direction,n,group,diag,bnd)
launch(kry.equilibrate_product,n,group,diag,con)
launch(kry.recover_candidate,n,group,diag,group.equilibrated_residual)
launch(kry.true_residual,n,group,group.w)
for name in ["candidate","rhs","solution","residual","equilibrated_residual","physical_direction","w"]:
    output[name]=getattr(group,name).numpy().copy()
supply=RoutedSupply()
supply.stage=group.solution
supply.previous_stage=zeros(n)
proposal=zeros(n)
for _ in range(6):
    launch(relax_exchange,n,supply,con,bnd,wp.float64(.375),proposal)
output["stage"]=supply.previous_stage.numpy().copy()
output["exchange"]=proposal.numpy().copy()
lim=data(rng.uniform(0,1,shape))
free=data(rng.uniform(0,1,shape))
for label,dims,method in [("qx",(7,12),apply_limiter_qx_kernel),("qy",(8,11),apply_limiter_qy_kernel)]:
    flux=data(rng.normal(size=dims))
    btype=data(rng.integers(0,4,dims),wp.int32)
    launch(method,dims,flux,lim,free,btype)
    output[label]=flux.numpy().copy()
control=data([0.,6.])
launch(store_cfl_timestep_control_kernel,1,peak,control)
output["control"]=control.numpy().copy()
from DARCY_WARP_PACKAGE.solvers import npf662_kernels as npf
H = rng.uniform(-.1,1.1,n)
H[:8]=[0.,1.e-8,1.e-6,.2,.999999,.99999999,1.,1.25]
head = data(H)
prev = data(rng.uniform(-.1,1.2,n))
bottom = zeros(n)
thickness = data(np.ones(n))
types=data(np.arange(n)%4,wp.int32)
free_rows=data((np.arange(n)%7!=0).astype(np.int32),wp.int32)
ss,sy=data(rng.uniform(0.,1.e-4,n)),data(rng.uniform(0.,.4,n))
adj=np.full((n,3),-1,dtype=np.int32)
for j,step in enumerate([1,11,33]):
    adj[:-step,j]=np.arange(step,n)
right=data(adj,wp.int32)
c0=data(rng.uniform(-.1,2.,(n,3)))
dr0=zeros((n,3))
launch(npf.confined_right_derivative,n,c0,dr0)
output["reference_derivative"]=dr0.numpy().copy()
for count in (0,29):
    rows=data(rng.permutation(n)[:count],wp.int32)
    shape2=(n,3)
    dense=zeros(shape2)
    flux,cond,dl,dr=zeros(shape2),zeros(shape2),zeros(shape2),zeros(shape2)
    rate,tangent=zeros(n),zeros(n)
    launch(npf.confined_fluxes,count or n,head,right,c0,dense,rows)
    launch(npf.physical_faces,count or n,head,bottom,types,right,c0,flux,cond,dl,dr,thickness,1,rows)
    launch(npf.storage_terms,count or n,head,prev,bottom,thickness,types,ss,sy,free_rows,rate,tangent,wp.float64(.125),rows)
    for key,field in [("saturated",dense),("flux",flux),("conductance",cond),("left",dl),("right",dr),("storage",rate),("tangent",tangent)]:
        output[key+str(count)]=field.numpy().copy()
from shanz.coupling.local_inertial_lead_in import pack_cells,pack_face,unpack_water,unpack_face
fx = rng.standard_normal((7,12))
fy = rng.standard_normal((8,11))
net_x, net_y = data(fx), data(fy)
water = wp.zeros(n, dtype=wp.vec3d, device=dev)
face = wp.zeros(fx.size, dtype=wp.vec3d, device=dev)
bx = data(rng.integers(0,4,fx.size),wp.int32)
by = data(rng.integers(0,4,fy.size),wp.int32)
qin,qout,ledger = zeros(n),zeros(n),zeros(fx.size)
launch(pack_cells, shape, depth, net_x, net_y, water, data(active.numpy().ravel(),wp.int32),
    bx, by, net_x, net_y, data(np.abs(fx)),data(np.abs(fy)),qin,qout,wp.float64(.25))
launch(pack_face, fx.shape,face,net_x,net_x,ledger)
unpacked, discharge = zeros(),zeros(fx.shape)
launch(unpack_water,shape,water,unpacked)
launch(unpack_face,fx.shape,face,discharge)
np.testing.assert_array_equal(unpacked.numpy(),depth.numpy()*(active.numpy()!=0))
np.testing.assert_array_equal(discharge.numpy(),fx)
for key,value in [("water",water),("face",face),("inflow",qin),("outflow",qout),("ledger",ledger),
                  ("unpacked",unpacked),("discharge",discharge)]:
    output[key]=value.numpy().copy()
from DARCY_WARP_PACKAGE.solvers.npf662_mixed_kernels import energy_partials, energy_weight
# The reference CPU implementation uses its width-one path. The
# replacement folds eight logical lanes over the same 16-cell spans.
# Dyadic inputs separate layout and precision bugs from summation order.
span = 16
blocks = (n+span-1)//span
lanes = 8 if report else 1
for kind in (wp.float32,wp.float64):
    x = data(rng.integers(-30,31,n)/32.,kind)
    rhs = data(rng.integers(-12,13,n)/16.,kind)
    indices = np.arange(n)
    weights = []
    for valid in [indices%11<10, indices%11>0, indices<n-11, indices>=11,
                  indices<0,indices<0]:
        weights.append(data(valid*.125,kind))
    diagonal = data(np.full(n,2.),kind)
    flags = data((indices%9!=0).astype(np.int32),wp.int32)
    fixed = data((indices%13==0).astype(np.int32),wp.int32)
    a,b,scale = zeros(blocks),zeros(blocks),zeros(1)
    before=wp.device_stats(dev) if report else None
    wp.launch(energy_partials,dim=blocks*lanes,device=dev,block_dim=lanes,
        inputs=[x,rhs,*weights,diagonal,flags,fixed,a,b,11,n,span,lanes])
    wp.launch(energy_weight,dim=lanes,device=dev,block_dim=lanes,inputs=[a,b,scale,lanes])
    if report:
        after=wp.device_stats(dev)
        for metric in ("synchronizations","h2d_bytes","d2h_bytes","allocations"):
            assert before[metric]==after[metric], metric
    for key,value in [("numerator",a),("denominator",b),("alpha",scale)]:
        output[key+kind.__name__]=value.numpy().copy()
from floodwarp._transport_core.backend.warp_vector import WarpVectorOps
# A partial final chunk and a second reduction level, with all three
# supported storage and accumulation precision combinations.
nv=1031
for storage,accum in [(np.float32,np.float32),(np.float32,np.float64),(np.float64,np.float64)]:
    label=storage.__name__+accum.__name__
    ops=WarpVectorOps(device=dev,dtype=storage,reduction_dtype=accum,size=nv)
    x=data((rng.integers(-200,201,nv)/128.).astype(storage),ops.wp_dtype)
    y=data((rng.integers(-200,201,nv)/128.).astype(storage),ops.wp_dtype)
    weights=data((rng.integers(1,12,nv)/8.).astype(accum),ops.wp_reduction_dtype)
    mask=data(rng.integers(0,2,nv),wp.int32)
    a,b,c=ops.empty(),ops.empty(),ops.empty()
    ops.fill(a,-.125)
    ops.copy(x,b)
    ops.scale(b,.5)
    ops.axpy(b,1.5,a)
    ops.masked_axpy(y,-.25,mask,a)
    ops.linear_combination(a,-.25,y,.75,b)
    ops.multiply(a,b,c)
    assert ops.all_finite(c)
    bad=np.zeros(nv,dtype=storage)
    bad[-1]=np.nan
    assert not ops.all_finite(data(bad,ops.wp_dtype))
    output[label+"product"]=c.numpy().copy()
    output[label+"dot"]=ops.dot_device(c,y,weights,mask).numpy().copy()
    output[label+"norm"]=ops.norm_device(x,weights,mask).numpy().copy()
    if report:
        with wp.ScopedCapture(device=dev) as replay:
            scalar=ops.dot_device(c,y,weights,mask)
        before=wp.device_stats(dev)
        for iteration in range(5):
            wp.capture_launch(replay.graph)
        after=wp.device_stats(dev)
        for metric in ("allocations","h2d_bytes","d2h_bytes","synchronizations"):
            assert before[metric]==after[metric],(metric,before,after)
        np.testing.assert_array_equal(output[label+"dot"],scalar.numpy())
from richardswarp.fv3d import nmpfa_kernels as material_ops
from DARCY_WARP_PACKAGE.solvers import npf662_relaxation as relax
from DARCY_WARP_PACKAGE.physics import sfr_parallel as route
from richardswarp.parflow.kernels import balance

pressures=np.array([-75.,-5.,-.5,-.02001,-.02,-.01999,-.001,-1.e-8,0.,.1,2.])
law=np.zeros((4,11),np.float64)
law[:,0]=[.35,.44,.48,.42]
law[:,1]=[.03,.04,.05,.1]
law[:,2]=[.5,1.,2.,4.]
law[:,3]=[1.3,1.65,2.,2.5]
law[:,4]=1.-1./law[:,3]
law[:,6]=[0.,1.e-5,3.e-6,.0001]
sp=np.tile(pressures,4)
ids=np.repeat(np.arange(4,dtype=np.int32),pressures.size)
geo=material_ops.NmpfaGeometry()
geo.law=data(law)
geo.material=data(ids,wp.int32)
geo.material_base=zeros(4)
state=material_ops.NmpfaState()
state.pressure_old=data(sp)
state.water_old=zeros(sp.size)
launch(material_ops.initialize_material_base,4,geo)
launch(material_ops.prepare_old_storage,sp.size,geo,state)
output["material_base"]=geo.material_base.numpy().copy()
output["old_storage"]=state.water_old.numpy().copy()
wet=sp>=0
np.testing.assert_allclose(output["old_storage"][wet],(law[ids,0]+law[ids,6]*sp)[wet],rtol=1.e-14,atol=1.e-15)
# Periodic incidence pairs have cancelling signed fluxes.
cells=19
face_ids=np.arange(1,3*cells+1,dtype=np.int32).reshape(cells,3)
incidence=np.concatenate((face_ids,-np.roll(face_ids,1,axis=0)),axis=1)
values=data(rng.integers(-32,33,3*cells)/16.)
resid=zeros(cells)
launch(balance,cells,data(incidence,wp.int32),values,zeros(cells),zeros(cells),wp.float64(.125),resid)
output["residual"]=resid.numpy().copy()
assert float(output["residual"].sum())==0.

head_values=np.full(cells,.375)
new_values=np.full(cells,.25)
new_values[0:3]=[-.5,1.25,.375]
boundary=np.zeros(cells)
boundary[-1]=.125
rev=data(np.ones(cells,dtype=np.int32),wp.int32)
old_step=data(np.full(cells,.125))
factor=data(np.ones(cells))
on=data(np.ones(cells,dtype=np.int32),wp.int32)
launch(relax.record_accepted_correction,cells,on,on,zeros(cells),data(np.ones(cells)),
       data(head_values),data(new_values),zeros(cells),data(boundary),old_step,factor,rev,
       wp.float64(1.e-7),wp.float64(.5),wp.float64(.125),wp.float64(.15))
step=data(np.full(cells,.25))
changed=wp.zeros(1,dtype=wp.int32,device=dev)
launch(relax.relax_oscillating_correction,cells,step,old_step,factor,rev,changed,
       wp.float64(1.e-7),wp.float64(.5),wp.float64(.15))
assert changed.numpy()[0]==1
for name,field in [("previous",old_step),("relaxed",step),("reversing",rev),("factor",factor),("changed",changed)]:
    output[name]=field.numpy().copy()
ch=route.ChannelData()
ch.dt=data([.125])
ch.upstream=data(rng.integers(0,16,cells)/16.)
inlet,trial=zeros(cells),zeros(cells)
count=wp.zeros(1,dtype=wp.int32,device=dev)
launch(route.initial_chain_inlet,cells,data([1.5]),ch,inlet)
launch(route.correct_inlets,cells,inlet,data(rng.integers(-40,32,cells)/16.),trial)
for i in range(3):
    launch(route.count_fallback,1,count)
assert count.numpy()[0]==3 and min(trial.numpy())==0.
output["initial_inlet"]=inlet.numpy().copy()
output["corrected_inlet"]=trial.numpy().copy()
output["fallback"]=count.numpy().copy()
from richardswarp.parflow import kernels as par
from DARCY_WARP_PACKAGE.physics import sfr_parallel as sfr
# Closed 4 by 3 by 2 periodic grid with signed incidence and two
# vertical orientations. Geometry includes a head offset on sloping faces.
grid=np.arange(24,dtype=np.int32).reshape(2,3,4)
nc=grid.size
nq=3*nc
pressure=np.resize(np.array([-2.,-.25,-.035,-.02,-.01,-.001,0.,.125]),nc)
old=np.roll(pressure,3)
mat=np.column_stack((np.full(nc,1.25),np.resize([1.6,2.,2.25],nc),np.full(nc,.05),np.ones(nc)))
coeff=np.column_stack((np.full(nc,.385),np.full(nc,1.e-5)))
p=data(pressure)
material=data(mat,wp.vec4d)
prop=wp.zeros(nc,dtype=wp.vec4d,device=dev)
delta,cap=zeros(nc),zeros(nc)
launch(par.cells,nc,p,data(old),material,data(coeff,wp.vec2d),data(np.full(nc,1.5)),wp.float64(.02),prop,delta,cap)
for label,field in [("constitutive",prop),("storage_delta",delta),("storage_capacity",cap)]:
    output[label]=field.numpy().copy()
assert np.isfinite(output["constitutive"]).all()
np.testing.assert_array_equal(output["constitutive"][pressure>=0],np.tile([1.,0.,1.,0.],((pressure>=0).sum(),1)))
own=np.tile(grid.ravel(),3)
adjacent=np.concatenate([np.roll(grid,-1,axis=axis).ravel() for axis in range(3)])
inc=np.empty((nc,6),dtype=np.int32)
for f in range(nq):
    axis=f//nc
    inc[own[f],axis]=f+1
    inc[adjacent[f],axis+3]=-(f+1)
geom=np.column_stack((np.ones(nq),np.full(nq,.25),np.repeat([.0625,0.,-.03125],nc)))
indices=data(inc,wp.int32)
owner,other=data(own,wp.int32),data(adjacent,wp.int32)
flux=zeros(nq)
tangent=wp.zeros(nq,dtype=wp.vec3d,device=dev)
launch(par.transfers,nq,p,prop,material,owner,other,data(np.ones(nq,dtype=np.int32),wp.int32),
       data(geom,wp.vec3d),zeros(nq),wp.float64(.02),flux,tangent)
rhs,action=zeros(nc),zeros(nc)
launch(par.balance,nc,indices,flux,delta,zeros(nc),wp.float64(.125),rhs)
launch(par.action,nc,indices,owner,other,tangent,cap,data(np.linspace(-1.,1.,nc)),wp.float64(.125),action)
for label,field in [("par_flux",flux),("par_tangent",tangent),("par_balance",rhs),("par_action",action)]:
    output[label]=field.numpy().copy()
assert abs(float((output["par_balance"]-output["storage_delta"]).sum()))<1.e-14
# Sparse stream path composition and two paths terminating at one reach.
weights=data([.25,.5,.125,.75])
updated=zeros(3)
pairs=data(np.array([[0,2],[1,0],[1,3]],dtype=np.int32),wp.vec2i)
launch(sfr.compose_weights,3,pairs,weights,updated)
out=zeros(4)
launch(sfr.upstream_sum,4,data([0,0,1,1,3],wp.int32),data([0,1,2],wp.int32),updated,weights,out)
output["path_weights"]=updated.numpy().copy()
output["path_sum"]=out.numpy().copy()
from floodwarp import full_swe_kernels as swe,fv2_kernels as second,fv1_cfl as bounds
sx,sy=7,5
ns=sx*sy
water=np.zeros((ns,3))
water[:,0]=np.resize([.25,0.,.5,.125,0.,1.,.85],ns)
water[:,1]=water[:,0]*.125
water[:,2]=water[:,0]*-.25
q=data(water,wp.vec3d)
live=data((np.arange(ns)%11!=0).astype(np.int32),wp.int32)
rain=data(np.full(ns,.0001))
mult=data(np.linspace(.5,1.5,ns))
soil=data(np.linspace(0.,.01,ns))
original_soil=soil.numpy().copy()
added=zeros(ns)
infil=data(np.full(ns,.00005))
first=data(np.full(ns,.0004))
decay=data(np.full(ns,.1))
conductivity=data(np.full(ns,.000025))
hydrograph=data([0.,1.,1.5,2.])
rates=data([.0002,.0005,.0004,.0006])
control=np.zeros(20)
control[[0,1,4,8,13,14,18,19]]=[1.125,3.,1.e6,.5,100.,1.e6,2.,1.]
ctrl=data(control)
bx,by=(sx+1)*sy,sx*(sy+1)
types_x=np.zeros(bx,dtype=np.int32)
types_x[::sx+1]=3
types_y=np.zeros(by,dtype=np.int32)
types_y[:sx]=3
launch(swe.begin_step,1,ctrl,hydrograph,rates,4)
depths=wp.zeros(ns,dtype=wp.vec2d,device=dev)
src=[q,live,rain,mult,infil,first,decay,conductivity,soil]
launch(bounds.source_depth_intervals,ns,*src,ctrl,depths)
other_ctrl=data(control.copy())
launch(swe.begin_step,1,other_ctrl,hydrograph,rates,4)
launch(bounds.reduce_trace_cfl,ns,q,live,depths,zeros(ns),data(types_x,wp.int32),data(types_y,wp.int32),
       data(np.full(bx,.3)),data(np.full(by,.5)),sx,sy,other_ctrl,wp.float64(1.),wp.float64(1.5),wp.float64(9.81),
       wp.float64(1.e-8),wp.float64(.4),0,2,wp.empty(0,dtype=wp.vec3d,device=dev))
assert 0.<other_ctrl.numpy()[2]<.375
output["trace_control"]=other_ctrl.numpy().copy()
launch(swe.cfl_reduce,ns,q,live,rain,mult,zeros(ns),data(types_x,wp.int32),data(types_y,wp.int32),
       data(np.full(bx,.3)),data(np.full(by,.5)),sx,ctrl,wp.float64(1.),wp.float64(1.5),wp.float64(9.81),
       wp.float64(1.e-8),wp.float64(.4),0,0,wp.empty(0,dtype=wp.vec3d,device=dev))
assert 0.<ctrl.numpy()[2]<.375
launch(swe.apply_sources,ns,*src,added,ctrl)
theta=zeros(ns)
fx=data(np.full((bx,3),.125),wp.vec3d)
fy=data(np.full((by,3),-.25),wp.vec3d)
launch(swe.draining,ns,q,fx,fy,theta,ctrl,sx,wp.float64(1.),wp.float64(1.5))
from floodwarp import static_fv1_kernels as leaves
wet=data(water.copy(),wp.vec3d)
record=wp.zeros(ns,dtype=wp.vec2d,device=dev)
post=wp.zeros(ns,dtype=wp.vec3d,device=dev)
launch(swe.apply_sources_recorded,ns,wet,live,rain,mult,infil,first,decay,conductivity,data(original_soil.copy()),zeros(ns),ctrl,record,post)
np.testing.assert_array_equal(post.numpy(),q.numpy())
output["rain_infiltration"]=record.numpy().copy()
output["post_source"]=post.numpy().copy()
metrics=wp.empty(0,dtype=wp.vec3d,device=dev)
for face,axis,width,label in [(fx,0,1.5,"x"),(fy,1,1.,"y")]:
    volume=zeros(face.shape[0])
    launch(swe.limit_faces,face.shape[0],face,theta,live,volume,ctrl,sx,sy,axis,wp.float64(width),metrics)
    output["limited_face_"+label]=face.numpy().copy()
    output["volume_"+label]=volume.numpy().copy()
conservative=data(water.copy(),wp.vec3d)
changes=data(np.resize([[-.25,.125,0.],[.125,.25,-.0625]],(ns,3)),wp.vec3d)
counts=data(1+np.arange(ns)%5,wp.int32)
friction=data(np.linspace(.005,.05,ns))
budget=data(ctrl.numpy().copy())
launch(leaves.update_leaves,ns,conservative,changes,counts,friction,budget,wp.float64(1.5),wp.float64(9.81),wp.float64(1.e-8))
assert min(conservative.numpy()[:,0])==0. and budget.numpy()[7]>0.
output["fv1_leaves"]=conservative.numpy().copy()
output["fv1_budget"]=budget.numpy().copy()
launch(second.directional_bound,1,ctrl,wp.float64(.5))
launch(second.validate_trial,1,ctrl,wp.float64(.00001))
for label,field in [("source_depths",depths),("source_soil",soil),("source_water",q),("source_rain",added),
                    ("drain_factor",theta),("time_control",ctrl)]:
    output[label]=field.numpy().copy()
net_change=q.numpy()[:,0]-water[:,0]+soil.numpy()-original_soil-added.numpy()
assert max(abs(net_change))<1.e-14 and min(q.numpy()[:,0])>=0.
# Keep a 64-bit counter above the range of either 32-bit integer type.
initial_hist=np.full(64,2**34,dtype=np.int64)
hist=data(initial_hist.copy(),wp.int64)
condition=wp.zeros(1,dtype=wp.int32,device=dev)
launch(swe.finish_step,1,ctrl,condition,hist,wp.float64(1.e-8))
assert int((hist.numpy()-initial_hist).sum())==1
output["first_step"]=ctrl.numpy().copy()
output["first_hist"]=hist.numpy().copy()
output["first_condition"]=condition.numpy().copy()
for name,step_size in [("accept",.125),("reject",.375)]:
    trial=control.copy()
    trial[2]=step_size
    trial[17]=.25
    forecast=data([step_size])
    proposed=data(trial.copy())
    launch(second.predictor,1,proposed,forecast)
    output["prediction"+name]=proposed.numpy().copy()
    proposed=data(trial.copy())
    launch(second.finish,1,proposed,forecast,condition,hist,1)
    output["trial"+name]=proposed.numpy().copy()
    output["next"+name]=forecast.numpy().copy()
    output["cond"+name]=condition.numpy().copy()
    output["hist"+name]=hist.numpy().copy()
    assert int((hist.numpy()-initial_hist).sum())==2
    assert proposed.numpy()[0]==trial[0]+(step_size if name=="accept" else 0.)
for label,t in [("interior",1.125),("invalid",2.125)]:
    state=control.copy()
    state[0]=t
    tick=data(state)
    sample_x=zeros(2)
    sample_y=zeros(2)
    scale=wp.zeros(1,dtype=wp.vec2d,device=dev)
    queue=data([234],wp.int32)
    previous=data([.25])
    levels=data([.5,.25,.1,.0])
    launch(second.begin_hancock,1,tick,hydrograph,rates,previous,hydrograph,levels,sample_x,
           data([.0,1.25,1.375,2.]),levels,sample_y,scale,queue,wp.float64(1.),wp.float64(1.5))
    assert queue.numpy()[0]==0
    assert (tick.numpy()[7]>0.)==(label=="invalid")
    for kind,field in [("clock",tick),("scale",scale),("x",sample_x),("y",sample_y)]:
        output["hancock_"+kind+label]=field.numpy().copy()
    launch(second.forcing_time,1,hydrograph,levels,sample_x,tick,1)
    output["sample_"+label]=sample_x.numpy().copy()
    output["sample_state_"+label]=tick.numpy().copy()
# Recession after the last forcing node must not keep adding rain.
control[0]=2.125
late=data(control)
launch(swe.begin_step,1,late,hydrograph,rates,4)
assert late.numpy()[9]==0.
output["recession"]=late.numpy().copy()
# Mixed wet/dry traces, inactive neighbours, open, wall and stage boundaries.
raster=data((np.arange(ns)%5)*.015625)
fluid=data(water.copy(),wp.vec3d)
tags=types_x.copy()
tags[sx::sx+1]=2
for mode in [-1,0,1,2,3,4,5]:
    switches=np.zeros(20)
    switches[15]=1.
    switches[2]=.03125
    count=data(switches)
    for axis,tags1 in [(0,tags),(1,types_y)]:
        nface=len(tags1)
        flux=data(np.full((nface,3),-7.),wp.vec3d)
        press=data(np.full((nface,2),-8.),wp.vec2d)
        launch(swe.faces,nface,fluid,raster,live,data(tags1,wp.int32),data(np.full(nface,.625)),flux,press,
               sx,sy,axis,wp.float64(9.81),wp.float64(1.e-8),0,count,mode,mode%2,metrics)
        suffix=str(mode)+"_"+str(axis)
        output["fv1_flux"+suffix]=flux.numpy().copy()
        output["fv1_pressure"+suffix]=press.numpy().copy()
    assert (count.numpy()[16]>0.)==(mode>=4)
    output["fv1_counters"+str(mode)]=count.numpy().copy()
# A full sequence with device clock, sources, Riemann fluxes, positivity
# limiting, momentum update and accepted-step bookkeeping.
run_state=control.copy()
run_state[0]=1.125
run=data(run_state)
start_water=water.copy()
flow=data(start_water.copy(),wp.vec3d)
arrival=zeros(ns)
leaving=zeros(ns)
highest=zeros(ns)
writable_soil=data(original_soil.copy())
added_rain=zeros(ns)
cells=data(np.tile([1.,1.,1.],(sx+sy,1)),wp.vec3d)
facex=data(tags,wp.int32)
facey=data(types_y,wp.int32)
stagesx=data(np.full(bx,.625))
stagesy=data(np.full(by,.625))
dt_hist=wp.zeros(64,dtype=wp.int64,device=dev)
for step in range(3):
    launch(swe.begin_step,1,run,hydrograph,rates,4)
    launch(swe.cfl_reduce,ns,flow,live,rain,mult,raster,facex,facey,stagesx,stagesy,sx,run,
           wp.float64(1.),wp.float64(1.),wp.float64(9.81),wp.float64(1.e-8),wp.float64(.4),0,0,cells)
    launch(swe.apply_sources,ns,flow,live,rain,mult,infil,first,decay,conductivity,writable_soil,added_rain,run)
    pressures=[]
    for axis,f,binfo,stages in [(0,fx,facex,stagesx),(1,fy,facey,stagesy)]:
        p=wp.zeros(f.shape[0],dtype=wp.vec2d,device=dev)
        pressures.append(p)
        launch(swe.faces,f.shape[0],flow,raster,live,binfo,stages,f,p,
               sx,sy,axis,wp.float64(9.81),wp.float64(1.e-8),0,run,0,0,cells)
    launch(swe.grid_draining,ns,flow,fx,fy,theta,run,sx,wp.float64(1.),wp.float64(1.),cells)
    for axis,f in [(0,fx),(1,fy)]:
        launch(swe.limit_faces,f.shape[0],f,theta,live,zeros(f.shape[0]),run,sx,sy,axis,wp.float64(1.),cells)
    launch(swe.update,ns,flow,fx,fy,*pressures,live,friction,highest,arrival,leaving,run,
           sx,sy,wp.float64(1.),wp.float64(1.),wp.float64(9.81),wp.float64(1.e-8),0,cells)
    launch(swe.finish_step,1,run,condition,dt_hist,wp.float64(1.e-8))
    assert run.numpy()[7]==0. and min(flow.numpy()[:,0])>=0.
    balance=flow.numpy()[:,0]-start_water[:,0]+writable_soil.numpy()-original_soil-added_rain.numpy()+leaving.numpy()-arrival.numpy()
    assert abs(float(balance.sum()))<1.e-14
    output["fv1_conserved"+str(step)]=flow.numpy().copy()
for label,field in [("highest",highest),("inflow",arrival),("outflow",leaving),("step_clock",run),("step_hist",dt_hist)]:
    output["fv1_"+label]=field.numpy().copy()
assert int(dt_hist.numpy().sum())==3
from shanz.coupling import well_sources as wells
from shanz.coupling.multiresolution import device_supply as routing
from richardswarp.fv3d import nmpfa_kernels as geom
grid=geom.NmpfaGeometry()
grid.columns=5
grid.layers=3
grid.dx=wp.float64(2.)
grid.dy=wp.float64(3.)
grid.widths=wp.empty(0,dtype=wp.vec2d,device=dev)
grid.depths=data([0.,.75,1.5,3.])
grid.column_fraction=data([.5,1.,.25,.75,1.])
materials=np.zeros((2,7))
materials[:,6]=[.001,.0002]
grid.law=data(materials)
grid.material=data(np.arange(15)%2,wp.int32)
p=data(np.arange(15)/2.)
select=data([13,1,7,3],wp.int32)
levels=data([1.,1.,1.,1.])
capacity=zeros(4)
initial=zeros(4)
launch(wells._screen_supply,4,grid,p,select,levels,capacity,initial)
assert capacity.numpy()[1]==0. and capacity.numpy()[0]>0.
sink=data(np.full(15,-.0002))
launch(wells._add_sinks,4,grid,select,capacity,sink)
minimum=data(np.full(4,4.))
launch(wells._track_pressure,4,p,select,minimum)
output["screen_capacity"]=capacity.numpy().copy()
output["screen_pressure"]=initial.numpy().copy()
output["minimum_pressure"]=minimum.numpy().copy()
output["well_sinks"]=sink.numpy().copy()
if report:
    snapshot=sink.numpy().copy()
    try:
        launch(wells._add_sinks,4,grid,data([13,1,7,1],wp.int32),capacity,sink)
    except ValueError as error:
        assert "conflicting" in str(error)
    else:
        raise AssertionError("duplicate screens must not race")
    np.testing.assert_array_equal(snapshot,sink.numpy())
routed=routing.RoutedSupply()
routed.previous_stage=zeros(5)
old_q=data(np.arange(15).reshape(5,3)/8.,wp.vec3d)
ceiling=zeros(5)
exchange=zeros(5)
launch(routing.begin_supply,5,old_q,routed,ceiling,data(np.arange(5)/8.),wp.float64(.125),exchange)
assert np.all(np.isposinf(ceiling.numpy()))
output["entry_depth"]=routed.previous_stage.numpy().copy()
output["supply_start"]=exchange.numpy().copy()
from shanz.coupling.multiresolution import device_supply as routing
pool=routing.ContactPoolGeometry()
pool.owner=data([1,2,0,3,3,1,0],wp.int32)
pool.ground=data([1.,.5,.5,.75,.25,.125,1.5])
pool.center=data([.125,.25,.125,0.])
pool.conductance=data([.5,.02,.25,.0625,2.,1.,.005])
pool.relative=data([1.,.75,.5,.5,.25,1.,.125])
pool.enabled=data([1,1,1,1,1,0,1],wp.uint8)
pool.top_half=wp.float64(.25)
pool.datum=wp.float64(.25)
off=np.array([0,2,3,6,7],dtype=np.int32)
perm=np.array([1,5,2,6,4,0,3],dtype=np.int32)
partition=np.zeros(7)
partition[perm]=[.25,.75,1.,.125,.75,.125,1.]
entry=data([[.5,0.,0.],[.25,.25,0.],[.5,0.,0.],[.375,0.,0.]],wp.vec3d)
final_q=data([[.375,.5,0.],[.25,0.,0.],[.0,0.,0.],[.25,0.,0.]],wp.vec3d)
for shared in [0,1]:
    allocation=routing.RoutedSupply()
    allocation.stage=zeros(4)
    allocation.limited=wp.zeros(4,dtype=wp.int32,device=dev)
    allocation.available=zeros(4)
    volumes=zeros(7)
    heads=zeros(7)
    failure=wp.zeros(1,dtype=wp.int32,device=dev)
    uptake=zeros(4)
    capacity=zeros(7)
    inputs=[entry,final_q,zeros(4),data([.125,0.,.0625,.125]),data([1.,0.,.25,.625]),
            data([.03125,0.,0.,.125]),data([.5,0.,.125,.125]),wp.float64(2.),wp.float64(.00001),
            wp.float64(1.e-10),1,data(off,wp.int32),data(perm,wp.int32),data(partition),allocation,
            data(np.full(4,5.)),uptake,heads,volumes,failure,shared,pool,data([.25,0.,.25,.75]),wp.float64(1.),capacity]
    launch(routing.routed_contact_supply,4,*inputs)
    assert failure.numpy()[0]==0
    np.testing.assert_allclose(np.add.reduceat(volumes.numpy()[perm],off[:-1]),allocation.available.numpy(),
                               atol=1.e-15,rtol=1.e-14)
    for label,field in [("volumes",volumes),("head",heads),("surface_in",uptake),("limited",allocation.limited),
                        ("stage",allocation.stage),("available",allocation.available),("capacity",capacity)]:
        output["supply_"+label+str(shared)]=field.numpy().copy()
    if report and shared:
        for pos,bad in [(11,[0,2,1,6,7]),(11,[0,2,3,6,8]),(12,[1,5,2,6,4,0,5]),(12,[1,5,2,6,4,0,7])]:
            invalid=list(inputs)
            invalid[pos]=data(bad,wp.int32)
            targets=(allocation.stage,allocation.limited,allocation.available,uptake,heads,volumes,failure,capacity)
            snapshots=[item.numpy().copy() for item in targets]
            before=wp.device_stats(dev)
            try:
                launch(routing.routed_contact_supply,4,*invalid)
            except ValueError:
                after=wp.device_stats(dev)
                assert after["dispatches"]-before["dispatches"]==after["validation_dispatches"]-before["validation_dispatches"]
                for item,expected in zip(targets,snapshots):
                    np.testing.assert_array_equal(item.numpy().copy(),expected)
            else:
                raise AssertionError("invalid contact partition accepted")
from floodwarp import fv2_kernels as recon
def fv2_reconstruction():
    nx,ny=9,7
    n=nx*ny
    j,i=np.indices((ny,nx))
    h=(0.5+i/16.+j/32.).ravel()
    h[::11]=0
    q=data(np.column_stack((h,h*i.ravel()/32.,-h*j.ravel()/64.)),wp.vec3d)
    bed=data((i*.012+j*.002).ravel())
    active=data((np.arange(n)%13!=1).astype(np.int32),wp.int32)
    flags=data(np.arange(n)%4,wp.int32)
    tx=data(np.full((nx+1)*ny,2),wp.int32)
    ty=data(np.full(nx*(ny+1),2),wp.int32)
    empty=data(np.empty(0,dtype=np.int32),wp.int32)
    eps=wp.float64(1.e-8)
    inv=zeros(n)
    launch(recon.inverse_depth,n,q,inv,eps,empty)
    output["fv2_inverse"]=inv.numpy().copy()
    for scenario in range(3):
        selected=np.arange(2,n-1,2,dtype=np.int32)[::-1].copy()
        count=n if scenario==0 else len(selected)
        rows=empty if scenario==0 else data(selected,wp.int32)
        metric=np.tile([1.25,0.875,1.125],(nx+ny if scenario else 0,1))
        metrics=data(metric,wp.vec3d)
        sx,sy=[wp.zeros(n,dtype=wp.vec4d,device=dev) for _ in range(2)]
        launch(recon.slopes,count,q,inv,flags,bed,active,sx,sy,nx,ny,eps,2,tx,ty,1,int(scenario==2),metrics,rows)
        for direction,value in (("x",sx),("y",sy)):
            # CPU numpy() aliases device storage. Freeze the slopes before
            # the later predictor reuses both buffers.
            check=value.numpy().copy()
            assert np.any(check)
            if scenario:
                assert not np.any(np.delete(check,selected,axis=0))
            output[f"fv2_slope_{direction}_{scenario}"]=check
        from floodwarp import fv1_plus_kernels as midpoint
        for fused in (False,True):
            ctrl=np.zeros(20 if scenario==1 else 18)
            ctrl[2]=.02
            ctrl[17]=10.
            state=data(ctrl)
            out=wp.zeros(n,dtype=wp.vec3d,device=dev)
            inv_mid=zeros(n)
            fallback=wp.zeros(n,dtype=wp.uint8,device=dev)
            flow=[q,out,inv,inv_mid,sx,sy,active,fallback,state,
                  wp.float64(1.25),wp.float64(.875),wp.float64(9.81),eps,wp.float64(.45),int(scenario==2)]
            if fused:
                launch(midpoint.slopes_predict,count,*flow,flags,bed,nx,ny,2,tx,ty,1,metrics,rows)
            else:
                launch(midpoint.predict,count,*flow,nx,metrics,rows)
            assert np.any(out.numpy()) and np.any(inv_mid.numpy())
            if scenario==1:
                assert np.all(state.numpy()[18:]>0)
            else:
                assert 0<state.numpy()[17]<10.
            for label,field in (("midpoint",out),("reciprocal",inv_mid),("fallback",fallback),("cfl",state),("x",sx),("y",sy)):
                output[f"predict_{scenario}_{int(fused)}_{label}"]=field.numpy().copy()
        flux=data(np.column_stack((h,-.25*h,h*.5)),wp.vec3d)
        launch(recon.limit_faces,count,flux,data(np.linspace(.2,.8,n)),active,nx-1,ny,0,rows)
        output[f"limited_{scenario}"]=flux.numpy().copy()
        from floodwarp.hancock_tiles import CPU_BATCH
        ctrl=np.zeros(20 if scenario==1 else 18)
        ctrl[2]=.02
        ctrl[17]=10.
        state=data(ctrl)
        out=wp.zeros(n,dtype=wp.vec3d,device=dev)
        inv_mid=zeros(n)
        fallback=wp.zeros(n,dtype=wp.uint8,device=dev)
        threads=(count+CPU_BATCH-1)//CPU_BATCH if wp.get_device(dev).is_cpu else count
        launch(midpoint.adaptive_predict,threads,q,out,inv,inv_mid,sx,sy,active,fallback,state,
               wp.float64(1.25),wp.float64(.875),wp.float64(9.81),eps,wp.float64(.45),flags,bed,nx,ny,tx,ty,metrics,rows)
        assert np.any(out.numpy()) and np.any(inv_mid.numpy())
        for label,field in (("midpoint",out),("reciprocal",inv_mid),("fallback",fallback),("cfl",state),("x",sx),("y",sy)):
            output[f"adaptive_{scenario}_{label}"]=field.numpy().copy()
fv2_reconstruction()

def fv2_sources():
    from floodwarp import fv2_kernels as forcing
    from floodwarp.hancock_tiles import CPU_BATCH
    n=513
    i=np.arange(n)
    h=.3+.02*np.sin(i)
    h[::19]=0.
    water=np.column_stack((h,.15*h,-.2*h))
    active=data((i%17!=1).astype(np.int32),wp.int32)
    g=wp.float64(9.81)
    dry=wp.float64(1.e-6)
    for packed in (0,1):
        items=np.flatnonzero(i%4!=3)[::-1] if packed else np.empty(0)
        rows=data(items.astype(np.int32),wp.int32)
        count=rows.size or n
        threads=(count+CPU_BATCH-1)//CPU_BATCH if wp.get_device(dev).is_cpu else count
        for ranged in (0,1):
            q=data(water.copy(),wp.vec3d)
            start=wp.zeros(n,dtype=wp.vec3d,device=dev)
            inv=zeros(n)
            flags=wp.zeros(n if packed else 0,dtype=wp.int32,device=dev)
            amounts=wp.zeros(n*(packed+1),dtype=wp.vec2d,device=dev)
            initial=.002+i*1.e-7
            soil=data(initial.copy())
            fields=[active,data(np.full(n,.025)),soil,data(np.full(n,.012)),data(np.full(n,1.25)),
                    data(np.full(n,.001)),data(np.full(n,.002)),data(np.full(n,.04)),
                    data(np.full(n,.0005)),amounts]
            sums,maximum=zeros(n),zeros(n)
            a=np.zeros(18)
            a[[2,9,11,17]]=[.075,.001,.0002,.25]
            ctrl=data(a)
            prefix=[q,start,inv,flags,*fields]
            common=[ctrl,g,dry,0]
            if ranged:
                launch(forcing.begin_sources,threads,*prefix,*common,rows)
                launch(forcing.end_sources,threads,q,start,*fields,sums,maximum,*common,0,rows)
            else:
                end=wp.zeros_like(q)
                launch(forcing.split_sources,count,q,start,end,inv,flags,*fields,sums,maximum,*common,0,0,0,rows)
                wp.copy(dest=end,src=start)
                launch(forcing.split_sources,count,q,start,end,inv,flags,*fields,sums,maximum,*common,0,0,2,rows)
            assert np.any(sums.numpy()>0) and np.any(soil.numpy()>initial)
            np.testing.assert_allclose(q.numpy()[:,0]+soil.numpy()-initial,h+sums.numpy(),rtol=0.,atol=2.e-16)
            if packed:
                assert np.any(amounts.numpy()[n:,1])
                np.testing.assert_array_equal(q.numpy()[3::4],water[3::4])
            for name,field in (("start",start),("q",q),("inverse",inv),("soil",soil),("sums",sums),("max",maximum),("amounts",amounts)):
                output[f"fv2_source_{packed}_{ranged}_{name}"]=field.numpy().copy()
fv2_sources()

def advance_faces():
    from floodwarp import fv2_kernels as flux
    from floodwarp.hancock_tiles import CPU_BATCH
    rng=np.random.default_rng(14340)
    nx,ny=23,17
    n=nx*ny
    dt=.0625
    p=(n+CPU_BATCH-1)//CPU_BATCH if wp.get_device(dev).is_cpu else n
    j,i=np.indices((ny,nx))
    h=np.where((i+j)%6<3,.15,.4).ravel()
    vel=np.where(h<.2,.65,-.12)
    raw=np.column_stack((h,vel,vel*.9))
    q=data(raw.copy(),wp.vec3d)
    active=data(np.ones(n),wp.int32)
    v=wp.zeros(n,dtype=wp.int32,device=dev)
    rows=data(np.empty(0,dtype=np.int32),wp.int32)
    dx,dy=wp.float64(1.),wp.float64(1.)
    g,eps=wp.float64(9.81),wp.float64(1.e-7)
    launch(flux.mark_compressive_stencils,p,q,active,v,nx,ny,eps,g,rows)
    output["fv2_shock"]=v.numpy().copy()
    assert np.any(output["fv2_shock"]==3)
    m=(nx+1)*ny
    l=nx*(ny+1)
    metrics=wp.zeros(0,dtype=wp.vec3d,device=dev)
    slopes=[wp.zeros(n,dtype=wp.vec4d,device=dev) for _ in range(2)]
    pressures=[wp.zeros(size,dtype=wp.vec2d,device=dev) for size in (m,l)]
    ax=np.zeros((ny,nx+1,3))
    ay=np.zeros((ny+1,nx,3))
    ax[:,1:-1,:]=rng.uniform(-3.,3.,size=(ny,nx-1,3))
    ay[1:-1,:,:]=rng.uniform(-3.,3.,size=(ny-1,nx,3))
    for compact in (0,1):
        a=np.zeros(18)
        a[2]=dt
        a[17]=2.
        state=data(a)
        fs=[data(field.reshape((-1,3)).copy(),wp.vec3d) for field in (ax,ay)]
        theta=zeros(n)
        donors=wp.zeros(n,dtype=wp.vec2i,device=dev)
        count=wp.zeros(compact,dtype=wp.int32,device=dev)
        launch(flux.donor_budget,p,q,theta,*fs,state,nx,dx,dy,active,donors,count,metrics,rows)
        assert np.any(theta.numpy()<1.)
        if compact:
            assert count.numpy()[0]==np.count_nonzero(theta.numpy()<1.)
            output["fv2_donors"]=donors.numpy().copy()
            output["fv2_ndonors"]=count.numpy().copy()
        for axis,arr in enumerate(fs):
            launch(flux.limit_faces,arr.size,arr,theta,active,nx,ny,axis,rows)
        dest=wp.zeros_like(q)
        scale=data(np.full((compact,2),dt),wp.vec2d)
        launch(flux.euler,p,q,q,dest,zeros(n),v,0,active,*slopes,*fs,*pressures,state,nx,dx,dy,g,eps,scale,metrics,rows)
        result=dest.numpy().copy()
        assert state.numpy()[7]==0. and np.min(result[:,0])>=0.
        assert abs(np.sum(result[:,0])-h.sum())<5.e-14
        output[f"fv2_theta_{compact}"]=theta.numpy().copy()
        output[f"fv2_euler_{compact}"]=result
advance_faces()

from richardswarp import _heat_tvd as heat, _heat_geometry as thermal
from richardswarp._transport_core.transport import adjoint as transport

def closed_transport():
    dims=(6,3,2)
    n=int(np.prod(dims))
    cell=np.arange(n).reshape(dims)
    centre=np.array(list(np.ndindex(dims)),dtype=np.float64)
    coord=centre[:,0]
    left,right,axes=[],[],[]
    faces=np.empty((n,6),dtype=np.int32)
    neighbours=np.full((n,6),-1,dtype=np.int32)
    for axis in range(3):
        shape=list(dims)
        shape[axis]+=1
        for face in np.ndindex(tuple(shape)):
            low=list(face)
            low[axis]-=1
            l=int(cell[tuple(low)]) if low[axis]>=0 else -1
            r=int(cell[face]) if face[axis]<dims[axis] else -1
            if l>=0:
                faces[l,2*axis+1]=len(left)
                neighbours[l,2*axis+1]=r
            if r>=0:
                faces[r,2*axis]=len(left)
                neighbours[r,2*axis]=l
            left.append(l)
            right.append(r)
            axes.append(axis)
    m=len(left)
    interior=(np.array(left)>=0)&(np.array(right)>=0)
    q=np.where(interior,np.where(np.array(axes)==1,-0.03125,0.0625),0.)
    q=np.where(interior & (np.array(axes)==0) & (np.arange(m)%2==0),-0.125,q)
    g=heat._Grid()
    g.active=data(np.ones(n,dtype=np.int32),wp.int32)
    g.left,g.right=data(left,wp.int32),data(right,wp.int32)
    g.axis,g.cell_faces=data(axes,wp.int32),data(faces,wp.int32)
    g.cell_widths=data(1.+centre/16.)
    g.strongest=wp.empty(n,dtype=wp.int32,device=dev)
    flow=data(q)
    previous=data(8.+centre@np.array([1.,.25,-.5]))
    delta=data((coord%3)/128.)
    perturb=data((coord**2-5.)/64.)
    conductivity=zeros(n)
    status=wp.zeros(1,dtype=wp.int32,device=dev)
    for explicit in (0,1):
        moisture=data(.125+coord/64.)
        retention=moisture if explicit else zeros(0)
        launch(thermal._bulk,n,zeros(n) if explicit else moisture,data(np.ones(n)),retention,explicit,
               data(np.full(n,.4)),data(np.full(n,.25)),data(np.full(n,2.)),conductivity,status)
        np.testing.assert_array_equal(conductivity.numpy(),.5+coord/32.)
        assert not status.numpy()[0]
        output[f"conductivity_{explicit}"]=conductivity.numpy().copy()
    launch(heat._strongest_inflow,n,g,flow)
    output["inflow_side"]=g.strongest.numpy().copy()
    for mode in (0,1):
        g.mf6=mode
        terms=wp.empty(m,dtype=wp.vec3d,device=dev)
        defect,action,update=zeros(n),zeros(n),zeros(n)
        launch(heat._linearize,m,g,flow,wp.float64(4.),previous,delta,terms)
        launch(heat._defect,n,g,terms,zeros(n),defect)
        launch(heat._add_jacobian,n,g,terms,perturb,action)
        launch(heat._correct,n,data(np.full(n,2.)),defect,action,update)
        assert np.any(defect.numpy()) and np.any(action.numpy())
        assert abs(defect.numpy().sum())<1.e-14 and abs(action.numpy().sum())<1.e-14
        for name,field in (("terms",terms),("residual",defect),("jacobian",action),("correction",update)):
            output[f"heat_{mode}_{name}"]=field.numpy().copy()

    c=data(0.75+coord/16.)
    w=data(np.full(n,1.5))
    dm=data((coord-2.)/64.)
    dc=zeros(n)
    launch(transport._concentration,n,c,w,g.active,dm,delta,dc)
    output["delta_concentration"]=dc.numpy().copy()
    for muscl in (0,1):
        df,dr,scaled,step,blend,gradient,loss=zeros(m),zeros(n),zeros(m),zeros(n),zeros(n),zeros(n),zeros(n)
        launch(transport._flux,m,c,data(np.tile([.0625,0.,0.],(n,1))),data(np.ones((n,3))),
               g.left,g.right,g.axis,flow,zeros(m),data(np.zeros(m+1,dtype=np.int32),wp.int32),
               wp.empty(0,dtype=wp.int32,device=dev),zeros(0),data(neighbours,wp.int32),data(centre),muscl,
               dc,data(q/4.),zeros(m),zeros(0),zeros(m),df)
        z=zeros(n)
        dt=wp.float64(.25)
        launch(transport._factors,n,c,data(np.full(n,.01)),g.active,g.cell_faces,z,z,flow,dt,wp.float64(.95),
               dc,dm,z,z,df,dr)
        factor=data(np.full(n,.75))
        launch(transport._scaled,m,flow,factor,g.left,g.right,g.active,df,dr,scaled)
        launch(transport._euler,n,c,g.active,g.cell_faces,z,factor,dt,dc,dm,z,z,dr,scaled,step)
        launch(transport._blend,n,dm,step,blend)
        launch(transport._residual,n,blend,dm,factor,gradient,loss)
        assert np.any(dr.numpy()) and np.any(loss.numpy())
        assert abs(step.numpy().sum()-dm.numpy().sum())<1.e-14
        for name,field in (("flux",df),("factor",dr),("scaled",scaled),("step",step),
                           ("blend",blend),("gradient",gradient),("loss",loss)):
            output[f"solute_{muscl}_{name}"]=field.numpy().copy()
closed_transport()

def aquifer_exchange():
    from types import SimpleNamespace
    from richardswarp.fv3d.nmpfa_kernels import NmpfaGeometry, NmpfaState, NmpfaTemporal
    from shanz.coupling.aquifer_budget import AquiferBudget
    from shanz.coupling.fv1_native import collect_top_exchange
    n,k=37,4
    g=NmpfaGeometry()
    g.columns=n
    g.layers=k
    g.dx=wp.float64(1.25)
    g.dy=wp.float64(1.5)
    g.widths=wp.zeros(0,dtype=wp.vec2d,device=dev)
    g.depths=data(np.array([0.,.3,.8,1.5,2.6]))
    g.column_fraction=data(np.linspace(.12,1.,n))
    g.source=data(rng.uniform(-.3,.4,k*n))
    edges=np.full((n,4),-1,dtype=np.int32)
    edges[:,1]=np.arange(n)
    g.neighbors=data(np.where(edges==-1,0,-1),wp.int32)
    g.boundary_edge=data(edges,wp.int32)
    g.lateral_edges=n
    st=NmpfaState()
    t=NmpfaTemporal()
    t.boundary_increment=data(rng.uniform(-.6,.8,n))
    t.flux_weight=wp.float64(.25)
    t.carry_weight=wp.float64(.125)
    st.flux=data(rng.uniform(-.2,.6,(k*n,3)))
    st.boundary_flux=data(rng.uniform(-.8,.4,(2+k)*n))
    st.contact_flux=data(rng.uniform(-.2,.1,n))
    system=SimpleNamespace(geometry=g,columns=n,device=dev,state=st)
    budget=AquiferBudget(system=system,first_layer=1)
    balances=[zeros(n) for _ in range(4)]
    history=zeros((3,n))
    for row in range(3):
        t.enabled=int(row==1)
        st.temporal=t
        dt=(row+1)*.125
        launch(collect_top_exchange,n,st,wp.float64(dt),int(row==2),*balances,history,row)
        budget.begin()
        budget.observe(days=dt*2.)
        budget.restore()
        budget.observe(days=dt)
    incoming,outgoing=[a.numpy() for a in balances[:2]]
    assert np.any(incoming>0.) and np.any(outgoing>0.)
    np.testing.assert_allclose(history.numpy().sum(axis=0),outgoing-incoming,rtol=0.,atol=3.e-16)
    output.update(exchange_in=incoming,exchange_out=outgoing,exchange_segments=history.numpy().copy(),
                  aquifer_previous=budget.previous.numpy(),**budget.fields())
aquifer_exchange()

wp.synchronize_device(dev)
if not report:
    np.savez(oracle, **output)
else:
    ref = np.load(oracle)
    assert set(ref.files) == set(output)
    metrics = {}
    failures = []
    for key, y in output.items():
        diff = y - ref[key]
        norm = float(np.linalg.norm(ref[key]))
        metrics[key] = dict(max_abs=float(np.abs(diff).max()),
            rms=float(np.mean(diff**2)**.5),
            relative_l2=float(np.linalg.norm(diff))/norm if norm else None)
        try:
            np.testing.assert_allclose(y,ref[key],rtol=1e-14,atol=1e-15,err_msg=key)
        except AssertionError:
            failures.append(key)
            print("differential failure", key, y.dtype, metrics[key], flush=True)
    observed=wp.stop_kernel_trace()
    result = dict(device=dev,metrics=metrics,counters=wp.device_stats(dev))
    assert observed and wp.launch_count(dev)>=sum(row["launches"] for row in observed)
    result.update(scenario="cross_project",level="sequence",scope="field comparison after kernel sequences",validated=not failures,failed_fields=failures,trace=observed)
    with open(report,"w") as f:
        json.dump(result,f,indent=2,sort_keys=True)
    assert not failures, failures
    print(dev, len(observed), "kernel records,", len(metrics), "field comparisons passed")
"#;

fn root(name: &str) -> PathBuf {
    fs::canonicalize(env::var_os(name).expect("missing reference root"))
        .expect("invalid reference root")
}

#[test]
#[ignore = "requires trusted checkouts of all four projects and two separate Python interpreters"]
fn cross_project_sequence() {
    let dw = root("DARCYWARP_ROOT");
    let fw = root("FLOODWARP_ROOT").join("src");
    let rw = root("RICHARDSWARP_ROOT");
    let sh = root("SHANZ_ROOT");
    let mut paths = vec![fw.clone(), sh.clone(), rw.clone(), dw.clone()];
    let files = [
        fw.join("floodwarp/local_inertial_kernels.py"),
        fw.join("floodwarp/full_swe_kernels.py"),
        fw.join("floodwarp/fv1_cfl.py"),
        fw.join("floodwarp/fv2_kernels.py"),
        fw.join("floodwarp/fv1_plus_kernels.py"),
        fw.join("floodwarp/static_fv1_kernels.py"),
        fw.join("floodwarp/_transport_core/backend/warp_vector.py"),
        sh.join("shanz/coupling/local_inertial_lead_in.py"),
        sh.join("shanz/coupling/well_sources.py"),
        sh.join("shanz/coupling/fv1_native.py"),
        sh.join("shanz/coupling/aquifer_budget.py"),
        rw.join("richardswarp/parflow/kernels.py"),
        rw.join("richardswarp/local_exchange.py"),
        rw.join("richardswarp/_heat_geometry.py"),
        rw.join("richardswarp/_heat_tvd.py"),
        rw.join("richardswarp/_transport_core/transport/adjoint.py"),
        dw.join("DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py"),
        sh.join("shanz/coupling/multiresolution/device_supply.py"),
        rw.join("richardswarp/fv3d/nmpfa_krylov.py"),
        rw.join("richardswarp/fv3d/nmpfa_kernels.py"),
        dw.join("DARCY_WARP_PACKAGE/solvers/npf662_relaxation.py"),
        dw.join("DARCY_WARP_PACKAGE/physics/sfr_parallel.py"),
        dw.join("DARCY_WARP_PACKAGE/solvers/npf662_kernels.py"),
        dw.join("DARCY_WARP_PACKAGE/solvers/npf662_mixed_kernels.py"),
    ];
    let output = PathBuf::from(env::var_os("WARP_RESULTS").expect("set WARP_RESULTS"));
    fs::create_dir_all(&output).unwrap();
    let output = fs::canonicalize(output).unwrap();
    let oracle = output.join("cross-reference.npz");
    let module = output.join("cross-extension");
    let dev = env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&dev).unwrap();
    let mut build = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    build
        .arg("build")
        .arg(&files[0])
        .arg(&module)
        .arg(backend)
        .env("WARP_FLOAT", "f64")
        .env("WARP_ORDERED", "1")
        .env(
            "WARP_IMPORT_ROOTS",
            env::join_paths([rw.join("richardswarp"), fw.join("floodwarp")]).unwrap(),
        );
    for file in &files[1..] {
        build.arg("--also").arg(file);
    }
    if !cfg!(debug_assertions) {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success());
    for reference in [true, false] {
        let (python, device, report) = if reference {
            ("WARP_REFERENCE_PYTHON", "cpu", PathBuf::new())
        } else {
            paths.insert(0, module.clone());
            (
                "WARP_TEST_PYTHON",
                dev.as_str(),
                output.join("cross-converted.json"),
            )
        };
        let status = Command::new(env::var_os(python).unwrap())
            .args(["-B", "-c", MODEL_INPUTS, device])
            .arg(&oracle)
            .arg(report)
            .env("PYTHONPATH", env::join_paths(&paths).unwrap())
            .current_dir(&output)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "failed original kernel sequence on {device}"
        );
    }
}
