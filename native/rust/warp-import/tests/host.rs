// SPDX-License-Identifier: AGPL-3.0-only
//! Run an unchanged Python host in a fresh interpreter. The Python source
//! below is test input only. Building and running the library is Rust-only.
use std::{fs, process::Command};

const LEAF: &str = r#"
import warp as wp
@wp.func
def extra(v:wp.float64):
    return v+wp.float64(0.0)
"#;
const DEPENDENCY: &str = r#"
from __future__ import annotations
import warp as wp
from imported_leaf import extra
SHIFT=wp.constant(3)
@wp.struct
class Box:
    data:wp.array(dtype=wp.float64)
    enabled:int
    scale:wp.float64
    start:wp.vec3d
@wp.func
def shift(x:wp.float64):
    return extra(x)+wp.float64(SHIFT)
"#;
const APPLICATION: &str = r#"
import external as ext
from external import shift as adjust
from external import SHIFT as OFFSET
import warp as wp
import numpy as np
import weakref
import sys
wp.init()
Stack=wp.types.vector(length=32,dtype=wp.int32)
@wp.func
def walk_tree(depth:int):
    todo=Stack(wp.int32(0))
    todo[0]=depth
    pending=int(1)
    leaves=int(0)
    for step in range(128):
        if pending==0:
            return leaves
        pending-=1
        node=todo[pending]
        if node>0:
            if pending>=31 or node==99:
                return -7
            todo[pending]=node-1
            todo[pending+1]=node-1
            pending+=2
        else:
            leaves+=1
    return -11
@wp.kernel
def count_leaves(depth:wp.array(dtype=int),out:wp.array(dtype=int)):
    i=wp.tid()
    out[i]=walk_tree(depth[i])
Points=wp.types.vector(length=8,dtype=wp.float64)
@wp.kernel
def prec(data:wp.array(dtype=wp.float64)):
    i=wp.tid()
    array=Points(0.019855071751231912,0.83641095213374852,0.123456789123456789,0.1,0.4,0.5,0.6,0.7)
    data[0]=array[0]
    data[1]=array[1]
    data[2]=wp.float64(1.e-13/512.)
    data[3]=wp.float64(64.*2.220446049250313e-16)
    data[4]=wp.float64(1.e-6)
    data[5]=wp.float64(0.1)
    data[6]=wp.float64(wp.nan)
@wp.func
def selected_result(id:int)->int:
    slot=int(-1)
    if id==1:
        slot=0
    elif id>=3 and id<=4:
        slot=id-2
    return slot
@wp.kernel
def summary(values:wp.array2d(dtype=int),n:int,result:wp.array(dtype=int)):
    i=wp.tid()
    slot=selected_result(i)
    active=slot>=0
    x=int(0)
    y=int(0)
    for row in range(n):
        x+=values[row,i]
        if active:
            y+=values[row,5+slot]
    result[i]=x
    if active:
        result[5+2*slot]=y
        result[6+2*slot]=x+y
@wp.kernel
def shifted_summary(values:wp.array2d(dtype=int),n:int,result:wp.array(dtype=int)):
    i=wp.tid()
    x=int(0)
    for row in range(n):
        x+=values[row,5+i]
    result[11+i]=x
@wp.struct
class BlockView:
    links:wp.array2d(dtype=int)
    coefficients:wp.array2d(dtype=wp.vec2d)
    width:int
    height:int
    values:wp.array(dtype=wp.float64)
@wp.func
def sum_peers(block:BlockView,col:int,layer:int,x:wp.array(dtype=wp.float64)):
    total=wp.float64(0)
    for edge in range(block.links.shape[1]):
        other=block.links[col,edge]
        if other>=0:
            total+=x[layer*block.width+other]
    return total
@wp.kernel
def selected_columns(cols:wp.array(dtype=int),block:BlockView):
    col=cols[wp.tid()]
    for z in range(block.height):
        row=z*block.width+col
        extra=sum_peers(block,col,z,block.values)
        block.values[row]+=block.coefficients[col,z][0]*extra
    for k in range(1,block.height):
        z=block.height-1-k
        row=z*block.width+col
        block.values[row]+=block.coefficients[col,z][1]*block.values[row+block.width]
@wp.kernel
def transpose_chunks(data:wp.array2d(dtype=int),stride:int,out:wp.array3d(dtype=int)):
    i=wp.tid()
    column,layer=i%stride,i//stride
    for slot in range(3):
        out[column,layer,slot]=data[i,slot]+data[column,slot]
@wp.kernel
def short_vectors(left:wp.array(dtype=wp.int16),right:wp.array(dtype=wp.int32),out:wp.array2d(dtype=wp.vec2s)):
    i=wp.tid()
    out[i,0]=wp.vec2s(left[i],wp.int16(right[i]))
    out[i,1]=wp.vec2s(wp.int16(i-5),wp.int16(i+12))
@wp.kernel
def expand_shorts(source:wp.array2d(dtype=wp.vec2s),out:wp.array(dtype=wp.int32)):
    i=wp.tid()
    row=source[i,0]
    out[i]=int(row[0])-int(row[1])
@wp.func
def component_for(record:wp.vec3d,axis:int):
    return record[axis]
@wp.func
def read_axis(mapping:wp.array(dtype=wp.uint8),row:int,record:wp.vec3d):
    axis=int(mapping[row])
    return component_for(record,axis)
@wp.kernel
def mapped_lanes(offsets:wp.array(dtype=int),ids:wp.array(dtype=int),mapping:wp.array(dtype=wp.uint8),out:wp.array(dtype=wp.float64),enabled:int,cols:wp.array2d(dtype=int)):
    i=wp.tid()
    rec=wp.vec3d(wp.float64(i),wp.float64(10+i),wp.float64(20+i))
    if enabled>0:
        for j in range(offsets[i],offsets[i+1]):
            row=ids[j]
            out[row]=read_axis(mapping,row,rec)
    for side in range(6):
        if side%2==1:
            cols[i,side//2]=10*i+side
@wp.func
def first_candidate(key:int):
    for group in range(4):
        for slot in range(5):
            if slot==1:
                continue
            found=5*group+slot
            if found==key:
                return found+1
            if slot==4 and group==2:
                return -1
    return -2
@wp.func
def until_zero(key:int):
    remaining=key
    while remaining>0:
        if remaining==2:
            return 80
        remaining-=1
    return 40
@wp.kernel
def call_returning_helpers(keys:wp.array(dtype=int),out:wp.array(dtype=int)):
    i=wp.tid()
    pos=first_candidate(keys[i])
    extra=until_zero(keys[i])
    out[i]=pos+extra

@wp.func
def find_pair(key:int):
    for value in range(5):
        if value==key:
            return wp.vec2d(wp.float64(value),wp.float64(key+1)),True
    return wp.vec2d(wp.float64(-1),wp.float64(-2)),False
@wp.kernel
def read_pair(keys:wp.array(dtype=int),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    pair,ok=find_pair(keys[i])
    total=pair[0]+pair[1]
    if ok:
        total+=wp.float64(10)
    out[i]=total
@wp.func
def alter_pair(a:wp.vec2d,slot:int):
    a[slot] += wp.float64(4.)
    a[0] += wp.float64(1.)
    return a
@wp.func
def transform_block(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.vec2d),worker:int,step:int):
    pair=wp.vec2d(wp.float64(1.),wp.float64(2.))
    for i in range(worker,x.shape[0],step):
        new=alter_pair(pair,1)
        pair=wp.vec2d(pair[0]+new[0],pair[1]+new[1]+x[i])
    out[worker]=pair
@wp.kernel
def split_block(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.vec2d),step:int):
    transform_block(x,out,wp.tid(),step)

@wp.kernel
def step_by_shape(x:wp.array(dtype=wp.float64),jobs:wp.array2d(dtype=wp.vec2d),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    total=wp.float64(0.)
    for j in range(i,x.shape[0],jobs.shape[0]):
        total+=x[j]
    out[i]=total

_WIDTH = 4

@wp.func
def magnitude(x:wp.float64):
    return wp.sqrt(x)

@wp.kernel
def accumulate(x: wp.array(dtype=wp.float64), count: int, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    start = i * _WIDTH
    end = wp.min(start + _WIDTH, count)
    value = wp.float64(0.0)
    for j in range(start, end):
        value += x[j]
    out[i] = value

@wp.kernel(enable_backward=False)
def norm(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64)):
    b[0] = magnitude(a[0])

@wp.struct
class Fields:
    x: wp.array(dtype=wp.float64)
    result: wp.array(dtype=wp.float64)
    factor: wp.float64
    unused: wp.array(dtype=wp.int32)

@wp.kernel
def evaluate(state: Fields, bias: wp.float64):
    i = wp.tid()
    state.result[i] = state.factor * state.x[i] + bias

@wp.kernel
def project(x:wp.array(ndim=2), n:wp.array(dtype=int), y:wp.array(dtype=wp.float64)):
    i = wp.tid()
    v = wp.float64(0.)
    for j in range(n[0]):
        v += wp.float64(x[j,i])
    y[i] = v

@wp.struct
class Bundle:
    left:ext.Box
    right:ext.Box
    unused:int
@wp.func
def lookup(box:ext.Box,i:int):
    return box.data[i]
@wp.func
def consult(box:ext.Box,i:int):
    return lookup(box=box,i=i)
@wp.func
def scale_one(gain:wp.float64,amount:wp.float64):
    gain+=amount
    return gain
@wp.func
def update_max(state:wp.array(dtype=wp.float64),index:int,amount:wp.float64):
    wp.atomic_max(state,index,amount)
@wp.kernel
def summarize_vector(values:wp.array(dtype=wp.vec3d),result:wp.array(dtype=int),state:wp.array(dtype=wp.float64)):
    i=wp.tid()
    x=values[i]
    result[i]=int(wp.isfinite(x))+2*int(wp.isnan(x))+4*int(wp.isinf(x))
    if state.shape[0]==3:
        update_max(state,2,wp.float64(i))
    wp.atomic_add(state,0,wp.float64(1.))
@wp.kernel
def store_pair(a:wp.array(dtype=wp.vec2i)):
    i=wp.tid()
    a[i]=wp.vec2i(i,-2-i)
@wp.kernel
def lane_copy(gain:wp.float64,table:wp.array(dtype=wp.vec3d)):
    i=wp.tid()
    if i%2==1:
        gain*=wp.float64(-2.)
    q=table[i]
    for k in range(1,3):
        q[k]=scale_one(gain,q[k])
    table[i]=q
@wp.kernel
def columns_for(parts:Bundle,table:wp.array2d(dtype=wp.float64),extra:wp.array2d(dtype=wp.float64),slot:int):
    i=wp.tid()
    delta=consult(parts.left,i)-consult(box=parts.right,i=i)
    for row in range(3):
        table[row,i]+=wp.float64(row)*delta
    if slot>=0:
        extra[slot,i]=delta
@wp.kernel
def offset(box:ext.Box):
    i=wp.tid()
    box.data[i]=ext.extra(adjust(box.data[i]))+wp.float64(OFFSET)+wp.float64(ext.SHIFT)
@wp.kernel
def rotate(x:wp.array(dtype=wp.vec2f), y:wp.array(dtype=wp.vec2f)):
    i=wp.tid()
    p=x[i]
    y[i]=wp.vec2f(-p[1],p[0])

@wp.func
def choose_pair(vec:wp.vec2d, flip:int)->wp.vec2d:
    if flip==0:
        return vec
    return wp.vec2d(-vec[1],vec[0])

@wp.func
def frame(v:wp.vec2d, k:int):
    scale=wp.vec2d(wp.float64(2.),wp.float64(4.))
    a=choose_pair(v,k)
    b=wp.cw_mul(v,scale)
    if k==0:
        return a,b,wp.float64(0.5)
    return -b,wp.cw_div(a,scale),wp.float64(2.)

@wp.kernel
def frame_step(x:wp.array(dtype=wp.vec2d),y:wp.array(dtype=wp.vec2d)):
    i=wp.tid()
    a,b,r=frame(x[i],i%2)
    b,a=a,b
    y[i]=a*r+b

@wp.kernel
def transpose_grid(x:wp.array2d(dtype=wp.vec2d),y:wp.array2d(dtype=wp.vec2d)):
    i,j=wp.tid()
    y[j,i]=x[i,j]+wp.vec2d(wp.float64(x.shape[0]),wp.float64(x.shape[1]))

@wp.kernel
def extract_grid(x:wp.array2d(dtype=wp.vec2d),y:wp.array3d(dtype=wp.vec2d),levels:int):
    i=wp.tid()
    for k in range(levels):
        for side in range(3):
            y[k,i,side]=x[side,i]*wp.float64(k+1)

@wp.struct
class History:
    enabled:int
    rounding:wp.float64
    previous:wp.array(dtype=wp.float64)
    marker:wp.vec3d
@wp.struct
class Update:
    history:History
    partial:wp.uint16
    active:bool
@wp.func
def apply_history(options:Update,current:int,j:int,a:wp.array(dtype=wp.float64)):
    if current==0:
        if options.history.enabled!=0:
            a[j]=options.history.previous[j]+options.history.rounding
@wp.kernel
def with_optional_history(flags:Update,mode:int,out:wp.array(dtype=wp.float64)):
    apply_history(flags,mode,wp.tid(),out)

@wp.kernel
def paths16(paths:wp.array(dtype=wp.uint16),codes:wp.array(dtype=wp.uint16),out:wp.array(dtype=int)):
    i=wp.tid()
    code=paths[i]^wp.uint16(32768)
    codes[i]=code
    if code!=wp.uint16(0):
        out[i]=wp.int32(code)

@wp.kernel
def select_flag(flags:wp.array(dtype=wp.uint8),values:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if flags[i] != wp.uint8(0):
        values[i]=wp.float64(flags[i])

@wp.kernel
def move_vectors(x:wp.array(dtype=wp.vec2f), y:wp.array(dtype=wp.vec2f),rows:wp.array(dtype=int)):
    i=wp.tid()
    out=rows[i]
    y[out]=x[i]

@wp.kernel
def at_boundary(rows:wp.array(dtype=int),a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.vec2d),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    j=rows[i]
    if j>=0:
        out[i]=a[j]+b[j][1]
@wp.kernel
def reads_again(rows:wp.array(dtype=int),a:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    j=rows[i]
    if j>=0:
        out[i]=a[j]
    out[i]=a[j]+wp.float64(1.)

@wp.kernel
def combine(x:wp.array(dtype=wp.vec2f), y:wp.array(dtype=wp.vec2f)):
    i=wp.tid()
    total=x[i] + wp.float32(2.) * (-y[i] / wp.float32(2.))
    total += y[i]
    y[i] -= total * wp.float32(2.)

@wp.func
def pair(x:wp.float32):
    if x > wp.float32(0.):
        if x < wp.float32(2.):
            return wp.vec2f(x)
    return wp.vec2f(-x,x)

@wp.func
def first(a:wp.array(dtype=wp.vec2f),i:int):
    if i==0:
        return
    a[i]=pair(a[i][0])

@wp.kernel
def tick(remaining:wp.array(dtype=wp.int32)):
    remaining[0]-=1

@wp.kernel
def nested(a:wp.array(dtype=wp.vec2f)):
    i=wp.tid()
    first(a,i)
    a[i]+=pair(wp.float32(1.))

@wp.kernel
def scatter(a: wp.array(dtype=wp.int32), positions: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a[positions[i]+1] = i

x=wp.array(np.arange(1,10,dtype=np.float64),dtype=wp.float64)
out=wp.zeros(3,dtype=wp.float64)
wp.launch(accumulate, dim=3, inputs=[x,9], outputs=[out])
np.testing.assert_array_equal(out.numpy(),[10.,26.,9.])
s=wp.zeros(1,dtype=wp.float64)
wp.copy(s,out,src_offset=2,count=1)
wp.launch(norm, dim=1, inputs=[s], outputs=[s])
np.testing.assert_array_equal(s.numpy(),[3.])
assert wp.launch_count()==2
workspace=wp.zeros((2,3),dtype=wp.float32)
watch=weakref.ref(workspace)
held=workspace
del workspace
assert watch() is held
del held
assert watch() is None
# CPU staging must honor edits in both directions, including through
# external aliases and after a command has been captured.
external=np.array([16.,25.,36.])
borrowed=wp.array(external,dtype=wp.float64,device="cpu",copy=False)
owned=wp.array(external,dtype=wp.float64,device="cpu")
assert np.shares_memory(borrowed.numpy(),external)
external[0]=64.
first_host=borrowed[:1]
wp.launch(norm,1,inputs=[first_host],outputs=[first_host],device="cpu")
np.testing.assert_array_equal(external,[8.,25.,36.])
np.testing.assert_array_equal(owned.numpy(),[16.,25.,36.])
borrowed[1:].fill_(5.)
np.testing.assert_array_equal(external,[8.,5.,5.])
external[2]=11.
wp.copy(owned,borrowed)
np.testing.assert_array_equal(owned.numpy(),[8.,5.,11.])
borrowed.assign([3.,4.,5.])
np.testing.assert_array_equal(external,[3.,4.,5.])
vectors=wp.array(external.reshape(1,3),dtype=wp.vec3d,device="cpu",copy=False)
assert np.shares_memory(vectors.numpy(),external)
other=wp.array(external[1:],device="cpu",copy=False)
try:
    wp.launch(norm,1,inputs=[borrowed[1:]],outputs=[other],device="cpu")
except ValueError as exc:
    assert "overlapping NumPy storage" in str(exc)
else:
    raise AssertionError("distinct mirrors hid an overlapping write")
np.testing.assert_array_equal(external,[3.,4.,5.])
if wp.get_device().is_cpu:
    first_owned=owned[:1]
    with wp.ScopedCapture() as mirror_graph:
        wp.launch(norm,1,inputs=[first_host],outputs=[first_owned])
    external[0]=81.
    wp.capture_launch(mirror_graph.graph)
    assert owned.numpy()[0]==9.
# Keep descendants and buffer exports live. The last anonymous
# edit must reach Rust even if its originating view has disappeared.
temporary=wp.zeros(4097,dtype=wp.float64,device="cpu")
backup=wp.zeros_like(temporary)
visible=temporary.numpy()
tail=visible[1::2]
handle=memoryview(visible)
owner=weakref.ref(visible.base)
del visible
tail[0]=31.
wp.copy(backup,temporary)
assert backup.numpy()[1]==31.
temporary.fill_(17.)
assert tail[-1]==17. and handle[0]==17.
del tail
handle[2]=71.
wp.copy(backup,temporary)
assert backup.numpy()[2]==71.
temporary.fill_(23.)
assert handle[3]==23.
handle[0]=43.
handle.release()
del handle
wp.copy(backup,temporary)
assert backup.numpy()[0]==43.
if sys.implementation.name=="cpython" and hasattr(sys,"abiflags") and "t" not in sys.abiflags:
    assert owner() is None
temporary.numpy()[5]=29.
wp.copy(backup,temporary)
assert backup.numpy()[5]==29.
host=np.arange(4097,dtype=np.float64)
external_large=wp.array(host,device="cpu",copy=False)
for value in (71.,93.):
    host[3]=value
    wp.copy(backup,external_large)
    assert backup.numpy()[3]==value
readonly=external.view()
readonly.flags.writeable=False
for source in (readonly,external[::2]):
    try:
        wp.array(source,device="cpu",copy=False)
    except NotImplementedError as exc:
        assert "copy=False" in str(exc)
    else:
        raise AssertionError("accepted incompatible CPU alias")
try:
    wp.array(dtype=wp.float32,ndim=2**40)
except ValueError:
    pass
else:
    raise AssertionError("allocated an oversized annotation")
policy=wp.scratch_stats()
wp.configure_scratch(0)
assert wp.scratch_stats()["cached_bytes"]==0
wp.configure_scratch(policy["limit_bytes"],policy["limit_entries"])
@wp.kernel
def reservations(keys:wp.array(dtype=int),states:wp.array(dtype=int),out:wp.array(dtype=int)):
    i=wp.tid()
    key=keys[i]
    if key<0:
        return
    pos=wp.atomic_add(states,key,1)
    out[i]=pos
@wp.kernel
def collect_nonnegative(keys:wp.array(dtype=int),counter:wp.array(dtype=int),even:wp.array(dtype=wp.vec2i)):
    i=wp.tid()
    if keys[i]>=0:
        index=wp.atomic_add(counter,0,1)
        even[index]=wp.vec2i(keys[i],i)
@wp.func
def mapped_item(worker:int,work:wp.array(dtype=int)):
    if work.shape[0]>0:
        return work[worker]
    return worker

@wp.func
def coefficient(k:int,flags:wp.array(dtype=int),mode:int,scale:int=3,offset:int=-1):
    val=k
    if mode==2:
        val=flags[k]
    return val*scale+offset

@wp.kernel
def choose_schedule(work:wp.array(dtype=int),tiles:wp.array(dtype=int),flags:wp.array(dtype=int),mode:int,out:wp.array(dtype=int)):
    worker=wp.tid()
    k=worker
    if tiles.shape[0]>0:
        k=tiles[worker]+1
    else:
        k=mapped_item(worker,work)
    value=coefficient(k,flags,mode,offset=1)
    wp.atomic_add(out,k,value)

@wp.func
def read_velocity(state:wp.vec3d,axis:int):
    return state[axis+1]
@wp.kernel
def histogram(gate:wp.array(dtype=int),bins:wp.array(dtype=int),data:wp.array(dtype=wp.vec3d),axis:int,counts:wp.array3d(dtype=wp.float64),old:wp.array(dtype=wp.float64)):
    if gate[0]!=0:
        return
    i=wp.tid()
    velocity=read_velocity(data[i],axis)
    old[i]=wp.atomic_add(counts,i%2,bins[i],axis,velocity)

boundary_keys=wp.array([-1,2,0,3],dtype=wp.int32)
scalar_data=wp.array([1.,2.,3.],dtype=wp.float64)
vector_data=wp.array([[1.,10.],[2.,20.],[3.,30.]],dtype=wp.vec2d)
boundary_out=wp.zeros(4,dtype=wp.float64)
wp.launch(at_boundary,3,inputs=[boundary_keys,scalar_data,vector_data,boundary_out])
np.testing.assert_array_equal(boundary_out.numpy(),[0.,33.,11.,0.])
for invalid_kernel,dim,inputs in [
    (at_boundary,4,[boundary_keys,scalar_data,vector_data]),
    (at_boundary,3,[boundary_keys,scalar_data,wp.zeros(2,dtype=wp.vec2d)]),
    (at_boundary,3,[boundary_keys,wp.zeros(2,dtype=wp.float64),vector_data]),
    (reads_again,3,[boundary_keys,scalar_data]),
]:
    try:
        wp.launch(invalid_kernel,dim,inputs=inputs+[boundary_out])
    except ValueError:
        pass
    else:
        raise AssertionError("missing signed selection check")
    np.testing.assert_array_equal(boundary_out.numpy(),[0.,33.,11.,0.])

values3=wp.array([[0.,1.,2.],[0.,3.,4.],[0.,5.,6.]],dtype=wp.vec3d)
acc=wp.zeros((2,2,2),dtype=wp.float64)
old=wp.zeros(3,dtype=wp.float64)
bin_ids=wp.array([0,1,0],dtype=wp.int32)
enable=wp.zeros(1,dtype=wp.int32)
for axis in [0,1]:
    wp.launch(histogram,3,inputs=[enable,bin_ids,values3,axis,acc,old])
    np.testing.assert_array_equal(old.numpy(),[0.,0.,axis+1.])
np.testing.assert_array_equal(acc.numpy(),[[[6.,8.],[0.,0.]],[[0.,0.],[3.,4.]]])
for bad_axis in [-1,2]:
    try:
        wp.launch(histogram,3,inputs=[enable,bin_ids,values3,bad_axis,acc,old])
    except ValueError as error:
        assert "vector selector" in str(error)
    else:
        raise AssertionError("unsafe lane selector")
try:
    wp.launch(histogram,3,inputs=[enable,wp.array([2,1,0],dtype=wp.int32),values3,0,acc,old])
except ValueError as error:
    assert "ordered atomic index" in str(error)
else:
    raise AssertionError("out of bounds column aliased the next row")

assert choose_schedule.requires_empty=="tiles"
assert choose_schedule.execution_mode=="ordered"
none=wp.zeros(0,dtype=wp.int32)
pair=wp.array([2,0],dtype=wp.int32)
sums=wp.zeros(3,dtype=wp.int32)
wp.launch(choose_schedule,2,inputs=[pair,none,none,1,sums])
np.testing.assert_array_equal(sums.numpy(),[1,0,7])
for inputs in [[pair,pair,none,1,sums],[pair,none,none,2,sums],[none,none,none,2,sums]]:
    try:
        wp.launch(choose_schedule,2,inputs=inputs)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid schedule or conditional input was accepted")
np.testing.assert_array_equal(sums.numpy(),[1,0,7])
wp.launch(choose_schedule,2,inputs=[none,none,pair,2,sums])
np.testing.assert_array_equal(sums.numpy(),[8,1,7])
assert collect_nonnegative.execution_mode=="standard"
assert reservations.execution_mode=="standard"
assert norm.execution_mode=="standard"
keys=wp.array([1,0,-1,1,0,2,0,2],dtype=wp.int32)
counter=wp.zeros(1,dtype=wp.int32)
assert wp.types.vector(2,wp.int32) is wp.vec2i
assert wp.vec2i._wp_scalar_type_ is wp.int32 and wp.vec2i._length_==2
assert np.dtype(wp.vec2i)==np.dtype((np.int32,(2,)))
np.testing.assert_array_equal(wp.vec3d(.125),[.125,.125,.125])
np.testing.assert_array_equal(wp.vec2i(42,8),[42,8])
recorded_ids=wp.zeros(7,dtype=wp.vec2i)
assert recorded_ids.shape+recorded_ids.dtype._shape_==recorded_ids.numpy().shape
wp.launch(collect_nonnegative,8,inputs=[keys,counter,recorded_ids])
np.testing.assert_array_equal(recorded_ids.numpy(),[[1,0],[0,1],[1,3],[0,4],[2,5],[0,6],[2,7]])
assert int(counter.numpy()[0])==7
counter.zero_()
try:
    wp.launch(collect_nonnegative,8,inputs=[keys,counter,wp.empty(6,dtype=wp.vec2i)])
except ValueError as error:
    assert "append capacity" in str(error),error
else:
    raise AssertionError("unguarded append")
assert int(counter.numpy()[0])==0
@wp.kernel
def inline_list(keys:wp.array(dtype=int),tiles:wp.array(dtype=int),side:wp.array(dtype=int)):
    i=wp.tid()
    side[i]=keys[i]*3
    if keys[i]>0:
        slot=wp.atomic_add(tiles,0,1)
        tiles[slot+1]=i
assert inline_list.execution_mode=="standard"
tiles=wp.array([1,11,-1,-1,-1,-1,-1],dtype=wp.int32)
side=wp.zeros(8,dtype=wp.int32)
wp.launch(inline_list,8,inputs=[keys,tiles,side])
np.testing.assert_array_equal(tiles.numpy(),[5,11,0,3,5,7,-1])
np.testing.assert_array_equal(side.numpy(),keys.numpy()*3)
side.zero_()
try:
    wp.launch(inline_list,8,inputs=[keys,tiles,side])
except ValueError as error:
    assert "append capacity" in str(error),error
else:
    raise AssertionError("inline list overflow")
np.testing.assert_array_equal(tiles.numpy(),[5,11,0,3,5,7,-1])
np.testing.assert_array_equal(side.numpy(),np.zeros(8))
states=wp.array([10,4,-2],dtype=wp.int32)
positions=wp.zeros(8,dtype=wp.int32)
wp.launch(reservations,8,inputs=[keys,states,positions])
np.testing.assert_array_equal(positions.numpy(),[4,10,0,5,11,-2,12,-1])
np.testing.assert_array_equal(states.numpy(),[13,6,0])
try:
    wp.launch(reservations,1,inputs=[wp.array([3],dtype=wp.int32),states,positions])
except ValueError as error:
    assert "scatter key out of bounds" in str(error)
else:
    raise AssertionError("unchecked atomic index")
np.testing.assert_array_equal(states.numpy(),[13,6,0])
edge=wp.array([2**31-3,4,-2],dtype=wp.int32)
previous=positions.numpy().copy()
try:
    wp.launch(reservations,8,inputs=[keys,edge,positions])
except ValueError as error:
    assert "group counter overflow" in str(error),error
else:
    raise AssertionError("unchecked integer overflow")
np.testing.assert_array_equal(positions.numpy(),previous)
np.testing.assert_array_equal(edge.numpy(),[2**31-3,4,-2])

@wp.kernel
def ranked(rows:wp.array(dtype=int),src:wp.array(dtype=wp.float64),sums:wp.array(dtype=wp.float64),seen:wp.array(dtype=wp.float64)):
    i=wp.tid()
    seen[i]=wp.atomic_add(sums,rows[i],src[i])
@wp.kernel
def indirect(ids:wp.array(dtype=int),rows:wp.array(dtype=int),src:wp.array(dtype=wp.float64),sums:wp.array(dtype=wp.float64)):
    k=ids[wp.tid()]
    wp.atomic_add(sums,rows[k],src[k])
@wp.kernel
def side_scatter(rows:wp.array(dtype=int),src:wp.array(dtype=wp.float64),sums:wp.array(dtype=wp.float64),seen:wp.array(dtype=wp.float64)):
    i=wp.tid()
    row=rows[i]
    seen[row]=wp.atomic_add(sums,row,src[i])
assert ranked.execution_mode==indirect.execution_mode==side_scatter.execution_mode=="standard"
out1=wp.zeros(3,dtype=wp.float64)
out2=wp.zeros(3,dtype=wp.float64)
test_values=wp.array(np.arange(3,dtype=np.float64))
try:
    wp.launch(side_scatter,3,inputs=[wp.array([1,2,1],dtype=wp.int32),test_values,out1,out2])
except ValueError as error:
    assert "conflicting scatter" in str(error)
else:
    raise AssertionError("duplicate side output")
np.testing.assert_array_equal(out1.numpy(),[0.,0.,0.])
np.testing.assert_array_equal(out2.numpy(),[0.,0.,0.])
wp.launch(side_scatter,3,inputs=[wp.array([1,2,0],dtype=wp.int32),test_values,out1,out2])
np.testing.assert_array_equal(out1.numpy(),[2.,0.,1.])
n=4099
indices=np.arange(n,dtype=np.int32)
labels=indices%5
payload=np.resize(np.array([1.e16,1.,-1.e16,0.25]),n)
expected=np.arange(7,dtype=np.float64)
before=np.empty(n)
for i in range(n):
    before[i]=expected[labels[i]]
    expected[labels[i]]+=payload[i]
dest=wp.array(np.arange(7,dtype=np.float64))
rows=wp.array(labels)
src=wp.array(payload)
seen=wp.zeros(n,dtype=wp.float64)
wp.launch(ranked,n,inputs=[rows,src,dest,seen])
np.testing.assert_array_equal(dest.numpy(),expected)
np.testing.assert_array_equal(seen.numpy(),before)
chosen=indices[::-3].copy()
for i in chosen:
    expected[labels[i]]+=payload[i]
wp.launch(indirect,len(chosen),inputs=[wp.array(chosen),rows,src,dest])
np.testing.assert_array_equal(dest.numpy(),expected)
bad=labels.copy()
bad[-1]=-1
try:
    wp.launch(ranked,n,inputs=[wp.array(bad),src,dest,seen])
except ValueError:
    pass
else:
    raise AssertionError("negative unguarded group")
np.testing.assert_array_equal(seen.numpy(),before)
np.testing.assert_array_equal(dest.numpy(),expected)

@wp.kernel
def switched(first:wp.array(dtype=int),second:wp.array(dtype=int),mode:int,output:wp.array(dtype=int)):
    i=wp.tid()
    if mode!=0:
        output[i]=first[i]
    else:
        output[i]=second[i]

v=wp.array(np.arange(6,dtype=np.int32))
missing=wp.empty(0,dtype=wp.int32)
dst=wp.zeros(6,dtype=wp.int32)
for mode in (1,0):
    supplied=[v,None] if mode else [None,v]
    wp.launch(switched,dim=6,inputs=supplied+[mode,dst])
    np.testing.assert_array_equal(dst.numpy(),np.arange(6))
    supplied=[v,missing] if mode else [missing,v]
    dst.zero_()
    wp.launch(switched,dim=6,inputs=supplied+[mode,dst])
    np.testing.assert_array_equal(dst.numpy(),np.arange(6))
    try:
        wp.launch(switched,dim=6,inputs=supplied+[1-mode,dst])
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("missing active input")

@wp.func
def optional_weight(i:int,x:wp.array(dtype=wp.vec2d),indices:wp.array(dtype=int)):
    if indices.shape[0]==0:
        return x[i]
    loc=indices[i]
    if loc>=0:
        return x[loc]
    return wp.vec2d(wp.float64(0.))

@wp.kernel
def consume_weight(x:wp.array(dtype=wp.vec2d),ids:wp.array(dtype=int),y:wp.array(dtype=wp.float64)):
    i=wp.tid()
    y[i]=wp.float64(-1.)
    if x.shape[0]>0:
        y[i]=optional_weight(i,x,ids)[1]

nothing=wp.zeros(0,dtype=wp.int32)
pairs=wp.array(np.asarray([[3.,4.],[5.,6.]]),dtype=wp.vec2d)
readout=wp.zeros(3,dtype=wp.float64)
wp.launch(consume_weight,3,[wp.zeros(0,dtype=wp.vec2d),nothing,readout])
np.testing.assert_array_equal(readout.numpy(),[-1.]*3)
wp.launch(consume_weight,2,[pairs,nothing,readout])
np.testing.assert_array_equal(readout.numpy(),[4.,6.,-1.])
wp.launch(consume_weight,3,[pairs,wp.array([-1,1,0],dtype=wp.int32),readout])
np.testing.assert_array_equal(readout.numpy(),[0.,6.,4.])
for bad in ([],[1,0],[1,2,0]):
    try:
        wp.launch(consume_weight,3,[pairs,wp.array(bad,dtype=wp.int32),readout])
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("unchecked lookup")
    np.testing.assert_array_equal(readout.numpy(),[0.,6.,4.])

@wp.kernel
def fixed_partials(a:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64),count:int):
    lane=wp.tid()
    total=wp.float64(0.)
    for j in range(lane,count,32):
        total+=a[j]
    wp.tile_store(out,wp.tile_sum(wp.tile(total)),offset=0)

@wp.kernel
def fixed_columns(a:wp.array2d(dtype=wp.float64),out:wp.array(dtype=wp.float64),count:int):
    i=wp.tid()
    col=i//32
    lane=i%32
    total=wp.float64(0.)
    for j in range(lane,count,32):
        total+=a[j,col]
    wp.tile_store(out,wp.tile_sum(wp.tile(total)),offset=col)

short=wp.array(np.arange(5,dtype=np.float64))
answer=wp.zeros(1,dtype=wp.float64)
wp.launch(fixed_partials,32,[short,answer,5],block_dim=32)
np.testing.assert_array_equal(answer.numpy(),[10.])
for size,n,block in ((32,6,32),(32,-1,32),(64,5,32),(31,5,32),(32,5,16)):
    try:
        wp.launch(fixed_partials,size,[short,answer,n],block_dim=block)
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("accepted invalid scalar fold")
    np.testing.assert_array_equal(answer.numpy(),[10.])
mat=np.arange(71*3,dtype=np.float64).reshape(71,3)
matrix=wp.array(mat)
sums=wp.zeros(3,dtype=wp.float64)
wp.launch(fixed_columns,96,[matrix,sums,71],block_dim=32)
np.testing.assert_array_equal(sums.numpy(),mat.sum(axis=0))

_CHANNELS=10
Statistics=wp.types.vector(length=_CHANNELS,dtype=wp.float64)
@wp.func
def collect(k:int,a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64)):
    sums=Statistics(wp.float64(0.))
    if a[k]<wp.float64(0.):
        b[k]=wp.float64(1.)
        return sums
    b[k]=a[k]*wp.float64(2.)
    sums[0]=b[k]
    sums[9]=a[k]
    return sums

@wp.kernel
def record(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),
           dest:wp.array2d(dtype=wp.float64),span:int,width:int):
    t=wp.tid()
    start=t*span
    total=Statistics(wp.float64(0.))
    for i in range(start,wp.min(start+span,a.shape[0])):
        vals=collect(i,a,b)
        total+=vals
    for slot in range(_CHANNELS):
        if span==width:
            dest[t,slot]=total[slot]
        elif total[slot]!=wp.float64(0.):
            wp.atomic_add(dest,start//width,slot,total[slot])

samples=np.arange(-3.,38.)
src=wp.array(samples)
results=wp.zeros_like(src)
for span in (1,3,9):
    data=wp.array(np.full((5,10),2.))
    wp.launch(record,dim=(41+span-1)//span,inputs=[src,results,data,span,9])
    positive=np.maximum(samples,0.)
    sums=np.add.reduceat(positive,np.arange(0,41,9))
    expected=np.full((5,10),2. if span!=9 else 0.)
    expected[:,0]+=2.*sums
    expected[:,9]+=sums
    np.testing.assert_array_equal(data.numpy(),expected)
    np.testing.assert_array_equal(results.numpy(),np.where(samples>=0,samples*2,1.))
    results.fill_(-1.)
for span,rows in ((0,5),(2,5),(3,4)):
    data=wp.array(np.full((rows,10),2.))
    try:
        wp.launch(record,dim=14,inputs=[src,results,data,span,9])
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("accepted invalid group")
    np.testing.assert_array_equal(data.numpy(),np.full((rows,10),2.))
    np.testing.assert_array_equal(results.numpy(),np.full(41,-1.))

from typing import Any

def registered_kernel(fn,*,sparse=False):
    base=wp.kernel(fn,grid_stride=not sparse)
    chosen=wp.overload(base,{"order":wp.array(dtype=wp.int32)})
    chosen.sparse=sparse
    return chosen

def indirect_kernel(fn):
    return registered_kernel(fn,sparse=True)

@wp.func
def choose(t:int,ids:wp.array(dtype=wp.int32)):
    if ids.shape[0] > 0:
        return ids[t]
    return t

@wp.func_native("""
#if defined(__CUDA_ARCH__)
return false;
#else
return true;
#endif
""")
def uses_cpu_groups()->bool:
    pass

@wp.func
def intervals(g:int,n:int,p:wp.array(dtype=int)):
    if uses_cpu_groups():
        limit=wp.where(p.shape[0]!=0,p.shape[0],n)
        return wp.vec3i(g*5,wp.min((g+1)*5,limit),1)
    return wp.vec3i(g,g+1,1)

@wp.kernel
def evaluate_intervals(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.vec2d),p:wp.array(dtype=int)):
    bounds=intervals(wp.tid(),x.shape[0],p)
    for ix in range(bounds[0],bounds[1],bounds[2]):
        j=choose(ix,p)
        if x[j]<wp.float64(0.):
            continue
        out[j]=wp.vec2d(x[j],x[j]+wp.float64(1.))
        if out.shape[0]>x.shape[0]:
            out[j+x.shape[0]]=wp.vec2d(-x[j],wp.float64(0.))

@wp.kernel
def read_once(out:wp.array(dtype=int),counter:wp.array(dtype=int),p:wp.array(dtype=int)):
    before=counter[0]
    bounds=intervals(wp.tid(),out.shape[0],p)
    for ix in range(bounds[0],bounds[1],bounds[2]):
        j=choose(ix,p)
        if j==2:
            continue
        out[j]=before
        wp.atomic_add(counter,0,1)

# Prefix snapshots are per worker. In ordered mode the second CPU
# worker sees the four updates of the first. Device workers own one row.
observed=wp.zeros(7,dtype=wp.int32)
counter=wp.zeros(1,dtype=wp.int32)
assert read_once.execution_mode=="ordered"
wp.launch(read_once,2 if wp.get_device().is_cpu else 7,inputs=[observed,counter,wp.zeros(0,dtype=wp.int32)])
np.testing.assert_array_equal(observed.numpy(),[0,0,0,0,0,4,4] if wp.get_device().is_cpu else [0,1,0,2,3,4,5])
assert counter.numpy()[0]==6

sample=wp.array(np.arange(-3.,10.))
for rows in ([],[3,1,9,2,10,12,4]):
    mapping=wp.array(rows,dtype=wp.int32)
    count=len(rows) or 13
    groups=(count+4)//5 if wp.get_device().is_cpu else count
    target=wp.zeros(26,dtype=wp.vec2d)
    wp.launch(evaluate_intervals,groups,inputs=[sample,target,mapping])
    correct=np.zeros((26,2))
    for j in rows or range(13):
        if j>=3:
            correct[j]=[j-3,j-2]
            correct[j+13,0]=3-j
    np.testing.assert_array_equal(target.numpy(),correct)
    for size,length,plan in [(14,groups,mapping),(26,groups+1,mapping),(26,groups,wp.array([13]*count,dtype=wp.int32))]:
        bad=wp.zeros(size,dtype=wp.vec2d)
        try:
            wp.launch(evaluate_intervals,length,inputs=[sample,bad,plan])
        except ValueError:
            assert not np.any(bad.numpy())
        else:
            raise AssertionError("unchecked interval bounds")

@indirect_kernel
def measures(x:wp.array(dtype=wp.vec2d), out:wp.array(dtype=wp.vec3d), codes:wp.array(dtype=int), order:Any):
    j=choose(wp.tid(),order)
    v=x[j]
    out[j]=wp.vec3d(wp.length(v),wp.dot(v,v),wp.sign(v[0]))
    codes[j]=(1<<j)+(-8>>j)

assert measures.sparse
pairs=wp.array(np.array([[3.,4.],[-6.,8.],[0.,2.]]),dtype=wp.vec2d)
computed=wp.zeros(3,dtype=wp.vec3d)
codes=wp.zeros(3,dtype=wp.int32)
for ids in ([2,1],[]):
    rows=wp.array(np.array(ids,dtype=np.int32))
    wp.launch(measures,dim=len(ids) or 3,inputs=[pairs,computed,codes,rows])
    check=np.array([[5.,25.,1.],[10.,100.,-1.],[2.,4.,1.]])
    if ids:
        check[0]=0.
    np.testing.assert_array_equal(computed.numpy(),check)
np.testing.assert_array_equal(codes.numpy(),[-7,-2,2])
for ids in ([0,0],[0,3],[-1,1]):
    try:
        wp.launch(measures,dim=2,inputs=[pairs,computed,codes,wp.array(np.array(ids,dtype=np.int32))])
    except (RuntimeError,ValueError):
        pass
    else:
        raise AssertionError("invalid optional row map")
box=ext.Box()
assert box.data is None and box.enabled==0 and box.scale==0.
np.testing.assert_array_equal(box.start,[0.,0.,0.])
box.data=wp.zeros(4,dtype=wp.float64)
wp.launch(offset,4,inputs=[box])
np.testing.assert_array_equal(box.data.numpy(),np.full(4,9.))
values=np.arange(39,dtype=np.float64).reshape(13,3)
lanes=wp.array(values.copy(),dtype=wp.vec3d)
wp.launch(lane_copy,13,inputs=[wp.float64(2.5),lanes])
values[::2,1:]+=2.5
values[1::2,1:]-=5.
np.testing.assert_array_equal(lanes.numpy(),values)
bundle=Bundle()
bundle.left=box
bundle.right=ext.Box()
bundle.right.data=wp.array([2.,0.,-1.,5.],dtype=wp.float64)
base=wp.zeros((3,4),dtype=wp.float64)
additional=wp.zeros((2,4),dtype=wp.float64)
empty_table=wp.zeros((0,0),dtype=wp.float64)
wp.launch(columns_for,4,inputs=[bundle,base,additional,1])
wp.launch(columns_for,4,inputs=[bundle,base,empty_table,-1])
delta=np.array([7.,9.,10.,4.])
np.testing.assert_array_equal(additional.numpy(),np.stack([0.*delta,delta]))
expected=np.stack([0.*delta,2.*delta,4.*delta])
np.testing.assert_array_equal(base.numpy(),expected)
short=wp.zeros((3,3),dtype=wp.float64)
for table,trial,slot in ((base,additional,2),(base,short,0),(additional,additional,-1),(short,additional,0)):
    try:
        wp.launch(columns_for,4,inputs=[bundle,table,trial,slot])
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("short column output")
np.testing.assert_array_equal(base.numpy(),expected)
columns=wp.array([2],dtype=wp.int32)
wp.start_kernel_trace()
for precision in (wp.float32,wp.float64):
    matrix=wp.array([[1.,3.,2.],[6.,4.,1.]],dtype=precision)
    result=wp.empty_like(out)
    method=wp.overload(project,{"x":wp.array2d(dtype=precision)})
    wp.launch(method,3,inputs=[matrix,columns,result])
    np.testing.assert_array_equal(result.numpy(),[7.,7.,3.])
variants=wp.stop_kernel_trace()
assert len(variants)==2
assert {entry["specialization"] for entry in variants}=={"fp32","fp64"}
assert {entry["precision"] for entry in variants}=={"fp64","mixed"}
for entry in variants:
    assert entry["launches"]==1 and entry["completed"] and entry["adapter"]
    assert entry["engine_commit"] and entry["execution_mode"]=="standard"
    if entry["backend"]=="vulkan":
        assert entry["driver"] and entry["software"]==(entry["device"]=="vulkan-software")
try:
    wp.launch(method,3,inputs=[wp.zeros((2,3),dtype=wp.float32),columns,result])
except ValueError:
    pass
else:
    raise AssertionError("overload accepted an incorrect dtype")
# An overload selects a fixed precision for the lifetime of a launch.
one=wp.overload(project,{"x":wp.array2d(dtype=wp.float32)})
fp32=wp.array(np.array([[1.,3.,2.],[6.,4.,1.]],dtype=np.float32))
fp64=wp.array(np.full((2,3),99.,dtype=np.float64))
packed=wp.zeros(3,dtype=wp.float64)
edited=wp.launch(one,3,inputs=[fp32,columns,packed],record_cmd=True)
def rejected_edit(method,*args):
    try:
        method(*args)
    except (ValueError, TypeError, OverflowError):
        return
    raise AssertionError("accepted incompatible command parameters")

@wp.kernel
def write_double(dst:wp.array(ndim=1)):
    i=wp.tid()
    dst[i]=wp.float64(2.)

@wp.kernel
def write_single(dst:wp.array(ndim=1)):
    i=wp.tid()
    dst[i]=wp.float32(3.)

for writer,dtype,wrong,expected in ((write_double,wp.float64,wp.float32,2.),
                                    (write_single,wp.float32,wp.float64,3.)):
    valid=wp.zeros(2,dtype=dtype)
    invalid=wp.zeros(2,dtype=wrong)
    wp.launch(writer,2,inputs=[valid])
    np.testing.assert_array_equal(valid.numpy(),[expected,expected])
    rejected_edit(wp.launch,writer,2,[invalid])
    np.testing.assert_array_equal(invalid.numpy(),[0.,0.])

@wp.struct
class OptionalTable:
    enabled:int
    items:wp.array(dtype=wp.vec4d)

@wp.kernel
def sample_grid(table:OptionalTable,stride:int,result:wp.array2d(dtype=wp.float64)):
    r,c=wp.tid()
    value=wp.float64(-1.)
    if table.enabled != 0:
        value=table.items[r*stride+c][1]
    result[r,c]=value

table_arg=OptionalTable()
grid_result=wp.zeros((2,2),dtype=wp.float64)
wp.launch(sample_grid,(2,2),inputs=[table_arg,3,grid_result])
np.testing.assert_array_equal(grid_result.numpy(),-np.ones((2,2)))
table_arg.enabled=1
rejected_edit(wp.launch,sample_grid,(2,2),[table_arg,3,grid_result])
table_arg.items=wp.array(np.arange(20,dtype=np.float64).reshape(5,4),dtype=wp.vec4d)
for stride in (-1,4,2**31-1):
    rejected_edit(wp.launch,sample_grid,(2,2),[table_arg,stride,grid_result])
np.testing.assert_array_equal(grid_result.numpy(),-np.ones((2,2)))
wp.launch(sample_grid,(2,2),inputs=[table_arg,3,grid_result])
np.testing.assert_array_equal(grid_result.numpy(),[[1.,5.],[13.,17.]])

rejected_edit(edited.set_param_at_index,0,fp64)
rejected_edit(edited.set_param_by_name,"x",fp64)
rejected_edit(edited.set_params,[fp64,columns,packed])
rejected_edit(edited.set_params,[fp32,columns,fp64])
rejected_edit(edited.set_dim,(1,3))
rejected_edit(edited.set_dim,4)
rejected_edit(edited.set_param_at_index,0,fp32.flatten())
if not wp.get_device().is_cpu:
    foreign=wp.zeros((2,3),dtype=wp.float32,device="cpu")
    rejected_edit(edited.set_param_by_name,"x",foreign)
edited.launch()
np.testing.assert_array_equal(packed.numpy(),[7.,7.,3.])
edited.set_dim(2)
edited.set_params([wp.array(np.full((2,3),2.,dtype=np.float32))])
edited.launch()
np.testing.assert_array_equal(packed.numpy(),[4.,4.,3.])

@wp.kernel
def store_row(table:wp.array2d(dtype=wp.float64),row:int,out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]+=wp.float64(1.)
    if row>=0:
        table[row,i]=out[i]

counter_row=wp.zeros(3,dtype=wp.float64)
saver=wp.launch(store_row,3,inputs=[None,-1,counter_row],record_cmd=True)
with wp.ScopedCapture() as no_table:
    saver.launch()
wp.capture_launch(no_table.graph)
np.testing.assert_array_equal(counter_row.numpy(),[1.,1.,1.])
rejected_edit(saver.set_param_by_name,"row",0)
rejected_edit(saver.set_params,[wp.zeros((1,2),dtype=wp.float64),0])
table_row=wp.zeros((2,3),dtype=wp.float64)
saver.set_params([table_row,1])
rejected_edit(saver.set_param_at_index,0,None)
rejected_edit(saver.set_param_by_name,"row",2)
saver.launch()
np.testing.assert_array_equal(table_row.numpy(),[[0.,0.,0.],[2.,2.,2.]])
np.testing.assert_array_equal(counter_row.numpy(),[2.,2.,2.])

@wp.struct
class Geometry:
    offset:wp.array(dtype=wp.float64)
    spans:wp.array(dtype=wp.vec2d)

@wp.func
def read_span(g:Geometry,i:int):
    if g.spans.shape[0]!=0:
        return g.spans[i]
    return wp.vec2d(wp.float64(1.),wp.float64(2.))

@wp.kernel
def measure(g:Geometry,output:wp.array(dtype=wp.float64)):
    i=wp.tid()
    length=read_span(g,i)
    area=length[0]*length[1]
    if g.offset.shape[0]!=0:
        area+=g.offset[i]
    output[i]=area

partial=Geometry()
partial.offset=wp.zeros(0,dtype=wp.float64)
partial.spans=wp.zeros(0,dtype=wp.vec2d)
area=wp.zeros(3,dtype=wp.float64)
measuring=wp.launch(measure,3,inputs=[partial,area],record_cmd=True)
measuring.launch()
np.testing.assert_array_equal(area.numpy(),[2.,2.,2.])
partial.offset=wp.array([1.,2.],dtype=wp.float64)
rejected_edit(measuring.launch)
partial.offset=wp.array([1.,2.,3.],dtype=wp.float64)
partial.spans=wp.zeros(2,dtype=wp.vec2d)
rejected_edit(measuring.launch)
np.testing.assert_array_equal(area.numpy(),[2.,2.,2.])
partial.spans=wp.array([[2.,3.],[4.,5.],[6.,7.]],dtype=wp.vec2d)
measuring.launch()
np.testing.assert_array_equal(area.numpy(),[7.,22.,45.])

@wp.kernel
def weighted(v:wp.vec3d, out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]=v[0]+wp.float64(i)*v[1]-v[2]
weighted_output=wp.zeros(3,dtype=wp.float64)
for weights in [wp.vec3d(1.,2.,3.),wp.vec3f(1.,2.,3.),(1.,2.,3.),[1.,2.,3.],np.array([1.,2.,3.])]:
    wp.launch(weighted,3,inputs=[weights,weighted_output])
    np.testing.assert_array_equal(weighted_output.numpy(),[-2.,0.,2.])
weights=wp.vec3d(3.,4.,1.)
weighted_cmd=wp.launch(weighted,3,inputs=[weights,weighted_output],record_cmd=True)
with wp.ScopedCapture() as frozen_vector:
    weighted_cmd.launch()
weights[0]=5.
weighted_cmd.launch()
np.testing.assert_array_equal(weighted_output.numpy(),[4.,8.,12.])
wp.capture_launch(frozen_vector.graph)
np.testing.assert_array_equal(weighted_output.numpy(),[2.,6.,10.])
weighted_cmd.set_param_at_index(0,wp.vec3d(0.,4.,5.))
rejected_edit(weighted_cmd.set_param_at_index,0,(1.,2.))
rejected_edit(weighted_cmd.set_param_by_name,"v",np.zeros((3,1)))
weighted_cmd.launch()
np.testing.assert_array_equal(weighted_output.numpy(),[-5.,-1.,3.])

@wp.kernel
def alias_values(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),rows:wp.array(dtype=int)):
    i=wp.tid()
    j=rows[i]
    b[j]=wp.float64(i+1)
    b[j]+=a[j]
@wp.func
def read_entry(src:wp.array(dtype=wp.float64),i:int):
    return src[i]
@wp.kernel
def carry_in_place(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64)):
    i=wp.tid()
    for step in range(3):
        b[i]=read_entry(a,i)+wp.float64(1.)
@wp.kernel
def guard_in_place(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64)):
    i=wp.tid()
    count=int(0)
    while a[i]<wp.float64(10.) and count<8:
        count+=1
        b[i]+=wp.float64(1.)
@wp.kernel
def mixed_place(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),rows:wp.array(dtype=int)):
    i=wp.tid()
    j=rows[i]
    b[j]=wp.float64(i+1)
    b[j]+=a[i]

alias_dst=wp.zeros(3,dtype=wp.float64)
alias_src=wp.zeros_like(alias_dst)
reverse_rows=wp.array([2,1,0],dtype=wp.int32)
alias_cmd=wp.launch(alias_values,3,inputs=[alias_src,alias_dst,reverse_rows],record_cmd=True)
alias_cmd.launch()
np.testing.assert_array_equal(alias_dst.numpy(),[3.,2.,1.])
alias_cmd.set_param_at_index(0,alias_dst)
with wp.ScopedCapture() as inplace_record:
    alias_cmd.launch()
alias_cmd.set_param_at_index(0,alias_src)
wp.capture_launch(inplace_record.graph)
np.testing.assert_array_equal(alias_dst.numpy(),[6.,4.,2.])
wp.launch(carry_in_place,3,inputs=[alias_dst,alias_dst])
np.testing.assert_array_equal(alias_dst.numpy(),[9.,7.,5.])
wp.launch(guard_in_place,3,inputs=[alias_dst,alias_dst])
np.testing.assert_array_equal(alias_dst.numpy(),[10.,10.,10.])
mixed_cmd=wp.launch(mixed_place,3,inputs=[alias_src,alias_dst,reverse_rows],record_cmd=True)
rejected_edit(mixed_cmd.set_param_by_name,"a",alias_dst)
rejected_edit(wp.launch,mixed_place,3,[alias_dst,alias_dst,reverse_rows])
np.testing.assert_array_equal(alias_dst.numpy(),[10.,10.,10.])
mixed_cmd.launch()
np.testing.assert_array_equal(alias_dst.numpy(),[3.,2.,1.])

@wp.kernel
def pair_sum(a:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64),width:int):
    i=wp.tid()
    group=i//width
    v=a[i]
    if width==1:
        out[group]=v
    else:
        wp.tile_store(out,wp.tile_sum(wp.tile(v)),offset=group)

source=wp.array(np.arange(1.,5.))
totals=wp.zeros(2,dtype=wp.float64)
tiled=wp.launch(pair_sum,4,inputs=[source,totals,2],block_dim=2,record_cmd=True)
rejected_edit(tiled.set_param_by_name,"width",1)
rejected_edit(tiled.set_params,[source,totals,4])
rejected_edit(tiled.set_dim,3)
tiled.launch()
np.testing.assert_array_equal(totals.numpy(),[3.,7.])
# Live structure values are read at each command launch. A captured
# graph snapshots the field bindings and retains the backing arrays.
record=Fields()
record.x=source
record.result=wp.zeros(4,dtype=wp.float64)
record.factor=wp.float64(2.)
replay=wp.launch(evaluate,4,inputs=[record,1.],record_cmd=True)
record.factor=wp.float64(3.)
saved=record.result
with wp.ScopedCapture() as first_capture:
    replay.launch()
with wp.ScopedCapture() as second_capture:
    wp.capture_launch(first_capture.graph)
    try:
        with wp.ScopedCapture():
            pass
    except NotImplementedError:
        pass
    else:
        raise AssertionError("nested recording replaced the active plan")
record.factor=wp.float64(5.)
record.result=wp.zeros(4,dtype=wp.float64)
record.x=fp32
rejected_edit(replay.launch)
record.x=wp.array(np.arange(2.,6.))
replay.launch()
np.testing.assert_array_equal(record.result.numpy(),[11.,16.,21.,26.])
replay.set_param_by_name("state",record)
replay.set_param_by_name("bias",3.)
source.fill_(5.)
wp.capture_launch(second_capture.graph)
np.testing.assert_array_equal(saved.numpy(),[16.]*4)
source.fill_(7.)
wp.capture_launch(second_capture.graph)
np.testing.assert_array_equal(saved.numpy(),[22.]*4)
np.testing.assert_array_equal(record.result.numpy(),[11.,16.,21.,26.])

state=Fields()
state.x=out
state.result=wp.empty_like(out)
state.factor=wp.float64(2.)
wp.launch(evaluate,3,inputs=[state,3.])
np.testing.assert_array_equal(state.result.numpy(),[23.,55.,21.])
stage=wp.zeros((2,2),dtype=wp.float64,device="cpu")
view=stage.numpy()
view[:]=[[1.,2.],[3.,4.]]
copied=wp.zeros((2,2),dtype=wp.float64)
wp.copy(copied,stage)
np.testing.assert_array_equal(copied.numpy(),view)
stage.zero_()
np.testing.assert_array_equal(view,np.zeros((2,2)))
stage.fill_(2.)
np.testing.assert_array_equal(view,np.full((2,2),2.))
wp.copy(stage,copied)
np.testing.assert_array_equal(view,[[1.,2.],[3.,4.]])
flat = stage.flatten()
assert flat.ptr==stage.ptr and flat.strides==(8,) and stage.strides==(16,8)
assert np.shares_memory(view,flat.numpy())
flat.numpy()[1]=11.
wp.copy(copied,stage)
np.testing.assert_array_equal(copied.numpy(),[[1.,11.],[3.,4.]])
pairs=wp.array(np.array([[1.,2.],[3.,4.]],dtype=np.float32),dtype=wp.vec2f)
rotated=wp.empty_like(pairs)
wp.launch(rotate,2,inputs=[pairs,rotated])
assert pairs.strides==(8,) and pairs.shape==(2,)
np.testing.assert_array_equal(rotated.numpy(),[[-2.,1.],[-4.,3.]])
points=np.array([[1.,-1.],[2.,3.],[5.,12.],[-3.,7.],[8.,-2.]])
transformed=wp.zeros(len(points),dtype=wp.vec2d)
wp.launch(frame_step,len(points),inputs=[wp.array(points,dtype=wp.vec2d),transformed])
answers=points.copy()
answers[0::2]*=np.array([2.,3.])
answers[1::2]=-points[1::2]*np.array([2.,4.])+points[1::2,::-1]*np.array([-1.,.5])
np.testing.assert_array_equal(transformed.numpy(),answers)
grid_data=np.arange(42,dtype=np.float64).reshape(7,3,2)
gx=wp.array(grid_data,dtype=wp.vec2d)
gy=wp.zeros((3,7),dtype=wp.vec2d)
gz=wp.zeros((4,7,3),dtype=wp.vec2d)
wp.launch(transpose_grid,(7,3),inputs=[gx,gy])
expected_grid=grid_data+np.array([7.,3.])
np.testing.assert_array_equal(gy.numpy(),np.transpose(expected_grid,(1,0,2)))
wp.launch(extract_grid,7,inputs=[gy,gz,4])
expected_volume=np.arange(1.,5.).reshape(4,1,1,1)*expected_grid
np.testing.assert_array_equal(gz.numpy(),expected_volume)
for kernel,dims,args in [
    (transpose_grid,(7,3),[gy,gx]),
    (transpose_grid,(8,3),[gx,gy]),
    (extract_grid,7,[gy,gz,5]),
    (extract_grid,7,[gy,gz,-1]),
    (extract_grid,7,[gx,gz,4]),
    (extract_grid,7,[gy,gz.reshape((3,7,4)),4]),
]:
    try:
        wp.launch(kernel,dims,inputs=args)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid record dimensions were accepted")
np.testing.assert_array_equal(gz.numpy(),expected_volume)
permuted=gz.transpose((2,0,1))
assert permuted.shape==(3,4,7) and permuted.strides==(16,336,48)
assert permuted.ptr==gz.ptr and not permuted.is_contiguous
np.testing.assert_array_equal(permuted.numpy(),np.transpose(expected_volume,(2,0,1,3)))
dense=permuted.contiguous()
assert dense.ptr!=gz.ptr and dense.is_contiguous
permuted[1].zero_()
expected_volume[:,:,1,:]=0.
np.testing.assert_array_equal(gz.numpy(),expected_volume)
assert dense.numpy()[1].any()
np.testing.assert_array_equal(permuted.transpose((1,2,0)).numpy(),expected_volume)
for axes in [(0,1),(1,1,0),(2,0,3)]:
    try:
        gz.transpose(axes)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid transpose permutation")
parent=wp.zeros((7,3),dtype=wp.vec2d)
transposed=parent.transpose()
assert transposed.strides==(16,48)
with wp.ScopedCapture() as batch_transpose:
    wp.launch(transpose_grid,(7,3),inputs=[gx,transposed])
prior_stats=wp.device_stats()
wp.capture_launch(batch_transpose.graph)
wp.capture_launch(batch_transpose.graph)
after_stats=wp.device_stats()
if not wp.get_device().is_cpu:
    for key in ("d2h_bytes","h2d_bytes"):
        assert prior_stats[key]==after_stats[key]
np.testing.assert_array_equal(parent.numpy(),expected_grid)
if wp.get_device().is_cpu:
    transposed.numpy()[2,0]=[77.,98.]
    np.testing.assert_array_equal(parent.numpy()[0,2],[77.,98.])
    transposed[0].zero_()
    np.testing.assert_array_equal(parent.numpy()[:,0],np.zeros((7,2)))
first_config,second_config=Update(),Update()
assert first_config.partial==0 and not first_config.active
assert first_config.history is not second_config.history
assert first_config.history.previous is None and first_config.history.rounding==0.
first_config.history.marker[1]=1.
assert second_config.history.marker[1]==0.
history_out=wp.zeros(3,dtype=wp.float64)
wp.launch(with_optional_history,3,inputs=[first_config,0,history_out])
first_config.history.enabled=1
wp.launch(with_optional_history,3,inputs=[first_config,1,history_out])
assert second_config.history.enabled==0
for missing in [None,wp.zeros(2,dtype=wp.float64)]:
    first_config.history.previous=missing
    try:
        wp.launch(with_optional_history,3,inputs=[first_config,0,history_out])
    except ValueError:
        pass
    else:
        raise AssertionError("required history was missing")
    np.testing.assert_array_equal(history_out.numpy(),[0.,0.,0.])
first_config.history.previous=wp.array([1.,2.,3.],dtype=wp.float64)
first_config.history.rounding=.5
wp.launch(with_optional_history,3,inputs=[first_config,0,history_out])
np.testing.assert_array_equal(history_out.numpy(),[1.5,2.5,3.5])
block_x=wp.array([1.,2.,3.,4.,5.],dtype=wp.float64)
block_y=wp.zeros(3,dtype=wp.vec2d)
wp.launch(split_block,3,inputs=[block_x,block_y,3])
np.testing.assert_array_equal(block_y.numpy(),[[7.,26.],[7.,29.],[3.,11.]])
for step in (0,-1):
    try:
        wp.launch(split_block,3,inputs=[block_x,block_y,step])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid forwarded range step")
np.testing.assert_array_equal(block_y.numpy(),[[7.,26.],[7.,29.],[3.,11.]])
strided_sum=wp.zeros(3,dtype=wp.float64)
wp.launch(step_by_shape,3,inputs=[block_x,wp.zeros((3,2),dtype=wp.vec2d),strided_sum])
np.testing.assert_array_equal(strided_sum.numpy(),[5.,7.,3.])
try:
    wp.launch(step_by_shape,3,inputs=[block_x,wp.zeros((0,2),dtype=wp.vec2d),strided_sum])
except ValueError:
    pass
else:
    raise AssertionError("zero-length dimension used as step")
np.testing.assert_array_equal(strided_sum.numpy(),[5.,7.,3.])
keys_for_return=wp.array([0,1,2,6,10,14,16,21,-3],dtype=wp.int32)
values_for_return=wp.zeros(9,dtype=wp.int32)
wp.launch(call_returning_helpers,9,inputs=[keys_for_return,values_for_return])
np.testing.assert_array_equal(values_for_return.numpy(),[41,39,83,79,91,95,79,79,39])

tuple_answers=wp.zeros(9,dtype=wp.float64)
wp.launch(read_pair,9,inputs=[keys_for_return,tuple_answers])
np.testing.assert_array_equal(tuple_answers.numpy(),[11,13,15,-3,-3,-3,-3,-3,-3])
@wp.struct
class Correction:
    active: int
    table: wp.array(dtype=wp.float64)
@wp.struct
class Batch:
    columns: int
    levels: int
    config: Correction
@wp.func
def batch_sum(worker:int,step:int,skip:int,params:Batch,out:wp.array(dtype=wp.float64)):
    count=params.columns*params.levels
    total=wp.float64(0.)
    for row in range(worker,count,step):
        if skip==0 and params.config.active!=0:
            total+=params.config.table[row]
    out[worker]=total
@wp.kernel
def strided_read(params:Batch,skip:int,workers:int,out:wp.array(dtype=wp.float64)):
    batch_sum(wp.tid(),workers,skip,params,out)

params=Batch()
params.columns=3
params.levels=5
stride_result=wp.zeros(4,dtype=wp.float64)
assert strided_read.execution_mode=="standard"
wp.launch(strided_read,4,inputs=[params,0,4,stride_result])
params.config.active=1
wp.launch(strided_read,4,inputs=[params,1,4,stride_result])
np.testing.assert_array_equal(stride_result.numpy(),np.zeros(4))
for columns,levels,size in [(3,5,-1),(3,5,14),(-1,5,15),(65536,65536,15)]:
    params.columns=columns
    params.levels=levels
    if size>=0:
        params.config.table=wp.array(np.arange(size),dtype=wp.float64)
    try:
        wp.launch(strided_read,4,inputs=[params,0,4,stride_result])
        raise AssertionError("unsafe strided input")
    except (RuntimeError,ValueError):
        pass
    np.testing.assert_array_equal(stride_result.numpy(),np.zeros(4))
params.columns=3
params.levels=5
wp.launch(strided_read,4,inputs=[params,0,4,stride_result])
np.testing.assert_array_equal(stride_result.numpy(),[24.,28.,32.,21.])
levels_tree=wp.array([0,1,2,3,4,5,6,7,16,31,32,99],dtype=wp.int32)
totals_tree=wp.zeros(12,dtype=wp.int32)
wp.launch(count_leaves,12,inputs=[levels_tree,totals_tree])
np.testing.assert_array_equal(totals_tree.numpy(),[1,2,4,8,16,32,64,-11,-11,-11,-7,-7])
table=wp.zeros(7,dtype=wp.float64)
wp.launch(prec,1,inputs=[table])
x=table.numpy().copy()
y=np.array([0.019855071751231912,0.83641095213374852,1.e-13/512.,64.*2.220446049250313e-16,1.e-6,0.1,np.nan])
y[2]=np.float32(y[2])
np.testing.assert_array_equal(x,y)
grid_values=np.arange(24,dtype=np.int32).reshape((3,8))
table_input=wp.array(grid_values,dtype=wp.int32)
table_output=wp.zeros(14,dtype=wp.int32)
wp.launch(summary,5,inputs=[table_input,3,table_output])
wp.launch(shifted_summary,3,inputs=[table_input,3,table_output])
np.testing.assert_array_equal(table_output.numpy(),[24,27,30,33,36,39,66,42,75,45,81,39,42,45])
for step,count,dims,limit,rows in [
    (summary,6,(3,8),14,3),(summary,5,(3,7),14,3),
    (summary,5,(3,8),10,3),(summary,5,(3,8),14,4),
    (shifted_summary,4,(3,9),14,3),(shifted_summary,4,(3,8),15,3),
    (shifted_summary,3,(3,8),14,-3),
]:
    totals_bad=wp.zeros(limit,dtype=wp.int32)
    totals_bad.fill_(-33)
    try:
        wp.launch(step,count,inputs=[wp.zeros(dims,dtype=wp.int32),rows,totals_bad])
    except ValueError:
        pass
    else:
        raise AssertionError("unverified summary indexing")
    np.testing.assert_array_equal(totals_bad.numpy(),[-33]*limit)
blockview=BlockView()
blockview.width=7
blockview.height=5
neighbours=np.array([[-1,1],[0,2],[1,3],[2,4],[3,5],[4,6],[5,-1]],np.int32)
blockview.links=wp.array(neighbours,dtype=wp.int32)
coefficients=np.ones((7,5,2),np.float64)
coefficients[:,:,1]=.5
blockview.coefficients=wp.array(coefficients,dtype=wp.vec2d)
reference_values=np.arange(35,dtype=np.float64)
blockview.values=wp.array(reference_values.copy(),dtype=wp.float64)
even_columns=wp.array([6,2,4,0],dtype=wp.int32)
wp.launch(selected_columns,4,inputs=[even_columns,blockview])
for col_id in [6,2,4,0]:
    for layer_id in range(5):
        for adjacent in neighbours[col_id]:
            if adjacent>=0:
                reference_values[7*layer_id+col_id]+=reference_values[7*layer_id+adjacent]
    for layer_id in [3,2,1,0]:
        reference_values[7*layer_id+col_id]+=.5*reference_values[7*layer_id+col_id+7]
np.testing.assert_array_equal(blockview.values.numpy(),reference_values)
for invalid in [[2,3],[6,7],[4,4],[1,-2]]:
    try:
        wp.launch(selected_columns,2,inputs=[wp.array(invalid,dtype=wp.int32),blockview])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid column selection")
    np.testing.assert_array_equal(blockview.values.numpy(),reference_values)
neighbours[6,0]=2
wp.copy(blockview.links,wp.array(neighbours,dtype=wp.int32))
try:
    wp.launch(selected_columns,4,inputs=[even_columns,blockview])
except ValueError:
    pass
else:
    raise AssertionError("stale proof on a changed line table")
np.testing.assert_array_equal(blockview.values.numpy(),reference_values)
rows_split=np.arange(33,dtype=np.int32).reshape((11,3))
input_split=wp.array(rows_split,dtype=wp.int32)
output_split=wp.zeros((4,3,3),dtype=wp.int32)
wp.launch(transpose_chunks,11,inputs=[input_split,4,output_split])
answer_split=np.zeros((4,3,3),dtype=np.int32)
for i in range(11):
    answer_split[i%4,i//4]=rows_split[i]+rows_split[i%4]
np.testing.assert_array_equal(output_split.numpy(),answer_split)
for columns,layer_count,stride,count in [(3,3,4,11),(4,2,4,11),(4,3,0,11),(4,3,-2,11),(4,3,4,12)]:
    short_split=wp.zeros((columns,layer_count,3),dtype=wp.int32)
    try:
        wp.launch(transpose_chunks,count,inputs=[input_split,stride,short_split])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted incomplete split grid")
    np.testing.assert_array_equal(short_split.numpy(),np.zeros((columns,layer_count,3),dtype=np.int32))
if wp.get_device().supports_int16:
    negatives=np.array([-32768,-199,-1,0,1,256,32767],np.int16)
    first_short=wp.array(negatives,dtype=wp.int16)
    rhs_short=wp.array(negatives[::-1].astype(np.int32),dtype=wp.int32)
    lanes_short=wp.zeros((7,2),dtype=wp.vec2s)
    expanded_short=wp.zeros(7,dtype=wp.int32)
    wp.launch(short_vectors,7,inputs=[first_short,rhs_short,lanes_short])
    wp.launch(expand_shorts,7,inputs=[lanes_short,expanded_short])
    np.testing.assert_array_equal(lanes_short.numpy()[:,0],np.column_stack((negatives,negatives[::-1])))
    np.testing.assert_array_equal(lanes_short.numpy()[:,1],np.column_stack((np.arange(7)-5,np.arange(7)+12)))
    np.testing.assert_array_equal(expanded_short.numpy(),negatives.astype(np.int32)-negatives[::-1])
    assert lanes_short.strides==(8,4) and lanes_short.numpy().dtype==np.int16
else:
    try:
        wp.zeros((2,3),dtype=wp.vec2s)
    except ValueError as failed:
        assert "16-bit" in str(failed)
    else:
        raise AssertionError("unsupported signed 16-bit storage accepted")
if wp.get_device().supports_uint16:
    raw=np.array([0,1,255,256,32767,32768,65535],dtype=np.uint16)
    paths=wp.array(raw,dtype=wp.uint16)
    codes16=wp.empty(7,dtype=wp.uint16)
    decoded=wp.zeros(7,dtype=wp.int32)
    wp.launch(paths16,7,inputs=[paths,codes16,decoded])
    expected=raw^np.uint16(32768)
    np.testing.assert_array_equal(codes16.numpy(),expected)
    np.testing.assert_array_equal(decoded.numpy(),expected)
    assert paths.strides==(2,) and paths.numpy().dtype==np.uint16
    wp.copy(paths,wp.clone(codes16))
    np.testing.assert_array_equal(paths.numpy(),expected)
    paths.fill_(65001)
    np.testing.assert_array_equal(paths.numpy(),np.full(7,65001,dtype=np.uint16))
else:
    try:
        wp.zeros(7,dtype=wp.uint16)
    except ValueError as failed:
        assert "16-bit" in str(failed)
    else:
        raise AssertionError("unsupported uint16 storage accepted")
if wp.get_device().supports_uint8:
    offs=wp.array([0,2,2,5],dtype=wp.int32)
    rows=wp.array([3,4,0,2,1],dtype=wp.int32)
    tags=wp.array(np.array([0,1,2,0,1],np.uint8),dtype=wp.uint8)
    lanes_out=wp.zeros(5,dtype=wp.float64)
    shifted=wp.zeros((3,3),dtype=wp.int32)
    wp.launch(mapped_lanes,3,inputs=[offs,rows,tags,lanes_out,1,shifted])
    np.testing.assert_array_equal(lanes_out.numpy(),[2,12,22,0,10])
    np.testing.assert_array_equal(shifted.numpy(),[[1,3,5],[11,13,15],[21,23,25]])
    missing=wp.empty(0,dtype=wp.int32)
    wp.launch(mapped_lanes,3,inputs=[missing,missing,wp.empty(0,dtype=wp.uint8),lanes_out,0,shifted])
    lanes_out.fill_(-9.)
    shifted.fill_(-9)
    for invalid in [
        [missing,rows,tags,lanes_out,1,shifted],
        [offs,wp.array([3,4,0,2,3],dtype=wp.int32),tags,lanes_out,1,shifted],
        [offs,rows,wp.empty(0,dtype=wp.uint8),lanes_out,1,shifted],
        [offs,rows,tags,lanes_out,1,wp.zeros((3,2),dtype=wp.int32)],
    ]:
        try:
            wp.launch(mapped_lanes,3,inputs=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid segmented mapping accepted")
    tags.fill_(3)
    try:
        wp.launch(mapped_lanes,3,inputs=[offs,rows,tags,lanes_out,1,shifted])
    except ValueError as error:
        assert "component selector" in str(error)
    else:
        raise AssertionError("invalidated byte map accepted")
    np.testing.assert_array_equal(lanes_out.numpy(),[-9]*5)
    np.testing.assert_array_equal(shifted.numpy(),[[-9]*3]*3)
    codes=np.array([0,127,1,255,2,0,5],np.uint8)
    flags=wp.array(codes,dtype=wp.uint8)
    values=wp.zeros(7,dtype=wp.float64)
    wp.launch(select_flag,7,inputs=[flags,values])
    np.testing.assert_array_equal(values.numpy(),codes)
    assert flags.strides==(1,) and flags.numpy().dtype==np.uint8
    wp.copy(flags,wp.clone(flags))
    flags.fill_(200)
    np.testing.assert_array_equal(flags.numpy(),np.full(7,200,dtype=np.uint8))
scattered=wp.zeros_like(rotated)
wp.launch(move_vectors,2,inputs=[pairs,scattered,wp.array([1,0],dtype=wp.int32)])
np.testing.assert_array_equal(scattered.numpy(),[[3.,4.],[1.,2.]])
for bad_map in [[1,1],[0,2]]:
    try:
        wp.launch(move_vectors,2,inputs=[pairs,scattered,wp.array(bad_map,dtype=wp.int32)])
    except ValueError:
        pass
    else:
        raise AssertionError("bad vector scatter map accepted")
    np.testing.assert_array_equal(scattered.numpy(),[[3.,4.],[1.,2.]])
scratch=wp.clone(rotated)
wp.launch(combine,2,inputs=[pairs,scratch])
np.testing.assert_array_equal(scratch.numpy(),[[-4.,-3.],[-10.,-5.]])
scratch=wp.clone(pairs)
wp.launch(nested,2,inputs=[scratch])
np.testing.assert_array_equal(scratch.numpy(),[[2.,3.],[-2.,4.]])
wp.copy(pairs,rotated,dest_offset=1,count=1)
np.testing.assert_array_equal(pairs.numpy(),[[1.,2.],[-2.,1.]])
v=wp.array([[0.,1.,2.],[np.nan,3.,4.],[1.,-np.inf,2.],[1.,np.inf,np.nan]],dtype=wp.vec3d)
for length in (1,2,3):
    state_short=wp.zeros(length,dtype=wp.float64)
    classification=wp.zeros(4,dtype=wp.int32)
    wp.launch(summarize_vector,4,inputs=[v,classification,state_short])
    np.testing.assert_array_equal(classification.numpy(),[1,2,4,6])
    np.testing.assert_array_equal(state_short.numpy(),[4.,0.,3.][:length])
aliased=wp.zeros(61,dtype=wp.float64)
original_view=aliased.numpy()
before=wp.device_stats()
ids=aliased.view(dtype=wp.vec2i)
assert ids.ptr==aliased.ptr and ids.strides==(8,)
wp.launch(store_pair,61,inputs=[ids])
after=wp.device_stats()
for key in ("h2d_bytes","d2h_bytes","synchronizations","d2d_bytes"):
    assert after[key]==before[key]
if not wp.get_device().is_cpu:
    assert after["allocations"]==before["allocations"]
index=np.arange(61,dtype=np.int32)
expected_ids=np.stack([index,-2-index],axis=1)
np.testing.assert_array_equal(aliased.numpy().view(np.int32).reshape((-1,2)),expected_ids)
np.testing.assert_array_equal(ids.numpy(),expected_ids)
saved_ids=wp.clone(ids)
aliased.fill_(2.)
np.testing.assert_array_equal(ids.numpy(),np.full(61,2.).view(np.int32).reshape((-1,2)))
if wp.get_device().is_cpu:
    np.testing.assert_array_equal(original_view,np.full(61,2.))
    ids.numpy()[:]=expected_ids
    np.testing.assert_array_equal(aliased.numpy().view(np.int32),expected_ids.ravel())
ids.zero_()
wp.copy(ids,saved_ids)
np.testing.assert_array_equal(ids.numpy(),expected_ids)
components=ids.view(dtype=wp.int32)
assert components.shape==(61,2) and components.strides==(8,4)
np.testing.assert_array_equal(components.numpy(),expected_ids)
np.testing.assert_array_equal(components.view(wp.vec2i).numpy(),expected_ids)
storage=wp.array(np.arange(17,dtype=np.float64))
section=storage[1:16].reshape((5,3))
triples=section.view(wp.vec3d)
assert triples.shape==(5,) and triples.strides==(24,) and triples.ptr==section.ptr
assert triples[1:].ptr==storage[4:].ptr
assert storage[1:4].view(wp.vec3d).shape==(1,)
assert not wp.get_device().is_capturing
every_other=triples[::2]
with wp.ScopedCapture() as packed_views:
    assert wp.get_device().is_capturing
    every_other.zero_()
assert not wp.get_device().is_capturing
wp.capture_launch(packed_views.graph)
expected=np.arange(17,dtype=np.float64)
expected[1:16].reshape(5,3)[::2]=0.
np.testing.assert_array_equal(storage.numpy(),expected)
np.testing.assert_array_equal(triples.view(wp.float64).numpy(),expected[1:16].reshape(5,3))
for invalid in (section,storage[1:11:2]):
    try:
        invalid.view(wp.vec2d)
        raise AssertionError("incompatible vector shape accepted")
    except ValueError:
        pass
@wp.kernel
def update_rows(x:wp.array(dtype=wp.float64),y:wp.array(dtype=wp.float64)):
    i=wp.tid()
    y[i]+=x[i]
    x[i]*=wp.float64(2.)

table=wp.array(np.arange(15,dtype=np.float64).reshape(3,5))
first=table[0]
last=table[-1]
assert last.ptr==table[2].ptr and first.ptr!=last.ptr
with wp.ScopedCapture() as row_plan:
    wp.launch(update_rows,5,inputs=[first,last])
before=wp.device_stats()
wp.capture_launch(row_plan.graph)
wp.capture_launch(row_plan.graph)
if not wp.get_device().is_cpu:
    after=wp.device_stats()
    assert after["d2h_bytes"]==before["d2h_bytes"] and after["h2d_bytes"]==before["h2d_bytes"]
np.testing.assert_array_equal(table.numpy(),[[0.,4.,8.,12.,16.],[5.,6.,7.,8.,9.],[10.,14.,18.,22.,26.]])
overlap=table.flatten()[2:7]
rejected_edit(wp.launch,update_rows,5,[first,overlap])
np.testing.assert_array_equal(overlap.numpy(),[8.,12.,16.,5.,6.])
middle=table[1:3][0]
if wp.get_device().is_cpu:
    mirror=table.numpy()
    middle.numpy()[1:]=.125
    np.testing.assert_array_equal(mirror[1],[5.,.125,.125,.125,.125])
    mirror[2]=11.
    np.testing.assert_array_equal(last.numpy(),np.full(5,11.))
middle.assign(np.arange(5,dtype=np.float64)+4)
np.testing.assert_array_equal(table.numpy()[1],np.arange(5)+4)
assert table[3:].shape==(0,5)
np.testing.assert_array_equal(table[::2].numpy(),table.numpy()[::2])
try:
    table[::-1]
except NotImplementedError:
    pass
else:
    raise AssertionError("negative strides should fail")
assert wp.__version__=="1.17.0" and "Rust" in wp.__implementation__
from warp.optim.linear import GMRES
from warp._src.optim.linear import _gmres_update_x_kernel
for unavailable in (GMRES,_gmres_update_x_kernel):
    try:
        unavailable()
    except NotImplementedError:
        pass
    else:
        raise AssertionError("private optimizer must fail explicitly")

raw=np.arange(20,dtype=np.float64).reshape(4,5)
on_device=wp.array(raw[:,::2])
before=wp.device_stats()
reshaped=on_device.reshape((2,6))
line=reshaped.flatten()
after=wp.device_stats()
assert before==after and line.ptr==on_device.ptr
np.testing.assert_array_equal(line.numpy(),raw[:,::2].ravel())
line.fill_(9.)
np.testing.assert_array_equal(on_device.numpy(),np.full((4,3),9.))
try:
    line.reshape((4,4))
except ValueError:
    pass
else:
    raise AssertionError("invalid reshape")
assert wp.types.vector(3,wp.float64).itemsize==24
before=wp.device_stats()
buf=wp.empty(11,dtype=wp.float32)
buf.fill_(-1.)
other=wp.empty_like(buf)
other.zero_()
wp.copy(other,buf,dest_offset=1,src_offset=3,count=7)
saved=wp.clone(other)
buf.assign(saved)
after=wp.device_stats()
assert after["d2h_bytes"]==before["d2h_bytes"] and after["h2d_bytes"]==before["h2d_bytes"]
assert after["synchronizations"]==before["synchronizations"]
if not wp.get_device().is_cpu:
    assert after["d2d_bytes"]-before["d2d_bytes"]==4*(7+11+11)
np.testing.assert_array_equal(buf.numpy(),[0.]+[-1.]*7+[0.]*3)
assert wp.zeros((0,7),dtype=wp.int32).numpy().shape==(0,7)
flag=wp.zeros(1,dtype=wp.int32)
item=wp.zeros(3,dtype=wp.float64)
final=wp.zeros_like(item)
wp.load_module(module=__name__,block_dim=1)
flag.fill_(3)
recorded=[]
def countdown(counter):
    recorded.append(1)
    wp.launch(tick,1,inputs=[counter])
wp.start_kernel_trace()
with wp.ScopedCapture() as loop:
    wp.capture_while(flag,while_body=countdown,counter=flag)
assert len(recorded)==1 and int(flag.numpy()[0])==3 and not wp.stop_kernel_trace()
wp.start_kernel_trace()
wp.capture_launch(loop.graph)
wp.capture_launch(loop.graph)
trace=wp.stop_kernel_trace()
assert len(recorded)==1 and int(flag.numpy()[0])==0
assert len(trace)==1 and trace[0]["name"]=="tick" and trace[0]["launches"]==3
with wp.ScopedCapture() as body:
    wp.launch(tick,1,inputs=[flag])
with wp.ScopedCapture() as from_graph:
    wp.capture_while(flag,body.graph)
flag.fill_(17)
before=wp.device_stats()
wp.capture_launch(from_graph.graph)
after=wp.device_stats()
assert int(flag.numpy()[0])==0
if wp.get_device().is_vulkan:
    batch=8
    status=wp.tuning_profile()
    if status["enabled"] and status["fixed"] is None:
        for choice in status["profile"]["choices"]:
            workload=choice["workload"]
            if workload["family"]=="graph" and workload["size"]=="tiny":
                batch=choice["strategy"]["batch"]
    reads=(17+batch-1)//batch
    assert after["d2h_bytes"]-before["d2h_bytes"]==4*reads,(before,after)
    assert after["indirect_submissions"]-before["indirect_submissions"]==reads*batch
    assert after["predicate_dispatches"]-before["predicate_dispatches"]==reads*batch
    assert after["scratch_hits"]-before["scratch_hits"]<=2
    import os
    os.environ["GPU_EXECUTION_INDIRECT"]="off"
    try:
        flag.fill_(2)
        wp.capture_launch(from_graph.graph)
        assert int(flag.numpy()[0])==0
        assert wp.device_stats()["predicate_dispatches"]==after["predicate_dispatches"]
    finally:
        del os.environ["GPU_EXECUTION_INDIRECT"]

@wp.kernel
def add_gate(cells:wp.array(dtype=int),delta:int):
    i=wp.tid()
    cells[i]+=delta
marker=wp.zeros(131,dtype=wp.int32)
def if_enabled():
    wp.launch(tick,1,inputs=[flag])
    wp.launch(add_gate,131,inputs=[marker,7])
def if_disabled():
    wp.launch(add_gate,131,inputs=[marker,-3])
with wp.ScopedCapture() as indirect_plan:
    wp.capture_if(flag,if_enabled,if_disabled)
flag.fill_(1)
before=wp.device_stats()
wp.capture_launch(indirect_plan.graph)
wp.capture_launch(indirect_plan.graph)
after=wp.device_stats()
if wp.get_device().is_vulkan:
    assert after["d2h_bytes"]==before["d2h_bytes"],(before,after)
    assert after["indirect_submissions"]-before["indirect_submissions"]==6
np.testing.assert_array_equal(marker.numpy(),np.full(131,4))
assert int(flag.numpy()[0])==0
flag.fill_(2)
wp.capture_while(flag,while_body=countdown,counter=flag)
assert len(recorded)==3 and int(flag.numpy()[0])==0
command=wp.launch(evaluate,3,inputs=[state,1.],record_cmd=True)
command.set_param_by_name("bias",4.)
def take(dest):
    command.launch()
    wp.copy(dest, state.result)
def skip(dest):
    dest.fill_(-3.)
with wp.ScopedCapture(force_module_load=True) as capture:
    item.zero_()
    wp.capture_if(condition=flag, on_true=take, on_false=skip, dest=item)
    final.assign(item)
command.set_param_at_index(1,7.)
np.testing.assert_array_equal(final.numpy(),[0.]*3)
wp.capture_launch(graph=capture.graph)
np.testing.assert_array_equal(final.numpy(),[-3.]*3)
flag.fill_(1)
before=wp.device_stats()
wp.capture_launch(capture.graph)
after=wp.device_stats()
if not wp.get_device().is_cpu:
    assert after["d2h_bytes"]-before["d2h_bytes"]==4
np.testing.assert_array_equal(final.numpy(),[24.,56.,22.])
command.launch()
np.testing.assert_array_equal(state.result.numpy(),[27.,59.,25.])
try:
    with wp.ScopedCapture():
        item.numpy()
except NotImplementedError:
    pass
else:
    raise AssertionError("host read ran inside capture")
with wp.ScopedCapture() as outer:
    wp.capture_launch(capture.graph)
    wp.copy(item,final)
wp.capture_launch(outer.graph)
np.testing.assert_array_equal(item.numpy(),[24.,56.,22.])
if wp.get_device().is_vulkan:
    import os
    norm_value=wp.zeros(1,dtype=wp.float64)
    # Repeated reads share one fence. Snapshots are private copies.
    flag.fill_(5)
    norm_value.fill_(2.25)
    for _ in range(2):
        assert flag.numpy()[0]==5 and norm_value.numpy()[0]==2.25
    flag.fill_(6)
    norm_value.fill_(-7.5)
    before=wp.device_stats()
    first=flag.numpy()
    first[0]=0
    assert norm_value.numpy()[0]==-7.5
    after=wp.device_stats()
    policy=wp.tuning_profile()
    tuned=policy["enabled"] and policy["fixed"] is None and any(
        row["workload"]["family"]=="readback" and row["workload"]["precision"]=="f64"
        and row["strategy"]["items"]==2 for row in policy["profile"]["choices"])
    mode=os.environ.get("GPU_EXECUTION_PAIRED_READS","auto")
    expected=1 if mode=="on" or (mode=="auto" and tuned) else 2
    assert after["synchronizations"]-before["synchronizations"]==expected,(before,after)
    assert after["paired_readbacks"]-before["paired_readbacks"]==2-expected
    assert after["d2h_bytes"]-before["d2h_bytes"]==12
    assert flag.numpy()[0]==6
    norm_value.reshape((1,1)).fill_(8.5)
    assert norm_value.numpy()[0]==8.5
    # Mutate the second buffer via graph replay.
    norm_input=wp.array(np.array([9.]),dtype=wp.float64)
    with wp.ScopedCapture() as norm_graph:
        wp.launch(norm,1,inputs=[norm_input],outputs=[norm_value])
    flag.fill_(4)
    for _ in range(2):
        assert flag.numpy()[0]==4 and norm_value.numpy()[0]==8.5
    assert flag.numpy()[0]==4
    wp.capture_launch(norm_graph.graph)
    assert norm_value.numpy()[0]==3.
try:
    wp.launch(scatter,dim=1,inputs=[])
except NotImplementedError as err:
    assert 'scatter' in str(err)
else:
    raise AssertionError('unsupported kernel was dispatched')
"#;

#[test]
#[ignore = "requires a Python host with NumPy and a Rust compiler"]
fn isolated_extension_recognizes_only_the_compiled_program() {
    let root = std::env::temp_dir().join(format!("warp-bridge-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let script = root.join("main.py");
    let module = root.join("ext");
    let other = root.join("external.py");
    let leaf = root.join("imported_leaf.py");
    fs::write(&leaf, LEAF).unwrap();
    fs::write(&other, DEPENDENCY).unwrap();
    fs::write(&script, APPLICATION).unwrap();
    let device = std::env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let feature = warp_import::build_backend(&device).unwrap();
    let build = Command::new(env!("CARGO_BIN_EXE_warp-import"))
        .arg("build")
        .env("WARP_ORDERED", "1")
        .arg(&script)
        .arg(&module)
        .arg(feature)
        .status()
        .unwrap();
    assert!(build.success());
    let run = || {
        Command::new(std::env::var_os("WARP_TEST_PYTHON").unwrap_or_else(|| "python3".into()))
            .arg("-B")
            .arg(&script)
            .env("PYTHONPATH", &module)
            .env("GPU_EXECUTION_DEVICE", &device)
            .output()
            .unwrap()
    };
    let good = run();
    assert!(
        good.status.success(),
        "{}",
        String::from_utf8_lossy(&good.stderr)
    );
    fs::write(&script, APPLICATION.replace("_WIDTH = 4", "_WIDTH = 3")).unwrap();
    let changed = run();
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("source is new or changed"));
    fs::write(
        &script,
        APPLICATION.replace("return wp.sqrt(x)", "return wp.abs(x)"),
    )
    .unwrap();
    let changed = run();
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("source is new or changed"));
    fs::write(&script, APPLICATION).unwrap();
    fs::write(&leaf, LEAF.replace("0.0", "2.0")).unwrap();
    let changed = run();
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("source is new or changed"));
    fs::write(&leaf, LEAF).unwrap();
    fs::write(
        other,
        DEPENDENCY.replace("wp.constant(3)", "wp.constant(5)"),
    )
    .unwrap();
    let changed = run();
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("source is new or changed"));
    fs::remove_dir_all(root).unwrap();
}
