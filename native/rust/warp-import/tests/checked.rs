// SPDX-License-Identifier: AGPL-3.0-only
//! Opt-in dynamic dispatch must preserve invocation and memory semantics.
use std::{fs, path::Path, process::Command};
const SOURCE: &str = r#"
import warp as wp
import numpy as np
wp.init()

from typing import Any

@wp.struct
class Selection:
    offset:int
    indices:wp.array(dtype=int)

@wp.struct
class Similar:
    offset:int
    indices:wp.array(dtype=int)

def register(fn, *, indirect=False):
    base=wp.kernel(fn)
    primary=wp.overload(base, {"source":wp.array(dtype=int)})
    if indirect:
        primary.mapped=wp.overload(base, {"source":Selection})
    return primary

def mapped_kernel(fn):
    return register(fn,indirect=True)

@wp.func
def resolve(i:int,source:wp.array(dtype=int)):
    return source[i]

@wp.func
def resolve(i:int,source:Selection):
    return source.offset+source.indices[i]

@mapped_kernel
def visit(source:Any,out:wp.array(dtype=int)):
    i=wp.tid()
    out[i]=resolve(i,source)

@wp.func_native("""
    int* slot = nums.data + (front ? 0 : 1);
    return wp::atomic_add(slot, 1);
""")
def reserve(nums:wp.array(dtype=int),front:bool)->int:
    pass

@wp.kernel
def split_queue(nums:wp.array(dtype=int), ids:wp.array(dtype=int), norms:wp.array(dtype=wp.float64)):
    i=wp.tid()
    left=i%2==0
    pos=reserve(nums,left)
    if not left:
        pos=ids.shape[0]-1-pos
    ids[pos]=i
    q=wp.vec2d(wp.float64(3.),wp.float64(4.))
    norms[i]=wp.length(q)+wp.length_sq(q)+wp.float64(wp.pow(wp.float32(4.),wp.float32(0.5)))

@wp.kernel
def strided_queue(order:wp.array(dtype=int), dst:wp.array(dtype=int), stride:int, stall:int):
    worker=wp.tid()
    for index in range(worker,order.shape[0],stride):
        dst[order[index]+1-1]=index
        while stall==index:
            dst[order[index]+1-1]=0

@wp.kernel
def classify_entries(ids:wp.array(dtype=int), flags:wp.array(dtype=wp.uint8),
                     counts:wp.array(dtype=int), values:wp.array(dtype=wp.float64),
                     peak:wp.array(dtype=wp.float64), stride:int, shift:int):
    for slot in range(wp.tid(),ids.shape[0],stride):
        key=ids[slot]
        code=(1<<shift) ^ (key & 3)
        if key%3==0:
            counts[key]=counts[key]+code
            flags[key]=wp.uint8(code)
        else:
            counts[key]=counts[key]-code
            flags[key]=wp.uint8(1)
        values[key]+=wp.float64(counts[key])+wp.float64(flags[key])
        wp.atomic_max(peak,0,values[key])

@wp.kernel
def gather_balance(ids:wp.array(dtype=int), data:wp.array(dtype=wp.float64),
                   total:wp.array(dtype=wp.float64), output:wp.array(dtype=wp.float64),
                   rounds:int, bad:int):
    i=wp.tid()
    j=ids[i]
    v=output[j]+total[3]
    for k in range(rounds):
        if k&1==0:
            v+=wp.float64(0.25)*data[(j+k)%data.shape[0]]
        else:
            v-=wp.float64(0.5)*data[(j+k)%data.shape[0]]
    output[j]=v
    wp.atomic_add(total,0,v)
    wp.atomic_min(total,1,v)
    wp.atomic_max(total,2,v)
    if bad==i:
        output[0]=output[j]

@wp.kernel
def successive_writes(ids:wp.array(dtype=int),left:wp.array(dtype=wp.float64),right:wp.array(dtype=wp.float64)):
    i=wp.tid()
    j=ids[i]+1-1
    left[j]+=wp.float64(1.)
    right[i]+=left[j]

@wp.kernel
def atomic_queue(flags:wp.array(dtype=int), ids:wp.array(dtype=int), which:int):
    if flags[0]==0 or flags[2]>which:
        return
    i=wp.tid()
    ids[wp.atomic_add(flags,1,1)]=i

@wp.kernel
def segmented_cap(x:wp.array(dtype=wp.float64), rows:wp.array(dtype=int),
                   budget:wp.array(dtype=wp.float64), lanes:int):
    i=wp.tid()
    k=rows[i]
    limit=x[k]
    debit=x[k]*wp.float64(2.)
    if lanes>1:
        limit=wp.tile_min(wp.tile(limit))[0]
        debit=wp.tile_sum(wp.tile(debit))[0]
    if i%lanes==0:
        wp.atomic_min(budget,0,limit)
        wp.atomic_add(budget,1,debit)

@wp.kernel
def process_vectors(order:wp.array(dtype=int), source:wp.array(dtype=wp.vec3d),
                    out:wp.array(dtype=wp.vec3d), stride:int):
    worker=wp.tid()
    for index in range(worker,order.shape[0],stride):
        key=order[index]
        out[key]=out[key]+source[key]

@wp.kernel
def process_list(order:wp.array(dtype=int), totals:wp.array(dtype=wp.float64),
                 visits:wp.array(dtype=int), stop:int, stride:int):
    worker=wp.tid()
    for index in range(worker,stop,stride):
        j=order[index]
        if j>=0:
            totals[j]+=wp.float64(index+1)
            visits[j]+=1

@wp.kernel
def leader_and_grid(flags:wp.array(dtype=int), out:wp.array(dtype=int)):
    i=wp.tid()
    if i==0:
        flags[1]=3
    out[i]=i+1

@wp.kernel
def optional_tables(gate:wp.array(dtype=int), extra:wp.array(dtype=int), out:wp.array(dtype=int)):
    out[0]=9
    if gate.shape[0]!=0:
        extra[1]=7
        gate[0]=2

@wp.kernel
def matrix_gather(x:wp.array(dtype=wp.float64), row:wp.array(dtype=int),
                  nodes:wp.array2d(dtype=wp.vec3i), weights:wp.array2d(dtype=wp.vec3d),
                  y:wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    for axis in range(3):
        j=nodes[i,axis]
        w=weights[i,axis]
        v=wp.float64(0.)
        if j[0]>=0:
            for k in range(3):
                if k!=1 or w[k]!=wp.float64(0.):
                    v+=w[k]*x[j[k]]
        y[row[i],axis]=v

@wp.struct
class MappedPlane:
    rows:wp.array(dtype=int)
    columns:int
    data:wp.array(dtype=wp.float64)

@wp.kernel
def mapped_update(dst:MappedPlane, source:MappedPlane, weight:wp.float64):
    worker=wp.tid()
    layer=worker//dst.rows.shape[0]
    col=dst.rows[worker%dst.rows.shape[0]]
    parent=source.rows[col]
    dst.data[layer*dst.columns+col]+=weight*source.data[layer*source.columns+parent]

def configured(bits):
    return wp.float64 if bits==64 else wp.float32
WP_FLOAT=configured(32)

_SIDE = 2
_WIDTH_PRODUCT = _SIDE * 3
_scale_length = _WIDTH_PRODUCT + 1
ScaleGroup = wp.types.vector(length=_scale_length,dtype=wp.float64)
_DIVIDE = float(_WIDTH_PRODUCT)


@wp.kernel
def project(weights:wp.array(dtype=wp.float64), basis:wp.array2d(dtype=wp.float64),
            rows:int, out:wp.array(dtype=wp.float64)):
    node=wp.tid()
    value=out[node]
    for row in range(rows):
        value-=weights[row]*basis[row,node]
    out[node]=value

@wp.kernel
def repeated_scatter(ids:wp.array(dtype=int), values:wp.array(dtype=wp.float64),
                     totals:wp.array(dtype=wp.float64), counts:wp.array(dtype=int),
                     limit:int, scale:int):
    i=wp.tid()
    accum=wp.float64(0.)
    for j in range(limit):
        row=ids[j]
        v=values[(i+row)%values.shape[0]]
        if v>wp.float64(0.):
            accum+=wp.sqrt(v)
        else:
            accum-=wp.abs(v)
    for k in range(limit):
        if k%2==0:
            wp.atomic_add(totals,ids[k],accum)
        else:
            wp.atomic_add(totals,ids[k],-accum)
    counts[ids[i]]=scale+limit

@wp.kernel
def switched_count(output:wp.array(dtype=int),count:wp.array(dtype=int),store:int):
    i = wp.tid()
    if store != 0:
        output[i] = i
    elif output[i] > 0:
        wp.atomic_add(count,0,1)

@wp.struct
class Group:
    owner: wp.array(dtype=int)
    values: wp.array(dtype=wp.float64)

@wp.struct
class Record:
    point: wp.array(dtype=wp.vec3d)
    ledger: wp.array2d(dtype=wp.float64)

@wp.kernel
def optional_vector(record:Record,enabled:int,out:wp.array(dtype=wp.float64)):
    i = wp.tid()
    row = (i+1)%out.shape[0]
    out[row] = wp.float64(2.)
    if enabled != 0:
        out[row] = record.point[i][1]
    if enabled > 1:
        record.ledger[row,1] = wp.float64(i)

@wp.kernel
def optional_update(group:Group,enabled:int,out:wp.array(dtype=wp.float64)):
    i = wp.tid()
    value = wp.float64(1.)
    if enabled != 0:
        value += group.values[i]
        group.values[i] = value
    out[i] = value

@wp.kernel
def indirect_segments(offsets:wp.array(dtype=int),ids:wp.array(dtype=int),group:Group,enabled:int,out:wp.array(dtype=wp.float64)):
    i = wp.tid()
    total = wp.float64(0.)
    if enabled != 0:
        for slot in range(offsets[i], offsets[i+1]):
            row = ids[slot]
            owner = group.owner[row]
            total += group.values[owner]
    out[i] = total

@wp.kernel
def integer_magnitude(x: wp.array(dtype=int), y: wp.array(dtype=int)):
    i = wp.tid()
    y[i] = wp.abs(x[i])

@wp.kernel
def grouped_magnitude(x: wp.array(dtype=int), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    values = ScaleGroup(wp.float64(0.))
    for j in range(_scale_length):
        values[j] = wp.float64(wp.abs(x[i])) / wp.float64(_DIVIDE)
    y[(i + 1) % y.shape[0]] = values[i % _scale_length]

@wp.kernel
def default_type(x:wp.array(dtype=WP_FLOAT)):
    i=wp.tid()
    x[i]=WP_FLOAT(2.)

@wp.kernel
def grouped_total(a:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64),width:int):
    i=wp.tid()
    group=i//width
    v=a[i]
    if width==1:
        out[group]=v
    else:
        wp.tile_store(out,wp.tile_sum(wp.tile(v)),offset=group)

@wp.kernel
def maybe_mapped(rows:wp.array(dtype=int),out:wp.array(dtype=int),enabled:bool):
    i=wp.tid()
    j=i
    if enabled:
        j=rows[i]
    out[i]=j

@wp.kernel
def masked_copy(a:wp.array(ndim=1),b:wp.array(ndim=1),flags:wp.array(dtype=int)):
    i=wp.tid()
    if flags[i]==0:
        b[i]=type(a[0])(0.)
        return
    b[i]=a[i]+a[i]

WP_FLOAT=configured(64)

@wp.kernel
def reconfigured(x:wp.array(dtype=WP_FLOAT)):
    i=wp.tid()
    x[i]=WP_FLOAT(3.)


@wp.func_native("""
#ifdef __CUDA_ARCH__
    return false;
#else
    return true;
#endif
""")
def on_host()->bool:
    pass

@wp.func
def chunk_bounds(t:int, n:int, selected:wp.array(dtype=wp.int32)):
    if on_host():
        count=wp.where(selected.shape[0]>0,selected.shape[0],n)
        return wp.vec3i(t*3,wp.min((t+1)*3,count),1)
    return wp.vec3i(t,t+1,1)

@wp.kernel
def owner_by_chunk(output:wp.array(dtype=wp.int32),selected:wp.array(dtype=wp.int32),total:wp.array(dtype=wp.float64)):
    span=chunk_bounds(wp.tid(),output.shape[0],selected)
    for j in range(span[0],span[1],span[2]):
        index=j
        if selected.shape[0]>0:
            index=selected[j]
        wp.atomic_add(total,0,wp.float64(index+1))
        output[index]=wp.tid()

@wp.func_native("""
#ifdef __CUDA_ARCH__
    return __dadd_rn(a,b);
#else
    return a + b;
#endif
""")
def pair(a:wp.float64,b:wp.float64)->wp.float64:
    pass

@wp.struct
class Result:
    value: wp.vec3d
    count: int

@wp.struct
class State:
    table: wp.array2d(dtype=wp.vec3d)
    rows: wp.array(dtype=int)
    visits: wp.array(dtype=int)

@wp.func
def transform(x: wp.vec3d, limit: int, scale: int = 2):
    result=Result()
    result.value=wp.vec3d(wp.float64(0.))
    result.count=int(0)
    if not on_host():
        return result
    if limit < 0:
        return result
    unit=wp.vec3d(wp.float64(1.),wp.float64(0.),wp.float64(0.))
    unit[0]=pair(wp.float64(0.75),wp.float64(0.25))
    m=wp.identity(n=3,dtype=wp.float64)+wp.outer(unit,unit)
    for j in range(limit,-1,-1):
        if j>4:
            continue
        if j==0:
            break
        result.value+=m*x
        result.count+=scale
    return result

@wp.kernel
def process(s:State,data:wp.array(dtype=wp.vec3d),start:int):
    w=wp.tid()
    for i in range(w,data.shape[0],start):
        at=s.rows[i]
        v=transform(data[i],limit=i-1)
        q=v.value
        q[1],q[0]=q[0],q[1]
        s.table[at,0]=q
        if at<s.table.shape[0] and s.table[at,0]==q:
            s.table[at,1]=wp.cross(q,data[i])
        wp.atomic_add(s.visits,0,v.count)

_RADIUS = 0.4
_FACTOR = 5.e-4
_GAIN = 16.
_CLOSE = wp.constant(wp.float64(float(np.float32(1.e-15))))
_WEIGHT = wp.constant(wp.float64(float(np.float32(1.) - np.float32(.495))))

@wp.kernel
def copy_vectors(x:wp.array(dtype=int),v:wp.array(dtype=wp.vec3d),out:wp.array2d(dtype=wp.float64)):
    i=wp.tid()
    a=wp.vec3d(v[i])
    a[0]+=wp.float64(2.)
    b=wp.vec3f(a)
    out[i,0]=wp.float64(wp.sign(x[i]))
    out[i,1]=wp.float64(_RADIUS)
    out[i,2]=wp.float64(1. / (_FACTOR*_GAIN))
    out[i,3]=a[0]
    out[i,4]=wp.float64(b[1])
    out[i,5]=v[i][0]
    out[i,6]=_CLOSE
    out[i,7]=_WEIGHT

_ROWS = 36
LocalTable = wp.types.matrix(shape=(_ROWS,4),dtype=wp.float64)
LocalIndices = wp.types.vector(length=_ROWS,dtype=wp.int32)

@wp.kernel
def table_rows(input_ids:wp.array(dtype=int),output:wp.array(dtype=wp.float64)):
    i=wp.tid()
    tab=LocalTable(wp.float64(0.))
    active=LocalIndices(0)
    j=input_ids[i]
    value=wp.float64(-1.)
    # An invalid negative index must not reach the third operand.
    if 0<=j<active[j]+_ROWS:
        tab[j,3]=wp.float64(j+1)
        v=tab[j]
        value=v[3]
    output[i]=value

@wp.struct
class Counters:
    counts:wp.array(dtype=wp.int64)

@wp.func
def observe(c:Counters,i:int):
    if c.counts.shape[0]!=0:
        wp.atomic_add(c.counts,i%c.counts.shape[0],wp.int64(1))

@wp.kernel
def optional_counts(c:Counters,rows:wp.array(dtype=int),out:wp.array(dtype=int)):
    i=wp.tid()
    out[rows[i]]=i
    observe(c,i)

@wp.func
def unpack(word:wp.uint32):
    return int(word >> wp.uint32(28)), int(word & wp.uint32(268435455))

@wp.kernel
def masked_volume(codes:wp.array3d(dtype=wp.uint16), order:wp.array(dtype=int),
                  out:wp.array(dtype=int), count:wp.array(dtype=int), bits:wp.array(dtype=wp.uint32)):
    i,j,k=wp.tid()
    row=(i*codes.shape[1]+j)*codes.shape[2]+k
    codes[i,j,k]=wp.uint16(65535-row)
    wp.atomic_add(count,0,1)
    wp.atomic_or(bits,row//32,wp.uint32(1)<<wp.uint32(row%32))
    out[order[row]]=int(codes[i,j,k])-65535

@wp.kernel
def bitset(indices:wp.array(dtype=wp.int32), words:wp.array(dtype=wp.uint32)):
    i=wp.tid()
    k=indices[i]
    wp.atomic_or(words,k//32,wp.uint32(1)<<wp.uint32(k%32))

@wp.kernel
def packed_words(words:wp.array(dtype=wp.uint32),indices:wp.array(dtype=int),
                 high:wp.array(dtype=int),roundtrip:wp.array(dtype=wp.uint32)):
    i=wp.tid()
    j=indices[i]
    layer,column=unpack(words[i])
    high[j]=layer
    roundtrip[j]=(wp.uint32(layer) << wp.uint32(28)) | wp.uint32(column)

@wp.kernel
def alias_values(a:wp.array(dtype=wp.float64),b:wp.array(dtype=wp.float64),rows:wp.array(dtype=int),peer:int):
    i=wp.tid()
    j=rows[i]
    point=transform(wp.vec3d(wp.float64(i+1)),1)
    b[j]=point.value[2]
    if peer!=0:
        b[j]+=a[i]
    else:
        b[j]+=a[j]

@wp.struct
class History:
    enabled:int
    last:wp.array(dtype=wp.float64)

@wp.kernel
def save_history(h:History,data:wp.array(dtype=wp.vec3d),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    r=transform(data[i],1)
    out[i]=r.value[1]
    if h.enabled!=0:
        h.last[i]=out[i]

@wp.kernel
def indexed_lane(v:wp.vec3d,layout:wp.array(dtype=int),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    j=layout[i]
    left=i%2==0
    right=i>67
    if left!=right:
        saved=v[i%3]
    out[j]=wp.float64(-1.)
    if left!=right and j>=0:
        out[j]=saved

@wp.kernel
def signal(data:wp.array(dtype=wp.vec3d),flags:wp.array(dtype=int)):
    i=wp.tid()
    v=transform(data[i],2)
    if wp.isfinite(v.value):
        wp.atomic_or(flags,i%3,1<<(i%7))
    elif wp.isnan(data[i]):
        wp.atomic_or(flags,i%3,256)
    else:
        wp.atomic_or(flags,i%3,512)
@wp.kernel
def clipped(x:wp.array(dtype=wp.float64),y:wp.array(dtype=wp.float64),weights:wp.array(dtype=wp.float64),n:int):
    i=wp.tid()
    z=wp.clamp(x[i],wp.float64(-2.),wp.float64(3.))
    if weights.shape[0]:
        z*=weights[i]
    if n:
        z=-z
    y[i]=z
@wp.kernel
def clipped_indirect(rows:wp.array(dtype=int),x:wp.array(dtype=wp.float64),y:wp.array(dtype=wp.float64),weights:wp.array(dtype=wp.float64),n:int):
    i=wp.tid()
    z=wp.clamp(x[i],wp.float64(-2.),wp.float64(3.))
    if weights.shape[0]:
        z*=weights[i]
    if n:
        z=-z
    y[rows[i] % y.shape[0]]=z
@wp.kernel
def sweep(x:wp.array(ndim=3),y:wp.array(ndim=3),n:int):
    i=wp.tid()
    a=i % n
    b=i // n
    acc=wp.float64(0.)
    for k in range(x.shape[0]):
        acc+=wp.float64(x[k,b,a])
        y[k,b,a]=type(x[0,0,0])(acc)

@wp.kernel
def stencil(x:wp.array(ndim=3),y:wp.array(ndim=3)):
    k,b,a=wp.tid()
    v=x[k,b,a]+type(x[0,0,0])(0.25)
    y[k,b,a]=v
@wp.kernel
def optional_layer(rows:wp.array2d(dtype=int), out:wp.array(dtype=int)):
    i=wp.tid()
    v=int(11)
    for c in range(3):
        if rows.shape[0]>0:
            v+=rows[i,c]
    out[i]=v

@wp.kernel
def paired(a:wp.array(dtype=int), b:wp.array(dtype=int), out:wp.array(dtype=int)):
    i=wp.tid()
    v=int(7)
    if a.shape[0]>0:
        v+=a[i]*b[i]
    out[i]=v

@wp.kernel
def required_layer(rows:wp.array2d(dtype=int), out:wp.array(dtype=int)):
    i=wp.tid()
    v=int(11)
    if rows.shape[0]:
        v+=rows[i,0]
    out[i]=v+rows[i,1]
@wp.struct
class Plane:
    unused:wp.array(dtype=wp.int64)
    data:wp.array3d(dtype=int)

@wp.kernel
def rotate3(x:Plane, y:wp.array3d(dtype=int),bias:int):
    d,r,c=wp.tid()
    col=(c+1)%y.shape[2]+bias
    y[d,r,col]=x.data[d,r,c]+10000*d+100*r+c

@wp.kernel
def rotate2(x:wp.array2d(dtype=wp.float64), y:wp.array2d(dtype=wp.float64)):
    r,c=wp.tid()
    v=x[r,c]
    y[r,(c+1)%y.shape[1]]=v+wp.float64(100*r+c)
@wp.kernel
def segmented_total(bounds:wp.array(dtype=int),x:wp.array(dtype=wp.float64),
                    weight:wp.array(dtype=wp.float64),extra:wp.array(dtype=wp.float64),
                    flag:int,scale:wp.float64,y:wp.array(dtype=wp.float64)):
    i=wp.tid()
    total=wp.float64(1.)
    if flag!=0:
        for k in range(bounds[i],bounds[i+1]):
            total+=x[k]*weight[k]
    if scale>wp.float64(0.):
        total+=scale*extra[i]
    y[i]=total
"#;
// Shared reductions follow the same device and capture rules as imported programs.
const PARTIALS: &str = r#"
import warp as wp

@wp.kernel
def bins(src:wp.array(ndim=1),dst:wp.array(ndim=1),reverse:wp.array(ndim=1),flags:wp.array(dtype=int),span:int):
    t=wp.tid()
    if flags[t]==0:
        return
    current=src[t]
    wp.atomic_add(dst,t//span,current)
    if flags[t]==1:
        wp.atomic_sub(reverse,t//span,current)

@wp.kernel
def volume_sum(src:wp.array3d(dtype=wp.float64),dst:wp.array(dtype=wp.float64),width:int,height:int,depth:int,span:int):
    t=wp.tid()
    count=width*height*depth
    if t>=count:
        return
    x=t%width
    y=(t//width)%height
    z=t//(width*height)
    a=src[z,y,x]
    if a<=wp.float64(0.):
        return
    wp.atomic_add(dst,t//span,a*a)
"#;
#[test]
fn partial_reductions_require_a_proven_disjoint_mapping() {
    for name in ["volume_sum", "bins"] {
        let m = warp_import::translate(PARTIALS, name).unwrap();
        assert!(!m.ordered && !m.single && !m.checked && !m.indirect);
        assert_eq!(m.tile_width, None);
    }
    for (before, after) in [
        ("width*height*depth", "width*height+depth"),
        ("t>=count", "t>count"),
        ("x=t%width", "x=t%height"),
        ("y=(t//width)%height", "y=(t//width)%width"),
        ("z=t//(width*height)", "z=t//width"),
        ("a=src[z,y,x]", "x^=1\n    a=src[z,y,x]"),
        ("a=src[z,y,x]", "a=src[z,y,x+1]"),
        ("t//span", "(t+1)//span"),
        ("a*a)", "a*dst[t])"),
        ("count=width", "span+=1\n    count=width"),
    ] {
        let changed = PARTIALS.replace(before, after);
        assert_ne!(changed, PARTIALS);
        assert!(
            warp_import::translate(&changed, "volume_sum").is_err(),
            "{after}"
        );
    }
    for (before, after) in [
        ("reverse,t//span", "reverse,t//t"),
        ("current=src[t]", "current=src[t+1]"),
        ("current=src[t]", "dst[t]=src[t]\n    current=src[t]"),
    ] {
        assert!(
            warp_import::translate(&PARTIALS.replace(before, after), "bins").is_err(),
            "{after}"
        );
    }
}

const COLUMN: &str = r#"
import warp as wp
@wp.kernel
def column_work(src:wp.array(ndim=3),scratch:wp.array(ndim=3),dst:wp.array(ndim=3),
                sx:int,sy:int,sz:int):
    n=wp.tid()
    x=n%sx
    y=n//sx
    for z in range(sz):
        total=wp.float64(src[z,y,x])
        weight=wp.float64(2.)
        if x+1>=sx or src[z,y,x+1]<type(src[0,0,0])(0.):
            weight=wp.float64(0.)
        if weight>wp.float64(0.):
            total+=weight*wp.float64(src[z,y,x+1])
        if y+1>=sy:
            total+=wp.float64(1.)
        else:
            total+=wp.float64(src[z,y+1,x])
        if z==0:
            scratch[z,y,x]=type(src[0,0,0])(total)
        else:
            scratch[z,y,x]=type(src[0,0,0])(total+wp.float64(scratch[z-1,y,x]))
    prev=wp.float64(0.)
    for step in range(sz):
        z=sz-1-step
        prev+=wp.float64(scratch[z,y,x])
        dst[z,y,x]=type(src[0,0,0])(prev)
"#;
#[test]
fn unique_columns_and_guarded_neighbours_require_dominating_proofs() {
    let t = warp_import::translate(COLUMN, "column_work").unwrap();
    assert!(!t.checked && !t.ordered && t.float32.is_some());
    for (before, after) in [
        ("y=n//sx", "y=n//sy"),
        ("y=n//sx", "y=n//sx\n    x^=1"),
        ("y=n//sx", "y=n//sx\n    y,x=x,y"),
        ("x+1>=sx", "x+1>=sy"),
        ("x+1>=sx or", "x+1>=sx and"),
        ("weight=wp.float64(0.)", "weight=wp.float64(1.)"),
        ("if weight>", "weight=wp.float64(1.)\n        if weight>"),
        ("if weight>", "if weight>="),
        ("if z==0:", "if z==1:"),
        ("scratch[z-1,y,x]", "scratch[z-1,y,x+1]"),
        ("src[z,y,x+1]", "scratch[z,y,x+1]"),
        ("z=sz-1-step", "z=sz-step"),
        ("z=sz-1-step", "z=sz-1-step\n        z+=1"),
        ("dst[z,y,x]", "dst[z,y,x+1]"),
        ("range(sz)", "range(sz+1)"),
    ] {
        let changed = COLUMN.replace(before, after);
        assert_ne!(changed, COLUMN);
        assert!(
            warp_import::translate(&changed, "column_work").is_err(),
            "{after}"
        );
    }
}

const RECORDS: &str = r#"
import warp as wp
Wide=wp.types.vector(length=7,dtype=wp.float64)
WideInt=wp.types.vector(length=32,dtype=wp.int32)

@wp.func
def shifted(data:wp.array2d(dtype=Wide),row:int,col:int):
    v=data[row,col]
    v[0],v[6]=v[6],v[0]
    return v
@wp.kernel
def reverse_ends(data:wp.array2d(dtype=Wide),out:wp.array(dtype=Wide),col:int):
    row=wp.tid()
    out[row]=shifted(data,row,col)
@wp.kernel
def last_component(x:wp.array(dtype=WideInt),y:wp.array(dtype=int)):
    i=wp.tid()
    y[i]=x[i][31]
@wp.struct
class Request:
    data:wp.array(dtype=wp.vec3d)
    components:Wide
@wp.func
def read_vector(entry:Request,i:int):
    v=entry.data[i]
    return wp.vec3d(v[0]**wp.float64(2.),v[1]+entry.components[6],v[2])
@wp.kernel
def group_channels(data:wp.array(dtype=wp.vec3d),idx:wp.array(dtype=int),out:wp.array(dtype=wp.vec3d),unsafe:int):
    i=wp.tid()
    request=Request()
    request.data=data
    request.components[6]=wp.float64(1.)
    v=read_vector(request,i)
    dest=idx[i]
    for k in range(4):
        wp.atomic_add(out,dest,v)
    if unsafe!=0 and i==0:
        out[dest]=v

@wp.kernel
def optional_result(index:wp.array(dtype=int),value:wp.array(dtype=wp.float64),extra:wp.array(dtype=wp.float64),force:int):
    i=wp.tid()
    j=index[i]+1-1
    value[j]=wp.float64(i)
    if extra.shape[0]>0 or force!=0:
        extra[j]=wp.float64(i+3)

@wp.func
def tree0(x:wp.float64,table:wp.array(dtype=wp.float64),kind:int):
    if kind==1:
        return x+table[0]
    if x<wp.float64(0.):
        return -x+table[1]
    return x-table[1]
"#;

// A small source with an exponentially large inline expansion. Each
// caller needs three distinct return snapshots, including across a loop.
fn shared_source() -> String {
    use std::fmt::Write;
    let mut source = String::from(RECORDS);
    for k in 1..=8 {
        let prev = k - 1;
        writeln!(source,r#"
@wp.func
def tree{k}(x:wp.float64,table:wp.array(dtype=wp.float64),kind:int):
    return tree{prev}(x,table,kind)+tree{prev}(x+wp.float64(2.),table,kind)-tree{prev}(x-wp.float64(1.),table,kind)
"#).unwrap();
    }
    source.push_str(r#"
@wp.kernel
def repeated_calls(left:wp.array(dtype=wp.float64),right:wp.array(dtype=wp.float64),index:wp.array(dtype=int),result:wp.array(dtype=wp.float64)):
    i=wp.tid()
    v=wp.float64(i-4)
    for k in range(2):
        v=tree8(v,left,0)-tree8(v,right,1)
    result[index[i]+1-1]=v
"#);
    // Cross both the native region boundary and a scheduler tick. Check
    // a loop backedge, early return and a late failure after staged writes.
    source.push_str(
        r#"
@wp.kernel
def long_path(index:wp.array(dtype=int), out:wp.array(dtype=wp.float64), repetitions:int, sums:wp.array(dtype=wp.float64)):
    i=wp.tid()
    if i==0:
        return
    value=wp.float64(i)
    for k in range(repetitions):
"#,
    );
    for divisor in 1..=340 {
        if divisor % 27 == 0 {
            source.push_str("        wp.atomic_add(sums,i,value)\n");
        }
        writeln!(source,"        if (i+k)%{divisor}==0:\n            value+=wp.float64({divisor})\n        else:\n            value-=wp.float64(1.)").unwrap();
    }
    source.push_str("    out[index[i]+1-1]=value\n");
    source
}
#[test]
fn large_checked_program_uses_compiled_control_flow() {
    let kernel = named_record(&shared_source(), "long_path").unwrap();
    assert!(kernel.checked && kernel.checked_cpu_blocks && kernel.rust.contains("fn region_0("));
}
#[test]
fn large_workers_use_bounded_structured_control_flow() {
    let original = shared_source();
    let start = original.rfind("@wp.kernel").unwrap();
    let scalar = original[start..].replace("wp.atomic_add(sums,i,value)", "value+=wp.float64(k)");
    let indirect = named_record(&scalar, "long_path").unwrap();
    assert!(indirect.rust.contains("fn compiled_rows("));
    assert!(indirect.rust.contains("submitted_sparse"));
    let source = original[start..]
        .replace("i=wp.tid()", "i,j=wp.tid()")
        .replace("out[index[i]+1-1]", "out[index[i]+j]");
    let packets = named_record(&source, "long_path").unwrap();
    assert!(packets.checked && !packets.rust.contains("fn compiled_rows("));
    let independent = source.replace("wp.atomic_add(sums,i,value)", "value+=wp.float64(k)");
    let kernel = named_record(&independent, "long_path").unwrap();
    assert!(kernel.checked && kernel.rust.contains("fn compiled_rows("));
    assert!(kernel.rust.contains("submitted_sparse"));
}

const LOOP_FIXTURE: &str = r#"
_SCALE=wp.constant(wp.float64(2.0 / 3.0))
_RING=3

@wp.func_native("""
    const double* __restrict__ u = input_a.data;
    double* __restrict__ v = output_b.data;
    const int n = input_a.shape.dims[0];
    for (int t = lo; t < hi; ++t) {
        double acc = 0.0;
        if (t > 0) acc += u[t-1];
        if (t+1 < n) acc += u[t+1];
        const double residual = acc - 2.0 * u[t];
        v[t] = v[t] + damping * residual;
    }
""")
def linear_section(lo:int,hi:int,input_a:wp.array(dtype=wp.float64),
                   output_b:wp.array(dtype=wp.float64),damping:wp.float64): ...

@wp.kernel
def apply_sections(data:wp.array(dtype=wp.float64),result:wp.array(dtype=wp.float64),size:int):
    first=wp.tid()*3
    linear_section(first,wp.min(first+3,size),data,result,_SCALE)

@wp.struct
class PlaneChoice:
    values:wp.array(dtype=wp.float64)

@wp.kernel
def select_plane(a:PlaneChoice,b:PlaneChoice,weights:wp.array(dtype=wp.float64)):
    i=wp.tid()
    table=wp.where(i%2==0,a,b)
    for j in range(wp.static(_RING)):
        table.values[i]+=weights[j]

@wp.kernel
def borrow_field(a:PlaneChoice,order:wp.array(dtype=wp.int32)):
    i=wp.tid()
    out=a.values
    out[order[i]]+=wp.float64(2.)
"#;

#[test]
fn native_sections_reject_unrecognised_code_and_dynamic_constants() {
    let generated = named_record(LOOP_FIXTURE, "apply_sections").unwrap();
    assert!(generated.checked && generated.rust.contains("fn __stencil_"));
    for (before, after) in [
        ("u[t-1]", "u[t-2]"),
        ("t+1 < n", "t < n"),
        ("u[t-1]", "v[t-1]"),
        ("first=wp.tid()*3", "first=wp.tid()*2"),
    ] {
        let fallback =
            named_record(&LOOP_FIXTURE.replace(before, after), "apply_sections").unwrap();
        assert!(!fallback.rust.contains("fn __stencil_"), "{after}");
    }
    for (before, after) in [
        ("++t", "t++"),
        ("t+1 < n", "t++ < n"),
        ("u[t-1]", "invoke(u[t-1])"),
        ("acc += u[t-1];", "acc += u[t-1]; extra();"),
        ("v[t] =", "v[t+1] ="),
        ("v[t] =", "u[t] ="),
        ("2.0 / 3.0", "2.0 / 0.0"),
    ] {
        assert!(
            named_record(&LOOP_FIXTURE.replace(before, after), "apply_sections").is_err(),
            "{after}"
        );
    }
    assert!(named_record(
        &LOOP_FIXTURE.replace("wp.static(_RING)", "wp.static(i)"),
        "select_plane"
    )
    .is_err());
    assert!(named_record(
        &LOOP_FIXTURE.replace("out=a.values", "if i>0:\n        out=a.values"),
        "borrow_field"
    )
    .is_err());
}

const VERIFY_RECORDS: &str = r#"
def verify_restricted_loops():
    raw=np.arange(8,dtype=np.float64)
    source=wp.array(raw)
    target=wp.array(raw.copy())
    wp.start_kernel_trace()
    wp.launch(apply_sections,3,inputs=[source,target,8])
    row,=wp.stop_kernel_trace()
    assert row["execution_path"]==("compiled_cpu_stencil" if row["backend"]=="cpu" else "compiled_device_stencil"),row
    expected=raw.copy()
    expected[0]+=2./3.
    expected[-1]-=(2./3.)*8.
    np.testing.assert_array_equal(target.numpy(),expected)
    for inputs in ([source,target,9],[source,source,8]):
        try:
            wp.launch(apply_sections,3,inputs=inputs)
            raise AssertionError("invalid restricted loop succeeded")
        except ValueError:
            pass
    np.testing.assert_array_equal(target.numpy(),expected)
    np.testing.assert_array_equal(source.numpy(),raw)
    target.assign(raw)
    wp.start_kernel_trace()
    wp.launch(apply_sections,2,inputs=[source,target,8])
    row,=wp.stop_kernel_trace()
    assert "stencil" not in row["execution_path"]
    expected[6:]=raw[6:]
    np.testing.assert_array_equal(target.numpy(),expected)
    a,b=PlaneChoice(),PlaneChoice()
    a.values=wp.zeros(8,dtype=wp.float64)
    b.values=wp.zeros(8,dtype=wp.float64)
    wp.launch(select_plane,8,inputs=[a,b,source])
    np.testing.assert_array_equal(a.values.numpy(),[3.,0.]*4)
    np.testing.assert_array_equal(b.values.numpy(),[0.,3.]*4)
    reverse=wp.array(np.arange(7,-1,-1,dtype=np.int32))
    wp.launch(borrow_field,8,inputs=[b,reverse])
    np.testing.assert_array_equal(b.values.numpy(),[2.,5.]*4)

verify_restricted_loops()

# Owned rows take the structured Rust loop. A permutation must retry
# through full ownership tracking. A collision or a late invalid gather
# must not publish even the earlier valid rows.
def verify_matrix_gather():
    size=23
    rows=np.arange(size,dtype=np.int32)
    nodes=np.arange(size*9,dtype=np.int32).reshape(size,3,3)%size
    weights=np.arange(size*9,dtype=np.float64).reshape(size,3,3)-109.
    x=rows.astype(np.float64)+2.
    expected=(weights*x[nodes]).sum(axis=2)
    target=wp.zeros((size,3),dtype=wp.float64)
    inputs=[wp.array(x),wp.array(rows),wp.array(nodes,dtype=wp.vec3i),
            wp.array(weights,dtype=wp.vec3d),target]
    wp.start_kernel_trace()
    wp.launch(matrix_gather,size,inputs=inputs)
    first,=wp.stop_kernel_trace()
    if first["backend"]=="cpu":
        assert first["execution_path"]=="compiled_cpu_rows",first
    np.testing.assert_array_equal(target.numpy(),expected)
    inputs[1].assign(rows[::-1])
    wp.start_kernel_trace()
    wp.launch(matrix_gather,size,inputs=inputs)
    second,=wp.stop_kernel_trace()
    assert second["execution_path"]!="compiled_cpu_rows"
    np.testing.assert_array_equal(target.numpy(),expected[::-1])
    bad=rows.copy()
    bad[-1]=0
    for collision in (True,False):
        inputs[1].assign(bad if collision else rows)
        if not collision:
            nodes[-1,-1,-1]=size
            inputs[2].assign(nodes)
        try:
            wp.launch(matrix_gather,size,inputs=inputs)
            raise AssertionError("invalid matrix gather succeeded")
        except ValueError as exc:
            assert ("worker" if collision else "index") in str(exc),exc
        np.testing.assert_array_equal(target.numpy(),expected[::-1])

verify_matrix_gather()

assert mapped_update.execution_mode=="standard"
output=MappedPlane()
output.columns=5
output.rows=wp.array(np.array([4,1,3],dtype=np.int32))
output.data=wp.zeros(20,dtype=wp.float64)
input_plane=MappedPlane()
input_plane.columns=2
input_plane.rows=wp.array(np.array([0,0,1,0,1],dtype=np.int32))
input_plane.data=wp.array(np.arange(8,dtype=np.float64))
wp.launch(mapped_update,11,inputs=[output,input_plane,2.])
expected=np.zeros(20)
for worker in range(11):
    row=[4,1,3][worker%3]
    expected[worker//3*5+row]=2*(worker//3*2+int(row==4))
np.testing.assert_array_equal(output.data.numpy(),expected)
for rows,lookup,columns in (([4,4,3],[0,0,1,0,1],5),([4,1,3],[0,0,1,0,2],5),
                            ([4,1,3],[0,0,1,0],5),([4,1,3],[0,0,1,0,1],6),
                            ([4,1,3],[0,0,1,0,1],2147483647)):
    output.rows.assign(np.asarray(rows,dtype=np.int32))
    input_plane.rows=wp.array(np.asarray(lookup,dtype=np.int32))
    output.columns=columns
    try:
        wp.launch(mapped_update,11,inputs=[output,input_plane,2.])
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("accepted invalid layered mapping")
    np.testing.assert_array_equal(output.data.numpy(),expected)

counts=wp.zeros(2,dtype=wp.int32)
ids=wp.zeros(19,dtype=wp.int32)
norms=wp.zeros(19,dtype=wp.float64)
wp.launch(split_queue,19,inputs=[counts,ids,norms])
np.testing.assert_array_equal(counts.numpy(),[10,9])
np.testing.assert_array_equal(np.sort(ids.numpy()[:10]),np.arange(0,19,2))
np.testing.assert_array_equal(np.sort(ids.numpy()[10:]),np.arange(1,19,2))
np.testing.assert_array_equal(norms.numpy(),np.full(19,32.))
prior=ids.numpy().copy()
for initial in (np.array([2147483647,0],dtype=np.int32),np.array([0],dtype=np.int32)):
    bad=wp.array(initial)
    try:
        wp.launch(split_queue,19,inputs=[bad,ids,norms])
    except (RuntimeError,ValueError):
        pass
    else:
        raise AssertionError("invalid reservation was accepted")
    np.testing.assert_array_equal(ids.numpy(),prior)
    np.testing.assert_array_equal(bad.numpy(),initial)

def verify_classification():
    n=513
    ids=np.arange(n-1,-1,-1,dtype=np.int32)
    order=wp.array(ids.copy())
    flags=wp.zeros(n,dtype=wp.uint8)
    counts=wp.zeros(n,dtype=wp.int32)
    values=wp.zeros(n,dtype=wp.float64)
    peak=wp.zeros(1,dtype=wp.float64)
    args=[order,flags,counts,values,peak,1,3]
    wp.start_kernel_trace()
    wp.launch(classify_entries,1,inputs=args)
    sample,=wp.stop_kernel_trace()
    if sample["backend"]=="cpu":
        assert sample["execution_path"]=="compiled_cpu_sparse",sample
    else:
        assert sample["execution_path"]=="checked_device_queue_interpreter",sample
        assert sample["queue_workers"]==17 and sample["single_worker_launches"]==0
    keys=np.arange(n,dtype=np.int32)
    bits=8^(keys&3)
    expect=np.where(keys%3==0,bits,-bits)
    byte=np.where(keys%3==0,bits,1)
    results=(byte,expect,expect+byte,[(expect+byte).max()])
    ids[-1]=n
    order.assign(ids)
    try:
        wp.launch(classify_entries,1,inputs=args)
        raise AssertionError("late invalid classification accepted")
    except ValueError:
        pass
    for field,expected in zip(args[1:5],results):
        np.testing.assert_array_equal(field.numpy(),expected)

verify_classification()

def verify_gather_balance():
    n=1031
    ids=np.arange(n-1,-1,-1,dtype=np.int32)
    data=np.arange(n,dtype=np.float64)-300.
    outputs=wp.array(data.copy())
    budget=wp.array(np.array([0.,1.e9,-1.e9,7.]))
    expected=data+7.
    for k in range(7):
        expected+=np.roll(data,-k)*(.25 if k%2==0 else -.5)
    inputs=[wp.array(ids.copy()),wp.array(data.copy()),budget,outputs,7,-1]
    wp.start_kernel_trace()
    wp.launch(gather_balance,n,inputs=inputs)
    row,=wp.stop_kernel_trace()
    if row["backend"]=="cpu":
        assert row["execution_path"]=="compiled_cpu_sparse",row
    actual=[expected.sum(),expected.min(),expected.max(),7.]
    np.testing.assert_array_equal(outputs.numpy(),expected)
    np.testing.assert_array_equal(budget.numpy(),actual)
    for invalid in (42, n-1):
        # An early store conflicts with a later worker, or a late
        # invalid read must restore all partial writes and reductions.
        if invalid==42:
            inputs[-1]=invalid
        else:
            inputs[-1]=-1
            ids[-1]=n
            inputs[0].assign(ids)
        try:
            wp.launch(gather_balance,n,inputs=inputs)
            raise AssertionError("invalid sparse access was published")
        except ValueError:
            pass
        np.testing.assert_array_equal(outputs.numpy(),expected)
        np.testing.assert_array_equal(budget.numpy(),actual)

    ids[-1]=0
    inputs=[wp.array(ids.copy()),outputs,budget,outputs,1,-1]
    wp.start_kernel_trace()
    wp.launch(gather_balance,n,inputs=inputs)
    row,=wp.stop_kernel_trace()
    if row["backend"]=="cpu":
        assert row["execution_path"]=="compiled_cpu_sparse",row
    updated=expected+7.+.25*expected
    np.testing.assert_array_equal(outputs.numpy(),updated)
    saved=budget.numpy().copy()
    inputs[-2]=2
    try:
        wp.launch(gather_balance,n,inputs=inputs)
        raise AssertionError("read through another worker's alias accepted")
    except ValueError:
        pass
    np.testing.assert_array_equal(outputs.numpy(),updated)
    np.testing.assert_array_equal(budget.numpy(),saved)

verify_gather_balance()

def verify_shared_update():
    size=17
    data=np.arange(size,dtype=np.float64)
    shared=wp.array(data.copy())
    other=wp.zeros(size,dtype=wp.float64)
    order=np.arange(size,dtype=np.int32)
    ids=wp.array(order.copy())
    cmd=wp.launch(successive_writes,size,inputs=[ids,shared,other],record_cmd=True)
    cmd.launch()
    np.testing.assert_array_equal(shared.numpy(),data+1.)
    np.testing.assert_array_equal(other.numpy(),data+1.)
    cmd.set_param_by_name("right",shared)
    cmd.launch()
    expected=2.*(data+2.)
    np.testing.assert_array_equal(shared.numpy(),expected)
    ids.assign(order[::-1].copy())
    try:
        cmd.launch()
        raise AssertionError("aliased write conflict accepted")
    except ValueError as error:
        assert "worker" in str(error),error
    np.testing.assert_array_equal(shared.numpy(),expected)
    ids.assign(order)
    with wp.ScopedCapture() as tape:
        wp.launch(successive_writes,size,inputs=[ids,shared,shared])
    wp.capture_launch(tape.graph)
    np.testing.assert_array_equal(shared.numpy(),2.*(expected+1.))
    np.testing.assert_array_equal(other.numpy(),data+1.)

verify_shared_update()

def verify_compact_controls():
    flags=wp.array(np.array([1,0,4],dtype=np.int32))
    ids=wp.zeros(19,dtype=int)
    wp.launch(atomic_queue,19,inputs=[flags,ids,3])
    np.testing.assert_array_equal(flags.numpy(),[1,0,4])
    wp.launch(atomic_queue,19,inputs=[flags,ids,4])
    np.testing.assert_array_equal(flags.numpy(),[1,19,4])
    order=ids.numpy().copy()
    np.testing.assert_array_equal(np.sort(order),np.arange(19))
    try:
        wp.launch(atomic_queue,19,inputs=[flags,ids,4])
        raise AssertionError("out-of-space queue accepted")
    except ValueError:
        pass
    np.testing.assert_array_equal(flags.numpy(),[1,19,4])
    np.testing.assert_array_equal(ids.numpy(),order)
    budget=wp.array(np.array([100.,0.]))
    values=wp.array(np.arange(19,dtype=np.float64))
    wp.launch(segmented_cap,19,inputs=[values,ids,budget,1],block_dim=1)
    np.testing.assert_array_equal(budget.numpy(),[0.,342.])
    try:
        wp.launch(segmented_cap,16,inputs=[values,ids,budget,4],block_dim=4)
        raise AssertionError("unguarded scalar fold")
    except ValueError as err:
        assert "one-lane" in str(err),err
    np.testing.assert_array_equal(budget.numpy(),[0.,342.])

verify_compact_controls()
flags=wp.zeros(2,dtype=int)
by_worker=wp.zeros(9,dtype=int)
wp.launch(leader_and_grid,9,inputs=[flags,by_worker])
np.testing.assert_array_equal(flags.numpy(),[0,3])
np.testing.assert_array_equal(by_worker.numpy(),np.arange(1,10))
answer=wp.zeros(1,dtype=int)
cmd=wp.launch(optional_tables,1,inputs=[None,None,answer],record_cmd=True)
cmd.launch()
np.testing.assert_array_equal(answer.numpy(),[9])
answer.fill_(13)
try:
    wp.launch(optional_tables,1,inputs=[flags,None,answer])
    raise AssertionError("unguarded null write")
except ValueError:
    pass
np.testing.assert_array_equal(answer.numpy(),[13])
wp.launch(optional_tables,1,inputs=[flags,by_worker,answer])
np.testing.assert_array_equal(flags.numpy(),[2,3])
assert by_worker.numpy()[1]==7

# The record at 42 straddles two rollback blocks. Repeat it before a
# late failing access, and make sure both original blocks survive.
values=np.arange(45*3,dtype=np.float64).reshape(45,3)
vectors=wp.array(values,dtype=wp.vec3d)
updated=wp.zeros(45,dtype=wp.vec3d)
wp.start_kernel_trace()
wp.launch(process_vectors,1,inputs=[wp.array(np.array([42,43,44,42],np.int32)),vectors,updated,1])
sample,=wp.stop_kernel_trace()
if sample["backend"]=="cpu":
    assert sample["execution_path"]=="compiled_cpu_range",sample
expected=np.zeros_like(values)
expected[42:]=values[42:]
expected[42]+=values[42]
np.testing.assert_array_equal(updated.numpy(),expected)
try:
    wp.launch(process_vectors,1,inputs=[wp.array(np.array([42,43,44,45],np.int32)),vectors,updated,1])
    raise AssertionError("invalid vector index")
except (RuntimeError,ValueError):
    pass
np.testing.assert_array_equal(updated.numpy(),expected)

# One logical worker must make progress through a real allocation.
assert strided_queue.execution_mode=="checked_parallel"
nwork=300007
order=np.arange(nwork-1,-1,-1,dtype=np.int32)
work=wp.array(order)
result=wp.zeros(nwork,dtype=wp.int32)
wp.launch(strided_queue,1,inputs=[work,result,1,-1])
np.testing.assert_array_equal(result.numpy(),order)
# Multiple destinations, repeated indices and a late failure must retain
# the same program order and atomic publication as the checked path.
acc=wp.zeros(nwork,dtype=wp.float64)
result.zero_()
repeated=order.copy()
repeated[-1]=repeated[-2]
queue=wp.array(repeated)
wp.start_kernel_trace()
wp.launch(process_list,1,inputs=[queue,acc,result,nwork,1])
sample,=wp.stop_kernel_trace()
if sample["backend"]=="cpu":
    assert sample["execution_path"]=="compiled_cpu_range",sample
expected=np.arange(nwork,0,-1,dtype=np.float64)
expected[0]=0.
expected[1]+=nwork
np.testing.assert_array_equal(acc.numpy(),expected)
counts=np.ones(nwork,dtype=np.int32)
counts[0]=0
counts[1]=2
np.testing.assert_array_equal(result.numpy(),counts)
for stop,stride in ((nwork+1,1),(nwork,0)):
    try:
        wp.launch(process_list,1,inputs=[queue,acc,result,stop,stride])
        raise AssertionError("invalid work range")
    except (RuntimeError,ValueError):
        pass
    np.testing.assert_array_equal(acc.numpy(),expected)
    np.testing.assert_array_equal(result.numpy(),counts)
for stride,stall in ((0,-1),(1,0)):
    result.fill_(-3)
    try:
        wp.launch(strided_queue,1,inputs=[work,result,stride,stall])
    except (RuntimeError,ValueError) as exc:
        if stall==0:
            assert "instruction limit" in str(exc)
    else:
        raise AssertionError("accepted stalled or zero-stride work")
    np.testing.assert_array_equal(result.numpy(),np.full(nwork,-3))

indices=wp.array(np.arange(13,dtype=np.int32))
slots=wp.zeros(13,dtype=wp.int32)
wp.launch(visit,13,inputs=[indices,slots])
np.testing.assert_array_equal(slots.numpy(),np.arange(13))
chosen=Selection()
chosen.indices=indices
chosen.offset=7
assert visit.mapped.translation_id and visit.mapped.translation_id!=visit.translation_id
wp.launch(visit.mapped,13,inputs=[chosen,slots])
np.testing.assert_array_equal(slots.numpy(),np.arange(13)+7)
other=Similar()
other.indices=indices
other.offset=42
try:
    wp.launch(visit.mapped,13,inputs=[other,slots])
except ValueError as error:
    assert "wrong record type" in str(error)
else:
    raise AssertionError("an undeclared record type was accepted")
np.testing.assert_array_equal(slots.numpy(),np.arange(13)+7)

expected=np.zeros(9)
contributions=np.zeros(9)
for i in range(1,9):
    expected[i]=i
    for k in range(3):
        for divisor in range(1,341):
            if divisor%27==0:
                contributions[i]+=expected[i]
            expected[i]+=divisor if (i+k)%divisor==0 else -1
dst=wp.zeros(9,dtype=wp.float64)
sums=wp.zeros(9,dtype=wp.float64)
ids=np.arange(9,dtype=np.int32)
wp.launch(long_path,9,inputs=[wp.array(ids),dst,3,sums])
np.testing.assert_array_equal(sums.numpy(),contributions)
np.testing.assert_array_equal(dst.numpy(),expected)
for invalid in (1,9):
    ids[-1]=invalid
    try:
        wp.launch(long_path,9,inputs=[wp.array(ids),dst,2,sums])
    except (ValueError,RuntimeError):
        pass
    else:
        raise AssertionError("accepted invalid destination")
    np.testing.assert_array_equal(dst.numpy(),expected)
    np.testing.assert_array_equal(sums.numpy(),contributions)
assert project.execution_mode=="standard"
weights=wp.array(np.array([2.,-1.]),dtype=wp.float64)
basis=wp.array(np.arange(51,dtype=np.float64).reshape(3,17),dtype=wp.float64)
dst=wp.zeros(17,dtype=wp.float64)
wp.launch(project,17,inputs=[weights,basis,2,dst])
np.testing.assert_array_equal(dst.numpy(),17.-np.arange(17))
for rows in (-1,3):
    try:
        wp.launch(project,17,inputs=[weights,basis,rows,dst])
    except (RuntimeError,ValueError):
        pass
    else:
        raise AssertionError("invalid prefix length accepted")
    np.testing.assert_array_equal(dst.numpy(),17.-np.arange(17))
assert bins.execution_mode==volume_sum.execution_mode=="standard"
n=100003
indexes=np.arange(n)
flags=indexes.astype(np.int32)%3
for dtype in (np.float64,np.float32):
    raw=(indexes%37-18).astype(dtype)
    source=wp.array(raw)
    mask=wp.array(flags)
    for span in (1,17,256,100019):
        count=(n+span-1)//span
        initial=np.arange(count+1,dtype=dtype)+.5
        dst=wp.array(initial)
        reverse=wp.array(-initial)
        expected=initial.copy()
        negative=-initial.copy()
        for repeat in range(2):
            np.add.at(expected,indexes[flags!=0]//span,raw[flags!=0])
            np.subtract.at(negative,indexes[flags==1]//span,raw[flags==1])
            wp.launch(bins,n,inputs=[source,dst,reverse,mask,span])
            np.testing.assert_array_equal(dst.numpy(),expected)
            np.testing.assert_array_equal(reverse.numpy(),negative)
    for w,a,b,c in ((0,source,dst,reverse),(-1,source,dst,reverse),(256,source,dst,reverse),
                    (17,source,source,source),(1,source,source,reverse),(1,source,reverse,source)):
        try:
            wp.launch(bins,n,inputs=[a,b,c,mask,w])
            raise AssertionError("invalid partial reduction accepted")
        except (RuntimeError,ValueError):
            pass
        np.testing.assert_array_equal(source.numpy(),raw)
        np.testing.assert_array_equal(dst.numpy(),expected)
        np.testing.assert_array_equal(reverse.numpy(),negative)

vol=(np.arange(3*9*17).reshape(3,9,17)%17-6).astype(np.float64)
v=wp.array(vol)
for dim in (433,459,512):
    data=np.zeros(dim)
    cells=min(dim,vol.size)
    data[:cells]=np.maximum(vol.ravel()[:cells],0)**2
    expected=np.add.reduceat(data,np.arange(0,dim,31))+1.5
    dst=wp.array(np.full(expected.size,1.5))
    wp.launch(volume_sum,dim,inputs=[v,dst,17,9,3,31])
    np.testing.assert_array_equal(dst.numpy(),expected)
    for x,y,z in ((0,9,3),(9,17,3),(17,9,4),(17,2147483647,3)):
        try:
            wp.launch(volume_sum,dim,inputs=[v,dst,x,y,z,31])
            raise AssertionError("invalid flattened volume accepted")
        except (ValueError,RuntimeError):
            pass
        np.testing.assert_array_equal(dst.numpy(),expected)

assert column_work.execution_mode=="standard"
for shape in ((1,1,1),(5,3,7),(3,9,17)):
    z,y,x=shape
    src=np.arange(z*y*x).reshape(shape)%23-7
    terms=src.copy()
    terms[:,:,:-1]+=2*np.maximum(src[:,:,1:],0)
    terms[:,:-1]+=src[:,1:]
    terms[:,-1]+=1
    forward=np.cumsum(terms,axis=0)
    reverse=np.cumsum(forward[::-1],axis=0)[::-1]
    for precision in (wp.float32,wp.float64):
        field=wp.array(src,dtype=precision)
        tmp=wp.zeros(shape,dtype=precision)
        out=wp.zeros(shape,dtype=precision)
        args=[field,tmp,out,x,y,z]
        wp.launch(column_work,x*y,inputs=args)
        np.testing.assert_array_equal(tmp.numpy(),forward)
        np.testing.assert_array_equal(out.numpy(),reverse)
        for dim,i,bad in [(x*y,3,0),(x*y,3,x+1),(x*y,4,y+1),(x*y,5,z+1),
                          (x*y,1,wp.zeros((z,y,x+1),dtype=precision)),
                          (x*y+1,3,x),(x*y,5,-1),(x*y,5,2147483647)]:
            invalid=args.copy()
            invalid[i]=bad
            try:
                wp.launch(column_work,dim,inputs=invalid)
                raise AssertionError("accepted invalid column grid")
            except (RuntimeError,ValueError):
                pass
            np.testing.assert_array_equal(tmp.numpy(),forward)
            np.testing.assert_array_equal(out.numpy(),reverse)

assert Wide is wp.types.vector(length=7,dtype=wp.float64)
assert Wide.itemsize==56
t=np.arange(9*4*7,dtype=np.float64).reshape(9,4,7)
tab=wp.array(t,dtype=Wide)
assert tab.shape==(9,4) and tab.dtype is Wide
column=wp.zeros(9,dtype=Wide)
wp.launch(reverse_ends,9,inputs=[tab,column,3])
expected=t[:,3,:].copy()
expected[:,0],expected[:,6]=expected[:,6].copy(),expected[:,0].copy()
np.testing.assert_array_equal(column.numpy(),expected)
np.testing.assert_array_equal(tab[:,2].numpy(),t[:,2,:])
np.testing.assert_array_equal(wp.utils.array_sum(tab,axis=1).numpy(),t.sum(axis=1,keepdims=True))
for bad in [-1,4]:
    try:
        wp.launch(reverse_ends,9,inputs=[tab,column,bad])
        raise AssertionError("wide vector column out of bounds")
    except (ValueError,RuntimeError):
        pass
    np.testing.assert_array_equal(column.numpy(),expected)
integers=np.arange(13*32,dtype=np.int32).reshape(13,32)
last=wp.zeros(13,dtype=int)
wp.launch(last_component,13,inputs=[wp.array(integers,dtype=WideInt),last])
np.testing.assert_array_equal(last.numpy(),integers[:,-1])
for op in (wp.min,wp.max):
    for ty in (wp.float32,wp.float64,float):
        assert op(ty(np.nan),ty(1.))==1. and op(ty(1.),ty(np.nan))==1.
        assert np.signbit(op(ty(-0.),ty(0.))) and not np.signbit(op(ty(0.),ty(-0.)))
    try:
        op(1.,2)
        raise AssertionError("mixed numeric overload")
    except RuntimeError:
        pass
assert wp.exp(3.)==20.08553695678711
assert wp.log(3.)==1.0986123085021973
assert wp.abs(-3)==3 and wp.sqrt(3.)==1.7320507764816284
assert wp.floor(3.75)==3. and wp.ceil(3.1)==4.
assert wp.isnan(wp.sqrt(-1.)) and not wp.isfinite(wp.log(0.))
assert isinstance(wp.exp(wp.float64(0.)),np.float64)
assert wp.max(2.,3.)==3. and wp.min(-5,3)==-5
assert wp.max(1.,1.+2.**-30)==1.
assert wp.max(np.float64(1.),np.float64(1.+2.**-30))>1.
assert group_channels.execution_mode=="checked_parallel"
n=1031
channels=np.arange(3*n,dtype=np.float64).reshape(n,3)%17-8.
indices=np.arange(n,dtype=np.int32)%7
orig=np.arange(21,dtype=np.float64).reshape(7,3)-7.
expected=orig.copy()
values=channels.copy()
values[:,0]**=2
values[:,1]+=1.
np.add.at(expected,indices,values*4.)
u=wp.array(channels,dtype=wp.vec3d)
idx=wp.array(indices,dtype=int)
out=wp.array(orig.copy(),dtype=wp.vec3d)
wp.launch(group_channels,n,inputs=[u,idx,out,0])
np.testing.assert_array_equal(out.numpy(),expected)
for bad,mixed in [(idx,1),(wp.array(np.where(indices==4,7,indices),dtype=int),0)]:
    try:
        wp.launch(group_channels,n,inputs=[u,bad,out,mixed])
        raise AssertionError("invalid channel write")
    except (ValueError,RuntimeError):
        pass
    np.testing.assert_array_equal(out.numpy(),expected)

ids=wp.array([2,1,0],dtype=int)
value=wp.zeros(3,dtype=wp.float64)
extra=wp.zeros(3,dtype=wp.float64)
assert optional_result.execution_mode=="checked_parallel"
wp.launch(optional_result,3,inputs=[ids,value,None,0])
np.testing.assert_array_equal(value.numpy(),[2,1,0])
wp.launch(optional_result,3,inputs=[ids,value,extra,0])
np.testing.assert_array_equal(extra.numpy(),[5,4,3])
value.zero_()
try:
    wp.launch(optional_result,3,inputs=[ids,value,None,1])
    raise AssertionError("unguarded null write")
except (ValueError,RuntimeError):
    pass
np.testing.assert_array_equal(value.numpy(),[0,0,0])

def tree(depth,x,t,mode):
    if depth==0:
        if mode:
            return x+t[0]
        return np.where(x<0.,-x+t[1],x-t[1])
    return tree(depth-1,x,t,mode)+tree(depth-1,x+2.,t,mode)-tree(depth-1,x-1.,t,mode)
assert repeated_calls.execution_mode=="checked_parallel"
left=np.array([2.,-3.])
right=np.array([4.,6.])
v=np.arange(9,dtype=np.float64)-4.
for k in range(2):
    v=tree(8,v,left,0)-tree(8,v,right,1)
index=wp.array(np.arange(8,-1,-1,dtype=np.int32))
result=wp.zeros(9,dtype=wp.float64)
wp.launch(repeated_calls,9,inputs=[wp.array(left),wp.array(right),index,result])
np.testing.assert_array_equal(result.numpy(),v[::-1])
"#;

const REDUCTIONS: &str = r#"
# A paired width-one program takes no collective, even on a GPU.
samples=wp.array([1.,3.,-4.,6.],dtype=wp.float64)
for width,hint,expected in ((1,128,[1.,3.,-4.,6.]),(2,None,[4.,2.])):
    out=wp.zeros(len(expected),dtype=wp.float64)
    cmd=wp.launch(grouped_total,4,inputs=[samples,out,width],block_dim=hint,record_cmd=True)
    try:
        cmd.set_param_by_name("width",4)
        raise AssertionError("changed the logical tile width")
    except (ValueError,RuntimeError):
        pass
    cmd.launch()
    np.testing.assert_array_equal(out.numpy(),expected)
rows=wp.array([3,2],dtype=int)
dst=wp.zeros(5,dtype=int)
cmd=wp.launch(maybe_mapped,5,inputs=[rows,dst,False],record_cmd=True)
cmd.launch()
np.testing.assert_array_equal(dst.numpy(),np.arange(5))
try:
    cmd.set_param_at_index(2,True)
    cmd.launch()
    raise AssertionError("read beyond a short enabled table")
except (ValueError,RuntimeError):
    pass
np.testing.assert_array_equal(dst.numpy(),np.arange(5))
cmd.set_params([wp.array([4,1,3,0,2],dtype=int),dst,True])
cmd.launch()
np.testing.assert_array_equal(dst.numpy(),[4,1,3,0,2])

m=wp.zeros((5,3),dtype=wp.float64)
assert m.capacity==m.flatten().capacity==120
assert m[1:4].capacity==72 and m[:,1].capacity==120
assert m.transpose().capacity==24
assert m[::2].capacity==144
wp.launch(reconfigured,5,inputs=[m[:,1]])
wp.launch(reconfigured,3,inputs=[m[::2,-1]])
expected=np.zeros((5,3))
expected[:,1]=3.
expected[::2,2]=3.
np.testing.assert_array_equal(m.numpy(),expected)
np.testing.assert_array_equal(m.transpose()[1:,::2].numpy(),expected.T[1:,::2])
assert m[5:,2].shape==(0,)
for key in [(slice(None),3),(slice(None),-4),(slice(None),2,1)]:
    try:
        m[key]
        raise AssertionError("bad view")
    except IndexError:
        pass
assert wp.zeros((5,3),dtype=wp.vec3d).capacity==360
assert wp.zeros(0,dtype=int).capacity==0
assert default_type.translation_id is None
assert reconfigured.translation_id is not None
assert masked_copy.execution_mode=="standard"
x=wp.zeros(5,dtype=wp.float64)
try:
    wp.launch(default_type,5,inputs=[x])
    raise AssertionError("mixed module silently used wrong precision")
except (ValueError,RuntimeError) as problem:
    assert "WP_FLOAT" in str(problem),problem
wp.launch(reconfigured,5,inputs=[x])
np.testing.assert_array_equal(x.numpy(),[3.]*5)
flags=wp.array([1,0,1,0,1],dtype=int)
for precision in (wp.float32,wp.float64):
    x=wp.array([4.,2.,5.,3.,7.],dtype=precision)
    wp.launch(masked_copy,5,inputs=[x,x,flags])
    np.testing.assert_array_equal(x.numpy(),[8.,0.,10.,0.,14.])
from warp.utils import array_inner,array_sum
for precision,vector in ((wp.float32,wp.vec3f),(wp.float64,wp.vec3d)):
    x=np.arange(3*1031*5,dtype=np.int32).reshape(3,1031,5)
    raw=((x%13)-6).astype(np.float64)*0.25
    val=wp.array(raw,dtype=precision)
    out=wp.zeros(1,dtype=precision)
    assert array_inner(val,val)==(raw*raw).sum()
    assert array_inner(val,val,count=1030)==(raw.ravel()[:1030]**2).sum()
    assert array_sum(val,value_count=1030)==raw.ravel()[:1030].sum()
    assert array_inner(val,val,out=out,count=0) is out
    np.testing.assert_array_equal(out.numpy(),[0.])
    assert array_inner(val,val,out=out) is out
    np.testing.assert_array_equal(out.numpy(),[(raw**2).sum()])
    for dim in (0,1,2):
        r=array_sum(val,axis=dim)
        np.testing.assert_array_equal(r.numpy(),raw.sum(axis=dim,keepdims=True))
        array_inner(a=val,b=val,out=r,axis=dim)
        np.testing.assert_array_equal(r.numpy(),(raw**2).sum(axis=dim,keepdims=True))
    vec=np.stack([raw,raw+1.,-raw],axis=-1)
    a=wp.array(vec,dtype=vector)
    b=wp.array(-vec,dtype=vector)
    np.testing.assert_array_equal(array_sum(a,axis=1,value_count=1017).numpy(),vec[:,:1017].sum(axis=1,keepdims=True))
    np.testing.assert_array_equal(array_inner(a,b,axis=1,count=1017).numpy(),(-vec[:,:1017]**2).sum(axis=-1).sum(axis=1,keepdims=True))
    np.testing.assert_array_equal(array_sum(a),vec.sum(axis=(0,1,2)))
    assert array_inner(a,b)==-(vec**2).sum()
    empty=wp.zeros((3,0,7),dtype=precision)
    assert array_inner(empty,empty)==0.
    np.testing.assert_array_equal(array_sum(empty,axis=1).numpy(),np.zeros((3,1,7)))
    matrix=wp.array(raw[:,0,:],dtype=precision).transpose((1,0))
    np.testing.assert_array_equal(array_sum(matrix,axis=1).numpy(),raw[:,0,:].sum(axis=0)[:,None])
    mutable=wp.array(raw,dtype=precision)
    first=wp.zeros(1,dtype=precision)
    second=wp.zeros((3,1,5),dtype=precision)
    with wp.ScopedCapture() as reductions:
        assert array_inner(mutable,mutable,out=first) is first
        assert array_sum(mutable,out=second,axis=1) is second
    np.testing.assert_array_equal(first.numpy(),[0.])
    np.testing.assert_array_equal(second.numpy(),np.zeros((3,1,5)))
    for delta in [0.,1.,-2.]:
        updated=raw+delta
        mutable.assign(updated)
        before=wp.device_stats()
        wp.capture_launch(reductions.graph)
        after=wp.device_stats()
        assert after["d2h_bytes"]==before["d2h_bytes"]
        assert after["h2d_bytes"]==before["h2d_bytes"]
        if delta:
            assert after["allocations"]==before["allocations"]
        np.testing.assert_array_equal(first.numpy(),[(updated**2).sum()])
        np.testing.assert_array_equal(second.numpy(),updated.sum(axis=1,keepdims=True))
    original=first.numpy().copy()
    for args in [(val,val,first,raw.size+1,None),(val,val,first,None,3),
                 (val,val,first,None,2),(val,first,first,None,None),(first,first,first,None,None)]:
        try:
            array_inner(*args)
            raise AssertionError("invalid reduction accepted")
        except ValueError:
            pass
        np.testing.assert_array_equal(first.numpy(),original)
    if wp.get_device().is_cpu:
        view=first.numpy()
        array_inner(val,val,out=first)
        np.testing.assert_array_equal(view,[(raw**2).sum()])
"#;
const DRIVER: &str = r#"
# The counter can already contain entries. Failed compaction or ownership
# checks must leave both the list and the indirect writes untouched.
def collect(keys,initial,valid):
    source=wp.array(keys,dtype=wp.int32)
    output=wp.array(initial,dtype=wp.int32)
    owner=wp.array([-1,-1],dtype=wp.int32)
    if valid:
        wp.start_kernel_trace()
    try:
        wp.launch(collect_indices,len(keys),inputs=[source,output,owner])
    except ValueError:
        if valid:
            raise
        np.testing.assert_array_equal(output.numpy(),initial)
        np.testing.assert_array_equal(owner.numpy(),[-1,-1])
        return
    assert valid
    selected,=wp.stop_kernel_trace()
    if selected["backend"]=="cpu":
        assert selected["execution_path"] in ("compiled_cpu_sparse","compiled_cpu"),selected
    np.testing.assert_array_equal(output.numpy(),[4,77,0,2,4,99])
    np.testing.assert_array_equal(owner.numpy(),[3,1])

keys=[3,-2,7,-1,6]
collect(keys,[1,77,99,99,99,99],True)
for bad in ([1,77,99,99],[-1,77,99,99,99],[2147483647],[]):
    collect(keys,bad,False)
collect([3,-1,7,-1,6],[0,99,99,99,99],False)
collect([3,-3,7,-1,6],[0,99,99,99,99],False)
shared=wp.array([0,0,0],dtype=wp.int32)
side=wp.array([5],dtype=wp.int32)
try:
    wp.launch(collect_indices,2,inputs=[shared,shared,side])
    raise AssertionError("aliased append accepted")
except ValueError:
    np.testing.assert_array_equal(shared.numpy(),[0,0,0])
    np.testing.assert_array_equal(side.numpy(),[5])

# Several instruction quanta, packets, a tail, and errors after staging.
size=513
index=np.arange(size,dtype=np.int32)%2
ids=wp.array(index,dtype=wp.int32)
values=wp.array([4.,-1.],dtype=wp.float64)
totals=wp.array([1.,2.],dtype=wp.float64)
counts=wp.array([9,8],dtype=wp.int32)
wp.launch(repeated_scatter,1,inputs=[ids,values,totals,counts,size,11])
expected=[1.+258.*257.,2.-258.*256.]
np.testing.assert_array_equal(totals.numpy(),expected)
np.testing.assert_array_equal(counts.numpy(),[524,8])
for n,scale in [(size+1,0),(size,2147483647)]:
    try:
        wp.launch(repeated_scatter,1,inputs=[ids,values,totals,counts,n,scale])
        raise AssertionError("invalid checked loop committed")
    except ValueError:
        pass
    np.testing.assert_array_equal(totals.numpy(),expected)
    np.testing.assert_array_equal(counts.numpy(),[524,8])
# CPU uses batches, device callers supply one worker per item. The
# unrelated on_host() in transform below must keep its host semantics.
for indices in ([],[6,1,4,2,0]):
    owners=wp.array([-1]*7,dtype=wp.int32)
    selected=wp.array(indices,dtype=wp.int32)
    count=len(indices) or 7
    width=3 if wp.get_device().is_cpu else 1
    total=wp.array([1.],dtype=wp.float64)
    wp.start_kernel_trace()
    wp.launch(owner_by_chunk,(count+width-1)//width,inputs=[owners,selected,total])
    batch,=wp.stop_kernel_trace()
    if batch["backend"]=="cpu":
        assert batch["execution_path"]=="compiled_cpu_sparse",batch
    expected_sum=1.+sum(i+1 for i in (indices or range(7)))
    np.testing.assert_array_equal(total.numpy(),[expected_sum])
    expected=np.full(7,-1)
    expected[indices or list(range(7))]=np.arange(count)//width
    np.testing.assert_array_equal(owners.numpy(),expected)
    try:
        wp.launch(owner_by_chunk,1,inputs=[owners,wp.array([7],dtype=wp.int32),total])
        raise AssertionError("batch accepted an invalid output index")
    except (ValueError,RuntimeError):
        pass
    np.testing.assert_array_equal(owners.numpy(),expected)
    np.testing.assert_array_equal(total.numpy(),[expected_sum])
# Same program and item count, different hidden extents. Losing the
# final scatter must restore both atomic bindings and every typed field.
for shape in ((3,5,7),(5,7,3)):
    size=int(np.prod(shape))
    codes=wp.zeros(shape,dtype=wp.uint16)
    output=wp.zeros(size,dtype=int)
    tally=wp.array([2],dtype=int)
    bits=wp.zeros(4,dtype=wp.uint32)
    arrays=[codes,output,tally,bits]
    reverse=np.arange(size,dtype=np.int32)[::-1].copy()
    reverse[-1]=size
    before=[a.numpy().copy() for a in arrays]
    try:
        wp.launch(masked_volume,shape,inputs=[codes,wp.array(reverse,dtype=int),output,tally,bits])
        raise AssertionError("invalid final scatter accepted")
    except (ValueError,RuntimeError):
        pass
    for field,old in zip(arrays,before):
        np.testing.assert_array_equal(field.numpy(),old)
    reverse[-1]=0
    wp.start_kernel_trace()
    wp.launch(masked_volume,shape,inputs=[codes,wp.array(reverse,dtype=int),output,tally,bits])
    volume,=wp.stop_kernel_trace()
    if volume["backend"]=="cpu":
        assert volume["execution_path"]=="compiled_cpu_sparse",volume
    np.testing.assert_array_equal(codes.numpy(),(65535-np.arange(size)).reshape(shape))
    np.testing.assert_array_equal(output.numpy(),-reverse)
    np.testing.assert_array_equal(tally.numpy(),[size+2])
    np.testing.assert_array_equal(bits.numpy(),[2**32-1]*3+[511])

assert switched_count.execution_mode=="standard"
out = wp.zeros(37,dtype=int)
counter = wp.array([5],dtype=int)
wp.launch(switched_count,37,inputs=[out,counter,1])
np.testing.assert_array_equal(out.numpy(),np.arange(37))
np.testing.assert_array_equal(counter.numpy(),[5])
wp.launch(switched_count,37,inputs=[out,counter,0])
np.testing.assert_array_equal(counter.numpy(),[41])
assert indirect_segments.execution_mode=="standard"
group = Group()
offsets = wp.array([0,2,2,3],dtype=int)
ids = wp.array([2,0,1],dtype=int)
dest = wp.zeros(3,dtype=wp.float64)
record = Record()
wp.launch(optional_vector,3,inputs=[record,0,dest])
np.testing.assert_array_equal(dest.numpy(),[2.,2.,2.])
try:
    wp.launch(optional_vector,3,inputs=[record,1,dest])
    raise AssertionError("missing vector accepted")
except ValueError:
    pass
np.testing.assert_array_equal(dest.numpy(),[2.,2.,2.])
record.point=wp.array(np.arange(9,dtype=np.float64).reshape(3,3),dtype=wp.vec3d)
wp.launch(optional_vector,3,inputs=[record,1,dest])
np.testing.assert_array_equal(dest.numpy(),[7.,1.,4.])
dest.fill_(11.)
try:
    wp.launch(optional_vector,3,inputs=[record,2,dest])
    raise AssertionError("missing matrix accepted")
except ValueError:
    pass
np.testing.assert_array_equal(dest.numpy(),[11.,11.,11.])
record.ledger=wp.zeros((3,2),dtype=wp.float64)
wp.launch(optional_vector,3,inputs=[record,2,dest])
np.testing.assert_array_equal(record.ledger.numpy(),[[0.,2.],[0.,0.],[0.,1.]])
assert optional_update.execution_mode=="standard"
wp.launch(optional_update,3,inputs=[group,0,dest])
np.testing.assert_array_equal(dest.numpy(),[1.,1.,1.])
for missing in (None,wp.zeros(2,dtype=wp.float64)):
    group.values = missing
    try:
        wp.launch(optional_update,3,inputs=[group,1,dest])
        raise AssertionError("missing or short output accepted")
    except ValueError:
        pass
    np.testing.assert_array_equal(dest.numpy(),[1.,1.,1.])
group.values = wp.array([1.,2.,3.],dtype=wp.float64)
wp.launch(optional_update,3,inputs=[group,1,dest])
np.testing.assert_array_equal(group.values.numpy(),[2.,3.,4.])
np.testing.assert_array_equal(dest.numpy(),[2.,3.,4.])
group.values = None
wp.launch(indirect_segments,3,inputs=[offsets,ids,group,0,dest])
np.testing.assert_array_equal(dest.numpy(),[0.,0.,0.])
group.owner = wp.array([1,0,1],dtype=int)
group.values = wp.array([2.,5.],dtype=wp.float64)
wp.launch(indirect_segments,3,inputs=[offsets,ids,group,1,dest])
np.testing.assert_array_equal(dest.numpy(),[10.,0.,2.])
group.owner.assign(np.array([1,0,-1],dtype=np.int32))
for case in ("negative","past_end","missing_values","missing_map"):
    if case=="past_end":
        group.owner.assign(np.array([1,0,2],dtype=np.int32))
    if case=="missing_values":
        group.owner.assign(np.array([1,0,1],dtype=np.int32))
        group.values=None
    if case=="missing_map":
        group.owner=None
    try:
        wp.launch(indirect_segments,3,inputs=[offsets,ids,group,1,dest])
        raise AssertionError(case)
    except ValueError:
        pass
    np.testing.assert_array_equal(dest.numpy(),[10.,0.,2.])
signed = np.array([-2147483648,-7,0,1,33,2147483647,-2,5],dtype=np.int32)
magnitudes = np.abs(signed)
src = wp.array(signed,dtype=int)
plain = wp.zeros(len(signed),dtype=int)
scaled = wp.zeros(len(signed),dtype=wp.float64)
wp.launch(integer_magnitude,len(signed),inputs=[src,plain])
wp.launch(grouped_magnitude,len(signed),inputs=[src,scaled])
np.testing.assert_array_equal(plain.numpy(),magnitudes)
np.testing.assert_array_equal(scaled.numpy(),np.roll(magnitudes.astype(np.float64)/6.,1))
assert segmented_total.execution_mode=="standard"
result=wp.zeros(4,dtype=wp.float64)
empty=wp.zeros(0,dtype=wp.float64)
wp.launch(segmented_total,4,inputs=[None,None,None,empty,0,0.,result])
np.testing.assert_array_equal(result.numpy(),np.ones(4))
ends=wp.array([0,2,2,2,3],dtype=int)
terms=wp.array([1.,2.,4.],dtype=wp.float64)
mult=wp.array([2.,3.,5.],dtype=wp.float64)
extra=wp.array([1.,3.,5.,7.],dtype=wp.float64)
valid=[ends,terms,mult,extra,1,2.,result]
wp.launch(segmented_total,4,inputs=valid)
expected=[11.,7.,11.,35.]
np.testing.assert_array_equal(result.numpy(),expected)
for index,invalid in [(0,None),(1,None),(2,None),(3,empty),(0,wp.zeros(4,dtype=int)),
                      (0,wp.array([0,0,-1,1,3],dtype=int)),(2,wp.zeros(2,dtype=wp.float64))]:
    args=valid.copy()
    args[index]=invalid
    try:
        wp.launch(segmented_total,4,inputs=args)
        raise AssertionError("invalid range bounds")
    except (ValueError,RuntimeError):
        pass
    np.testing.assert_array_equal(result.numpy(),expected)
ends.assign(np.array([0,2,2,2,4],dtype=np.int32))
try:
    wp.launch(segmented_total,4,inputs=valid)
    raise AssertionError("stale offset check")
except (ValueError,RuntimeError):
    pass
np.testing.assert_array_equal(result.numpy(),expected)
assert rotate3.execution_mode==rotate2.execution_mode=="checked_parallel"
shape=(3,5,11)
d,r,c=np.indices(shape,dtype=np.int32)
planes=Plane()
planes.data=wp.array(d-r+c,dtype=int)
result=wp.zeros(shape,dtype=int)
launch=wp.launch(rotate3,shape,inputs=[planes,result,0],record_cmd=True)
launch.launch()
expected=np.roll(d-r+c+10000*d+100*r+c,1,axis=2)
np.testing.assert_array_equal(result.numpy(),expected)
result.zero_()
launch.set_dim((2,3,7))
launch.launch()
partial=np.zeros(shape,dtype=np.int32)
partial[:2,:3,1:8]=expected[:2,:3,1:8]
np.testing.assert_array_equal(result.numpy(),partial)
for dims,bias in [(shape,1),((3,5,12),0),((3,6,10),0),((4,2,1),0)]:
    try:
        wp.launch(rotate3,dims,inputs=[planes,result,bias])
        raise AssertionError("invalid 3D launch")
    except (RuntimeError,ValueError):
        pass
    np.testing.assert_array_equal(result.numpy(),partial)
src=wp.array(r[0]+c[0],dtype=wp.float64)
out=wp.zeros_like(src)
wp.launch(rotate2,shape[1:],inputs=[src,out])
np.testing.assert_array_equal(out.numpy(),np.roll(101*r[0]+2*c[0],1,axis=1))
enabled=wp.array(np.arange(7,dtype=np.int32))
disabled=wp.zeros(0,dtype=int)
paired_result=wp.zeros(7,dtype=int)
cmd=wp.launch(paired,7,inputs=[disabled,disabled,paired_result],record_cmd=True)
cmd.launch()
np.testing.assert_array_equal(paired_result.numpy(),np.full(7,7))
try:
    cmd.set_param_at_index(0,enabled)
    cmd.launch()
    raise AssertionError("missing companion array")
except (ValueError,RuntimeError):
    pass
np.testing.assert_array_equal(paired_result.numpy(),np.full(7,7))
wp.launch(paired,7,inputs=[enabled,enabled,paired_result])
np.testing.assert_array_equal(paired_result.numpy(),7+np.arange(7)**2)
assert optional_layer.execution_mode==required_layer.execution_mode=="standard"
values=wp.zeros(7,dtype=int)
empty_rows=wp.zeros((0,3),dtype=int)
wp.launch(optional_layer,7,inputs=[empty_rows,values])
np.testing.assert_array_equal(values.numpy(),np.full(7,11))
data=np.arange(28,dtype=np.int32).reshape(7,4)
wp.launch(optional_layer,7,inputs=[wp.array(data),values])
for kernel,shape in [(optional_layer,(7,2)),(optional_layer,(7,0)),(optional_layer,(6,3)),(required_layer,(0,3))]:
    try:
        wp.launch(kernel,7,inputs=[wp.zeros(shape,dtype=int),values])
        raise AssertionError("unsafe table dimensions")
    except ValueError as exc:
        assert "table" in str(exc),exc
    np.testing.assert_array_equal(values.numpy(),11+data[:,:3].sum(axis=1))
assert sweep.execution_mode=="checked_parallel"
assert stencil.execution_mode=="standard"
for precision in (wp.float32,wp.float64):
    raw=(np.arange(3*5*7).reshape(3,5,7)/7.).astype(precision)
    source=wp.array(raw,dtype=precision)
    dest=wp.zeros(raw.shape,dtype=precision)
    wp.launch(stencil,raw.shape,inputs=[source,dest])
    np.testing.assert_array_equal(dest.numpy(),raw+0.25)
    specialized=wp.overload(sweep,{"x":wp.array3d(dtype=precision)})
    wp.launch(specialized,35,inputs=[source,dest,7])
    expected=raw.cumsum(axis=0,dtype=np.float64).astype(precision)
    np.testing.assert_array_equal(dest.numpy(),expected)
    for dim,width in [(36,7),(35,6),(35,0)]:
        try:
            wp.launch(specialized,dim,inputs=[source,dest,width])
            raise AssertionError("invalid sweep")
        except (RuntimeError,ValueError):
            pass
        np.testing.assert_array_equal(dest.numpy(),expected)
    other=wp.float32 if precision==wp.float64 else wp.float64
    wrong=wp.zeros(raw.shape,dtype=other)
    for first,second in [(source,wrong),(wrong,wrong)]:
        try:
            wp.launch(specialized,35,inputs=[first,second,7])
            raise AssertionError("invalid sweep precision")
        except (RuntimeError,ValueError):
            pass
    np.testing.assert_array_equal(wrong.numpy(),np.zeros_like(raw))
for dtype, expected in [(int,np.int32),(float,np.float32),(np.float64,np.float64),(np.int64,np.int64)]:
    assert wp.zeros(1,dtype=dtype).numpy().dtype == expected
    assert wp.types.type_size_in_bytes(dtype)==np.dtype(expected).itemsize
assert wp.types.vector(3,int) is wp.vec3i
assert wp.types.vector(2,float) is wp.vec2f
assert clipped.execution_mode=="standard"
assert clipped_indirect.execution_mode=="checked_parallel"
raw=np.array([np.nan,np.inf,-np.inf,-4.,0.,-0.,2.,4.],dtype=np.float64)
src=wp.array(raw,dtype=wp.float64)
dst=wp.zeros(len(raw),dtype=wp.float64)
order=wp.array(np.arange(7,-1,-1,dtype=np.int32),dtype=int)
for flag in [0,-1,2]:
    weights=wp.array(np.full(0 if flag==0 else len(raw),2.),dtype=wp.float64)
    expected=np.array([-2.,3.,-2.,-2.,0.,-0.,2.,3.])
    if flag:
        expected*=-2.
    for kernel,params,result in [(clipped,[],expected),(clipped_indirect,[order],expected[::-1])]:
        wp.launch(kernel,len(raw),inputs=params+[src,dst,weights,flag])
        np.testing.assert_array_equal(dst.numpy(),result)
        np.testing.assert_array_equal(np.signbit(dst.numpy()),np.signbit(result))
n=137
work=17
rows=np.arange(n,dtype=np.int32)[::-1].copy()
data=np.arange(n*3,dtype=np.float64).reshape(n,3)
s=State()
s.rows=wp.array(rows,dtype=wp.int32)
s.visits=wp.array([9],dtype=wp.int32)
s.table=wp.zeros((n,2),dtype=wp.vec3d)
x=wp.array(data,dtype=wp.vec3d)
assert process.execution_mode=='checked_parallel'
wp.launch(process,work,inputs=[s,x,work])
weight=np.clip(np.arange(n)-1,0,4)
q=data[:,[1,0,2]]*[1.,2.,1.]*weight[:,None]
expected=np.stack((q,np.cross(q,data)),axis=1)[::-1].copy()
np.testing.assert_array_equal(s.table.numpy(),expected)
total=9+2*int(weight.sum())
np.testing.assert_array_equal(s.visits.numpy(),[total])
for step,bad,reason in [(work,-1,"index"),(work,n,"index"),(work,1,"more than one"),(0,n-1,"integer")]:
    rows[0]=bad
    s.rows=wp.array(rows,dtype=wp.int32)
    try:
        wp.launch(process,work,inputs=[s,x,step])
        raise AssertionError(reason)
    except (ValueError,RuntimeError) as exc:
        assert reason in str(exc),exc
    np.testing.assert_array_equal(s.table.numpy(),expected)
    np.testing.assert_array_equal(s.visits.numpy(),[total])
# Overlapping storage must be represented by one argument.
saved=s.visits
s.visits=s.rows
try:
    wp.launch(process,work,inputs=[s,x,work])
    raise AssertionError("overlapping alias")
except ValueError as exc:
    assert "overlaps" in str(exc)
s.visits=saved
# Rows 0 and 136 share worker zero. Repeated writes are sequential.
rows[0]=0
s.rows=wp.array(rows,dtype=wp.int32)
wp.launch(process,work,inputs=[s,x,work])
np.testing.assert_array_equal(s.table.numpy(),expected)
np.testing.assert_array_equal(s.visits.numpy(),[2*total-9])
assert save_history.execution_mode=="checked_parallel"
h=History()
h.enabled=0
history_output=wp.zeros(n,dtype=wp.float64)
with wp.ScopedCapture() as no_history:
    wp.launch(save_history,n,inputs=[h,x,history_output])
h.enabled=1
wp.capture_launch(no_history.graph)
np.testing.assert_array_equal(history_output.numpy(),data[:,1])
history_output.fill_(-2.)
try:
    wp.launch(save_history,n,inputs=[h,x,history_output])
    raise AssertionError("wrote to missing history")
except (ValueError,RuntimeError) as exc:
    assert "index" in str(exc),exc
np.testing.assert_array_equal(history_output.numpy(),-2.)
h.last=wp.zeros_like(history_output)
wp.launch(save_history,n,inputs=[h,x,history_output])
np.testing.assert_array_equal(h.last.numpy(),data[:,1])
flags=wp.array([1024,2048,4096],dtype=wp.int32)
data[4,1]=np.nan
data[9,2]=np.inf
x=wp.array(data,dtype=wp.vec3d)
wp.launch(signal,n,inputs=[x,flags])
np.testing.assert_array_equal(flags.numpy(),[1024+512+127,2048+256+127,4096+127])
assert alias_values.execution_mode=="checked_parallel"
array=wp.zeros(n,dtype=wp.float64)
rev=wp.array(np.arange(n,dtype=np.int32)[::-1].copy(),dtype=wp.int32)
sign_input=wp.array([-2147483648,-1,0,1,2147483647],dtype=wp.int32)
vector_input=wp.array(np.repeat([[1.,0.44,2.]],5,axis=0),dtype=wp.vec3d)
copy_output=wp.zeros((5,8),dtype=wp.float64)
wp.launch(copy_vectors,5,inputs=[sign_input,vector_input,copy_output])
expected_copy=np.repeat([[1.,0.4,124.99999237060547,3.,float(np.float32(.44)),1.,
                          float(np.float32(1.e-15)),float(np.float32(1.)-np.float32(.495))]],5,axis=0)
expected_copy[:2,0]=-1.
np.testing.assert_array_equal(copy_output.numpy(),expected_copy)

table_output=wp.zeros(3,dtype=wp.float64)
table_indices=wp.array([-1,0,35],dtype=wp.int32)
wp.launch(table_rows,3,inputs=[table_indices,table_output])
np.testing.assert_array_equal(table_output.numpy(),[-1.,1.,36.])
table_indices.assign(np.array([1,36,2],dtype=np.int32))
try:
    wp.launch(table_rows,3,inputs=[table_indices,table_output])
    raise AssertionError("out-of-range local index")
except (ValueError,RuntimeError) as exc:
    assert "index" in str(exc),exc
np.testing.assert_array_equal(table_output.numpy(),[-1.,1.,36.])
counts=Counters()
counts.counts=wp.empty(0,dtype=wp.int64)
destination=wp.zeros(n,dtype=int)
wp.launch(optional_counts,n,inputs=[counts,rev,destination])
np.testing.assert_array_equal(destination.numpy(),np.arange(n)[::-1])
counts.counts=wp.array(np.array([2**60+1],dtype=np.int64),dtype=wp.int64)
destination.fill_(-1)
if optional_counts.requires_empty:
    try:
        wp.launch(optional_counts,n,inputs=[counts,rev,destination])
        raise AssertionError("nonempty wide integer binding accepted")
    except (ValueError,RuntimeError) as exc:
        assert "empty int64" in str(exc),exc
    np.testing.assert_array_equal(destination.numpy(),-1)
    np.testing.assert_array_equal(counts.counts.numpy(),[2**60+1])
else:
    wp.launch(optional_counts,n,inputs=[counts,rev,destination])
    np.testing.assert_array_equal(counts.counts.numpy(),[2**60+1+n])
original=np.arange(n,dtype=np.uint32)*np.uint32(268435457)
words=wp.array(original,dtype=wp.uint32)
high=wp.zeros(n,dtype=wp.int32)
roundtrip=wp.zeros_like(words)
wp.launch(packed_words,n,inputs=[words,rev,high,roundtrip])
masks=wp.array(np.array([0,2147483648,33],np.uint32),dtype=wp.uint32)
marks=wp.array(np.array([31,0,63,32,65,31,33]*47,np.int32),dtype=wp.int32)
wp.start_kernel_trace()
wp.launch(bitset,marks.size,inputs=[marks,masks])
bit_update,=wp.stop_kernel_trace()
if bit_update["backend"]=="cpu":
    assert bit_update["execution_path"] in ("compiled_cpu_sparse","compiled_cpu"),bit_update
np.testing.assert_array_equal(masks.numpy(),[2147483649,2147483651,35])
try:
    wp.launch(bitset,2,inputs=[wp.array([30,96],dtype=wp.int32),masks])
    raise AssertionError("out of bounds atomic accepted")
except ValueError as exc:
    assert "index" in str(exc),exc
np.testing.assert_array_equal(masks.numpy(),[2147483649,2147483651,35])

assert packed_words.execution_mode in ("standard","checked_parallel")
np.testing.assert_array_equal(high.numpy(),(original >> 28)[::-1])
np.testing.assert_array_equal(roundtrip.numpy(),original[::-1])
assert indexed_lane.execution_mode=="checked_parallel"
wp.start_kernel_trace(timing=True)
wp.launch(indexed_lane,1,inputs=[wp.vec3d(1.,2.,3.),rev,array])
wp.launch(indexed_lane,n,inputs=[wp.vec3d(1.,2.,3.),rev,array])
sample,=wp.stop_kernel_trace()
assert sample["launches"]==2 and sample["single_worker_launches"]==1
assert sample["synchronized_wall_s"]>0
if sample["backend"]=="cpu":
    assert sample["execution_path"] in ("checked_cpu_interpreter","checked_cpu_blocks")
else:
    assert sample["execution_path"]=="checked_device_interpreter"
ix=np.arange(n)
np.testing.assert_array_equal(array.numpy(),np.where((ix%2==0)!=(ix>67),1.+ix%3,-1.)[::-1])
command=wp.launch(alias_values,n,inputs=[array,array,rev,0],record_cmd=True)
with wp.ScopedCapture() as exact_alias:
    command.launch()
wp.capture_launch(exact_alias.graph)
np.testing.assert_array_equal(array.numpy(),2*np.arange(n,0,-1))
detached=wp.zeros_like(array)
command.set_param_at_index(0,detached)
command.launch()
np.testing.assert_array_equal(array.numpy(),np.arange(n,0,-1))
wp.capture_launch(exact_alias.graph)
before=wp.device_stats()
wp.capture_launch(exact_alias.graph)
after=wp.device_stats()
assert before["allocations"]==after["allocations"]
assert after["d2d_bytes"]-before["d2d_bytes"]<n*8
np.testing.assert_array_equal(array.numpy(),2*np.arange(n,0,-1))
try:
    wp.launch(alias_values,n,inputs=[array,array,rev,1])
    raise AssertionError("read through another worker's alias")
except (ValueError,RuntimeError) as exc:
    assert "conflict" in str(exc)
np.testing.assert_array_equal(array.numpy(),2*np.arange(n,0,-1))
"#;
fn translate(source: &str, enabled: Option<&str>) -> warp_import::Result<warp_import::Translation> {
    let report = warp_import::audit_modes(
        Path::new("tests/checked.rs"),
        source,
        None,
        None,
        Some("0"),
        enabled,
    )?;
    warp_import::select(report.findings, "process")
}

const INDEX_APPEND: &str = r#"
import warp as wp
@wp.kernel
def collect_indices(keys:wp.array(dtype=int),active:wp.array(dtype=int),owner:wp.array(dtype=int)):
    i=wp.tid()
    key=keys[i]
    if key>=0:
        slot=wp.atomic_add(active,0,1)
        active[1+slot]=i
    else:
        owner[-1-key]=i
"#;

#[test]
fn checked_index_append_requires_exclusive_single_use() {
    let source = INDEX_APPEND;
    let kernel = named_record(source, "collect_indices").unwrap();
    assert!(kernel.checked && !kernel.ordered);
    assert!(kernel.rust.contains("flags.compact_indices"));
    assert!(kernel.rust.contains("fn compiled_rows"));
    for changed in [
        source.replace("key=keys[i]", "key=keys[i]+active.shape[0]"),
        source.replace("key=keys[i]", "key=keys[i]+active[0]"),
        source.replace("key=keys[i]", "key=keys[i]\n    i=0"),
        source.replace("active,0,1", "active,0,2"),
        source.replace("[1+slot]=i", "[1+slot]=key"),
        source.replace("[1+slot]=i", "[1+slot]=i\n        owner[0]=slot"),
        source
            .replace("if key>=0:", "for repeat in range(2):")
            .replace("    else:\n        owner[-1-key]=i", ""),
    ] {
        assert!(
            named_record(&changed, "collect_indices").is_err(),
            "{changed}"
        );
    }
}

#[test]
fn fallback_is_explicit_and_checks_helper_and_storage_types() {
    assert!(translate(SOURCE, None).is_err());
    assert!(translate(SOURCE, Some("maybe")).is_err());
    let kernel = translate(SOURCE, Some("1")).unwrap();
    assert!(kernel.checked && !kernel.ordered && !kernel.indirect);
    for (a, b) in [
        ("return a + b;", "return a + b + b;"),
        ("return a + b;", "return a + sub(b);"),
        ("return a + b;", "return a + b; b++;"),
        ("limit=i-1", "limit=wp.float64(i)"),
        ("limit=i-1", "lim=i-1"),
        (
            "wp.atomic_add(s.visits,0,v.count)",
            "s.visits[0]=wp.atomic_add(s.visits,0,v.count)",
        ),
        (
            "wp.atomic_add(s.visits,0,v.count)",
            "wp.atomic_add(s.visits,0,s.visits[0])",
        ),
        ("at=s.rows[i]", "if i>0:\n            at=s.rows[i]"),
        ("s.table[at,0]=q", "s.table[at]=q"),
        ("s.table[at,0]=q", "s.table[at,0]=v.count"),
        ("q=v.value", "q=wp.unknown(v.value)"),
        ("q=v.value", "q=wp.vec2d(v.value)"),
    ] {
        let changed = SOURCE.replace(a, b);
        assert_ne!(changed, SOURCE);
        assert!(translate(&changed, Some("1")).is_err(), "{changed}");
    }
}
#[test]
fn range_vector_access_uses_whole_records() {
    let kernel = named_record(SOURCE, "process_vectors").unwrap();
    assert!(kernel.rust.contains(".write_record(base,record)"));
    assert!(kernel.rust.contains(".read_record::<3>(base)"));
}

fn named_record(source: &str, kernel: &str) -> warp_import::Result<warp_import::Translation> {
    let report = warp_import::audit_modes(
        Path::new("tests/checked.rs"),
        source,
        None,
        None,
        Some("0"),
        Some("1"),
    )?;
    warp_import::select(report.findings, kernel)
}
fn record(source: &str) -> warp_import::Result<warp_import::Translation> {
    named_record(source, "group_channels")
}

#[test]
fn local_array_members_require_one_unconditional_typed_binding() {
    assert!(record(RECORDS).unwrap().checked);
    for change in [
        "",
        "if i>0:\n        request.data=data",
        "request.data=idx",
        "request.data=data\n    request.data=out",
        "for p in range(2):\n        request.data=data",
    ] {
        let invalid = RECORDS.replace("request.data=data", change);
        assert!(record(&invalid).is_err(), "{change}");
    }
    for (before, after) in [
        ("wp.atomic_add(out,dest,v)", "wp.atomic_add(out,dest,v[0])"),
        (
            "    data:wp.array(dtype=wp.vec3d)",
            "    data:wp.array2d(dtype=wp.vec3d)",
        ),
        ("v=read_vector(request,i)", "v=read_vector(request,i)[0]"),
    ] {
        let invalid = RECORDS.replace(before, after);
        assert_ne!(invalid, RECORDS);
        assert!(record(&invalid).is_err(), "{after}");
    }
}

#[test]
fn conditional_locals_require_the_same_unchanged_predicate() {
    let src = SOURCE.replace(
        "q=v.value",
        "left=i>1\n        right=i<10\n        if left!=right:\n            saved=v.value\n        q=v.value\n        if left!=right and at>=0:\n            q=saved",
    );
    assert!(translate(&src, Some("1")).unwrap().checked);
    for change in [
        "left=not left",
        "left,right=right,left",
        "if i>0:\n            right=False",
        "for j in range(2):\n            left=right",
    ] {
        let invalid = src.replace("q=v.value", &format!("{change}\n        q=v.value"));
        assert!(translate(&invalid, Some("1")).is_err(), "{change}");
    }
    let invalid = src.replace("left!=right and", "left!=right or");
    assert!(translate(&invalid, Some("1")).is_err());
}
#[test]
#[ignore = "requires Python with NumPy and an explicit test device"]
fn dynamic_records_and_rollback() {
    let dir = std::env::temp_dir().join(format!("wp-checked-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let script = dir.join("case.py");
    let ext = dir.join("ext");
    let programs = shared_source();
    fs::write(
        &script,
        format!(
            "{SOURCE}\n{LOOP_FIXTURE}\n{INDEX_APPEND}\n{PARTIALS}\n{COLUMN}\n{programs}\n{DRIVER}\n{REDUCTIONS}\n{VERIFY_RECORDS}\n{COLUMNS}\n{CHECK_COLUMNS}"
        ),
    )
    .unwrap();
    let device = std::env::var("DW_TEST_DEVICE").unwrap_or("cpu".into());
    let backend = warp_import::build_backend(&device).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_warp-import"));
    let build = command
        .arg("build")
        .arg(&script)
        .arg(&ext)
        .arg(backend)
        .arg("--strict")
        .args((!cfg!(debug_assertions)).then_some("--release"))
        .env("WARP_FLOAT", "f64")
        .env("WARP_ORDERED", "0")
        .env("WARP_CHECKED", "1")
        .status()
        .unwrap();
    assert!(build.success());
    let python = std::env::var_os("WARP_TEST_PYTHON").unwrap_or("python3".into());
    let status = Command::new(python)
        .arg("-B")
        .arg(&script)
        .env("PYTHONPATH", &ext)
        .env("GPU_EXECUTION_DEVICE", &device)
        .env("GPU_EXECUTION_QUEUE_WIDTH", "17")
        .status()
        .unwrap();
    assert!(status.success());
    fs::remove_dir_all(dir).unwrap();
}
const COLUMNS: &str = r#"
@wp.struct
class Coefficient:
    index: int
    weight: wp.float64
    factor: wp.float32

@wp.kernel
def read_coefficients(rows:wp.array(dtype=Coefficient),order:wp.array(dtype=int),output:wp.array(dtype=wp.float64)):
    i=wp.tid()
    row=rows[order[i]]
    output[i]=wp.acos(row.weight)+wp.log2(wp.float64(row.factor))+wp.float64(row.index+rows.shape[0])
"#;
const CHECK_COLUMNS: &str = r#"
first=Coefficient()
first.index=-2
first.weight=0.5
first.factor=2.0
assert first.numpy_value()==(-2,0.5,2.)
second=Coefficient()
second.index=5
second.weight=-0.125
second.factor=0.25
rows=wp.array([first,second],dtype=Coefficient)
assert rows.dtype is Coefficient and rows.shape==(2,)
order=wp.array([1,0,1],dtype=int)
output=wp.zeros(3,dtype=wp.float64)
first.weight=1.
with wp.ScopedCapture() as table_plan:
    wp.launch(read_coefficients,3,inputs=[rows,order,output])
wp.capture_launch(table_plan.graph)
expected=np.array([np.arccos(-.125)+5.,np.arccos(.5)+1.,np.arccos(-.125)+5.])
np.testing.assert_allclose(output.numpy(),expected,rtol=2.e-15,atol=0.)
original=output.numpy().copy()
order.assign(np.array([0,1,2],np.int32))
try:
    wp.capture_launch(table_plan.graph)
    raise AssertionError("accepted invalid record index")
except (RuntimeError,ValueError):
    pass
np.testing.assert_array_equal(output.numpy(),original)
bad=Coefficient()
bad.index=1<<32
for invalid in ([first,1],[None],[bad]):
    try:
        wp.array(invalid,dtype=Coefficient)
        raise AssertionError("accepted mixed record types")
    except (TypeError,ValueError,OverflowError):
        pass
"#;

#[test]
fn numerical_record_columns_require_immutable_cells_and_fixed_scalar_types() {
    let kernel = named_record(COLUMNS, "read_coefficients").unwrap();
    assert!(kernel.checked && !kernel.ordered);
    let inputs: Vec<_> = kernel
        .arguments
        .iter()
        .filter_map(warp_import::Argument::record_column)
        .collect();
    assert_eq!(
        inputs,
        [
            ("Coefficient", "index"),
            ("Coefficient", "weight"),
            ("Coefficient", "factor")
        ]
    );
    for (a, b) in [
        (
            "row=rows[order[i]]",
            "row=rows[order[i]]\n    row.weight=wp.float64(1.)",
        ),
        ("row=rows[order[i]]", "row=rows[order[i]]\n    rows[0]=row"),
        ("weight: wp.float64", "weight: wp.array(dtype=wp.float64)"),
        ("weight: wp.float64", "weight: wp.vec2d"),
        (
            "wp.array(dtype=Coefficient)",
            "wp.array2d(dtype=Coefficient)",
        ),
        ("factor: wp.float32", "weight: wp.float32"),
    ] {
        let changed = COLUMNS.replace(a, b);
        assert_ne!(changed, COLUMNS);
        assert!(named_record(&changed, "read_coefficients").is_err(), "{b}");
    }
}

#[test]
fn control_snapshots_require_static_disjoint_indices() {
    let kernel = named_record(SOURCE, "atomic_queue").unwrap();
    assert!(kernel.rust.contains("snapshot_"));
    for change in ["flags[1]", "flags[which]"] {
        let source = SOURCE.replace("flags[2]>which", &format!("{change}>which"));
        assert!(named_record(&source, "atomic_queue").is_err());
    }
    let dynamic = SOURCE.replace("wp.atomic_add(flags,1,1)", "wp.atomic_add(flags,which,1)");
    assert!(named_record(&dynamic, "atomic_queue").is_err());
    let edited = SOURCE.replace("    if lanes>1:", "    lanes=2\n    if lanes>1:");
    assert!(named_record(&edited, "segmented_cap").is_err());
}
