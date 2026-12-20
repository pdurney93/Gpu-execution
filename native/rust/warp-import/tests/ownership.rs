// SPDX-License-Identifier: AGPL-3.0-only
//! Counterexamples to unsafe write ownership and batch expansion.
use warp_import::{audit, translate};

const REPRODUCERS: &str = r#"
import warp as wp

@wp.kernel
def relocate(src:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64),width:int):
    i=wp.tid()
    group=i//width
    group ^= 1
    v=src[i]
    if width==1:
        out[group]=v
    else:
        wp.tile_store(out,wp.tile_sum(wp.tile(v)),offset=group)

@wp.kernel
def flat(grid:wp.array2d(dtype=int),out:wp.array(dtype=int)):
    r,c=wp.tid()
    k=r*grid.shape[1]+c
    k,tmp=0,k
    out[k]=tmp

@wp.func
def choose(t:int,ids:wp.array(dtype=wp.int32)):
    if ids.shape[0]>0:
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
def evaluate_intervals(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.int32),p:wp.array(dtype=int)):
    acc=wp.vec2i(0,0)
    bounds=intervals(wp.tid(),x.shape[0],p)
    for ix in range(bounds[0],bounds[1],bounds[2]):
        j=choose(ix,p)
        acc[0]+=1
        out[j]=acc[0]
"#;

#[test]
fn augmented_tile_permutations_are_never_elided() {
    // Width one must swap 10 and 20. This lowering supports contiguous tiles only.
    for mutation in [
        "group ^= 1",
        "group += 1",
        "group, tmp = 0, group",
        "if i == 1:\n        group=0",
        "for n in range(2):\n        group+=n",
    ] {
        let source = REPRODUCERS.replace("group ^= 1", mutation);
        assert!(translate(&source, "relocate").is_err(), "{mutation}");
    }
    assert!(translate(&REPRODUCERS.replace("group ^= 1", ""), "relocate").is_ok());
}

#[test]
fn no_flattened_owner_survives_a_conflicting_definition() {
    for mutation in [
        "k,tmp=0,k",
        "if r>0:\n        k,tmp=0,k",
        "k ^= 1",
        "for j in range(3):\n        k,tmp=0,k",
        "while k>0:\n        k,tmp=0,k",
    ] {
        let source = REPRODUCERS.replace("k,tmp=0,k", mutation);
        assert!(translate(&source, "flat").is_err(), "{mutation}");
    }
    let stride = REPRODUCERS.replace(
        "k=r*grid.shape[1]+c\n    k,tmp=0,k",
        "n=grid.shape[1]\n    n,tmp=0,n\n    k=r*n+c",
    );
    assert!(translate(&stride, "flat").is_err());
    let alias = REPRODUCERS
        .replace("k,tmp=0,k", "tmp=k\n    slot=k\n    slot,tmp=0,k")
        .replace("out[k]", "out[slot]");
    assert!(translate(&alias, "flat").is_err());
    let safe = REPRODUCERS.replace("k,tmp=0,k", "tmp=k");
    assert!(translate(&safe, "flat").is_ok());
}

#[test]
fn batch_expansion_needs_independent_logical_items() {
    // The vector counter in the original batch would produce 1,2,3,4,5.
    for mutation in [
        "acc[0]+=1",
        "if ix>0:\n            acc[0]+=1",
        "acc=wp.vec2i(ix,0)",
        "if ix>0:\n            return",
        "if ix>0:\n            break",
        "out[j]=wp.tid()",
    ] {
        let source = REPRODUCERS.replace("acc[0]+=1", mutation);
        assert!(
            translate(&source, "evaluate_intervals").is_err(),
            "{mutation}"
        );
    }
    let scalar = REPRODUCERS
        .replace("acc=wp.vec2i(0,0)", "acc=int(0)")
        .replace("acc[0]", "acc");
    for mutation in ["acc+=1", "acc,tmp=ix,acc", "if ix>0:\n            acc+=1"] {
        assert!(
            translate(&scalar.replace("acc+=1", mutation), "evaluate_intervals").is_err(),
            "{mutation}"
        );
    }
    assert!(translate(
        &REPRODUCERS.replace("acc[0]+=1", "if ix>0:\n            continue"),
        "evaluate_intervals"
    )
    .is_ok());
}

#[test]
fn mutation_checks_are_per_lexical_scope() {
    let clean = REPRODUCERS
        .replace("group ^= 1", "")
        .replace("k,tmp=0,k", "tmp=k")
        .replace("acc[0]+=1", "");
    for item in audit(&clean).unwrap() {
        assert!(
            item.result.is_ok(),
            "{}: {:?}",
            item.name,
            item.result.err()
        );
    }
}

#[test]
fn helpers_cannot_smuggle_batch_state_through_the_prelude() {
    let source=REPRODUCERS.replace(
        "@wp.kernel\ndef evaluate_intervals",
        "@wp.func\ndef reserve(table:wp.array(dtype=int)):\n    return wp.atomic_add(table,0,1)\n\n@wp.kernel\ndef evaluate_intervals"
    ).replace("acc=wp.vec2i(0,0)","acc=reserve(out)").replace("acc[0]+=1","").replace("out[j]=acc[0]","out[j]=acc");
    assert!(translate(&source, "evaluate_intervals").is_err());

    let helper = REPRODUCERS
        .replace(
            "@wp.kernel\ndef evaluate_intervals",
            "@wp.func\ndef touch(v:wp.vec2i):\n    v[0]+=1\n\n@wp.kernel\ndef evaluate_intervals",
        )
        .replace("acc[0]+=1", "touch(acc)");
    assert!(translate(&helper, "evaluate_intervals").is_err());
}

#[test]
fn sequential_control_requires_absence_of_thread_identity() {
    let src = r#"
import numpy as np
import warp as wp
_TINY=wp.constant(wp.float64(np.finfo(np.float64).tiny))
@wp.kernel
def solve(a:wp.array2d(dtype=wp.float64),b:wp.array(dtype=wp.float64),n:int):
    for k in range(n):
        j=n-k-1
        if wp.abs(a[j,j]) > _TINY:
            b[j] = b[j] / a[j,j]
"#;
    let t = translate(src, "solve").unwrap();
    assert!(t.single && !t.ordered);
    assert!(t.rust.contains("stage_b") && t.rust.contains("coord_1"));
    for invalid in [
        src.replace("j=n-k-1", "j=wp.tid()+n-k-1"),
        src.replace("import numpy", "import unknown"),
        src.replace("import warp", "np=other\nimport warp"),
    ] {
        assert!(translate(&invalid, "solve").is_err());
    }
}

#[test]
fn require_disjoint_blocks_and_exclusive_summary_storage() {
    let kernel = r#"
@wp.kernel
def partial(a:wp.array(dtype=wp.float64),summary:wp.array(dtype=wp.float64),
            sums:wp.array(dtype=wp.float64),j:int,span:int,w:int):
    t=wp.tid()
    b=t//w
    start=b*span
    total=wp.float64(0.)
    for i in range(start+t%w,wp.min(start+span,a.shape[0]),w):
        a[i]+=wp.float64(0.5)
        total+=a[i]
    if w==1:
        sums[b]=total
    else:
        wp.tile_store(sums,wp.tile_sum(wp.tile(total)),offset=b)
    if t==0:
        summary[j]+=total
"#;
    let t = translate(kernel, "partial").unwrap();
    assert!(!t.single && !t.ordered && !t.partial_tile);
    for invalid in [
        kernel.replace("if t==0:", "if t==1:"),
        kernel.replace("t%w", "t%span"),
        kernel.replace("start=b*span", "start=b*w"),
        kernel.replace("start+span", "start+span+1"),
        kernel.replace("total+=a[i]", "total+=a[i+1]"),
        kernel.replace("total+=a[i]", "total+=summary[0]"),
        kernel.replace("        a[i]+=", "        i=0\n        a[i]+="),
        kernel.replace("    total=wp", "    b+=1\n    total=wp"),
    ] {
        assert!(translate(&invalid, "partial").is_err(), "{invalid}");
    }
}

#[test]
fn indirect_reads_need_disjoint_bands_or_an_independent_set() {
    let source = r#"
@wp.kernel
def stage(v:wp.array2d(dtype=wp.float64),links:wp.array2d(dtype=int)):
    i=wp.tid()
    n=v.shape[1]//2
    for k in range(n):
        j=links[i,k]
        v[i,k+n]=v[j,k]

@wp.func
def incident(x:wp.array(dtype=int),adj:wp.array2d(dtype=int),i:int):
    return x[adj[i,0]]

@wp.kernel
def smooth(x:wp.array(dtype=int),adj:wp.array2d(dtype=int),ids:wp.array(dtype=int)):
    i=ids[wp.tid()]
    x[i]=incident(x,adj,i)
"#;
    let stage = translate(source, "stage").unwrap();
    assert!(stage.rust.contains("link_bounds(v_links,2,false)"));
    let smooth = translate(source, "smooth").unwrap();
    assert!(smooth.rust.contains("independent_rows(v_ids,v_adj)"));
    for invalid in [
        source.replace("v[j,k]", "v[j,k+n]"),
        source.replace("    for k", "    n+=1\n    for k"),
        source.replace("        v[i", "        k+=1\n        v[i"),
        source.replace("        v[i", "        j+=1\n        v[i"),
    ] {
        assert!(translate(&invalid, "stage").is_err());
    }
    assert!(translate(&source.replace("adj[i,0]", "adj[i+1,0]"), "smooth").is_err());
}

#[test]
fn compaction_requires_an_exclusive_pair_and_single_ticket() {
    let source = r#"import warp as wp
@wp.kernel
def compact(ids:wp.array(dtype=int), count:wp.array(dtype=int), items:wp.array(dtype=int), side:wp.array(dtype=int)):
    i=wp.tid()
    if count.shape[0]>0 and ids[i]>=0:
        slot=wp.atomic_add(count,0,1)
        items[slot]=ids[i]
        side[i]=ids[i]
"#;
    let t = translate(source, "compact").unwrap();
    assert!(!t.ordered && !t.single);
    assert!(t.rust.contains("compact_records"));
    for change in [
        "side[i]=slot",
        "side[i]=count[0]",
        "side[i]=items[i]",
        "items[i]=i",
        "index=wp.atomic_add(count,0,1)\n        items[index]=i",
    ] {
        let invalid = source.replace("side[i]=ids[i]", change);
        assert!(translate(&invalid, "compact").is_err(), "{change}");
    }
    for invalid in [
        source.replace("count,0,1", "count,0,2"),
        source.replace("items[slot]", "items[slot+1]"),
        source.replace("if count.shape[0]>0 and ids[i]>=0:", "for j in range(2):"),
    ] {
        assert!(translate(&invalid, "compact").is_err(), "{invalid}");
    }
}

#[test]
fn grouped_scatter_requires_a_stable_common_owner() {
    let source = r#"import warp as wp
@wp.kernel
def accumulate(tags:wp.array(dtype=int),values:wp.array(dtype=wp.float64),dest:wp.array(dtype=wp.float64),prior:wp.array(dtype=wp.float64)):
    i=wp.tid()
    key=tags[i]
    prior[i]=wp.atomic_add(dest,key,values[i])
"#;
    let t = translate(source, "accumulate").unwrap();
    assert!(!t.single && !t.ordered);
    assert!(t.rust.contains("group_rows"));
    let mapped = translate(&source.replace("prior[i]", "prior[key]"), "accumulate").unwrap();
    assert!(
        mapped.rust.contains("#[scatter(v_tags)]"),
        "{}",
        mapped.rust
    );
    for invalid in [
        source.replace("key=tags[i]", "key=tags[i]\n    key^=1"),
        source.replace("key=tags[i]", "key=tags[i]\n    if i>0:\n        key=0"),
        source.replace("key=tags[i]", "key=tags[i]\n    key,x=0,key"),
        source.replace("key=tags[i]", "key=tags[i]\n    tags[i]=0"),
        source.replace("values[i]", "dest[i]"),
        source.replace("key,values[i]", "key+1,values[i]"),
        format!("{source}    wp.atomic_add(dest,0,values[i])\n"),
    ] {
        assert!(translate(&invalid, "accumulate").is_err(), "{invalid}");
    }
}

#[test]
fn line_substitution_is_confined_to_the_originating_worker() {
    let source = r#"import warp as wp
@wp.kernel
def sweep(x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64),w:int,h:int):
    worker=wp.tid()
    for z in range(h):
        row=z*w+worker
        a=x[row]
        if z>0:
            a-=out[row-w]
        out[row]=a
    for n in range(1,h):
        row=(h-1-n)*w+worker
        out[row]+=out[row+w]
"#;
    let t = translate(source, "sweep").unwrap();
    assert!(!t.single && !t.ordered);
    assert_eq!(t.rust.matches("#[sweep(").count(), 2);
    for invalid in [
        source.replace("z>0", "z>=0"),
        source.replace("z>0", "w>0"),
        source.replace("1,h", "0,h"),
        source.replace("h-1-n", "h-n"),
        source.replace("out[row-w]", "out[row+w]"),
        source.replace("out[row]=a", "out[row-w]=a"),
        source.replace("a=x[row]", "row^=1\n        a=x[row]"),
        source.replace(
            "a=x[row]",
            "if z>0:\n            row,old=0,row\n        a=x[row]",
        ),
        source.replace("a=x[row]", "w+=1\n        a=x[row]"),
        source.replace("z*w+worker", "z*h+worker"),
        format!("{source}    out[worker]=x[worker]\n"),
    ] {
        assert!(translate(&invalid, "sweep").is_err(), "{invalid}");
    }
}
#[test]
fn signed_one_based_connectivity_is_checked_through_local_bindings() {
    let source = r#"import warp as wp
@wp.kernel
def select(inc:wp.array2d(dtype=int),dest:wp.array(dtype=int),pairs:wp.array(dtype=wp.vec2d),x:wp.array(dtype=wp.float64),out:wp.array(dtype=wp.float64)):
    worker=wp.tid()
    total=wp.float64(0.)
    for j in range(3):
        raw=inc[worker,j]
        key=wp.abs(raw)-1
        if dest[key]>=0:
            total+=x[dest[key]]*pairs[key][1]
    out[worker]=total
"#;
    let t = translate(source, "select").unwrap();
    assert!(t.rust.contains("oriented_records(v_inc,2)"), "{}", t.rust);
    assert!(t.rust.contains("oriented_records(v_inc,1)"));
    assert!(t.rust.contains("link_bounds(v_dest,1,true)"));
    let mixed = source.replace(
        "    out[worker]",
        "        total+=x[dest[key]]\n    out[worker]",
    );
    assert!(translate(&mixed, "select")
        .unwrap()
        .rust
        .contains("link_bounds(v_dest,1,false)"));
}

#[test]
fn record_writes_preserve_a_consistent_permutation() {
    let source = r#"import warp as wp
@wp.kernel
def update(out:wp.array2d(dtype=wp.vec2d)):
    i,j=wp.tid()
    out[j,i]=wp.vec2d(wp.float64(0.))
    out[j,i]+=wp.vec2d(wp.float64(1.))
"#;
    let t = translate(source, "update").unwrap();
    assert!(t.rust.contains("record_grid"));
    for invalid in [
        source.replace("out[j,i]+=", "out[i,j]+="),
        source.replace("out[j,i]", "out[j,0]"),
        source.replace("out[j,i]", "out[j,j]"),
        source.replace("out[j,i]+=", "out[0,i]+="),
        source.replace("    out[j,i]+=", "    i+=1\n    out[j,i]+="),
        source.replace("out[j,i]+=", "out[j,i]=out[i,j]+"),
    ] {
        assert!(translate(&invalid, "update").is_err(), "{invalid}");
    }
}

#[test]
fn in_place_column_relaxation_requires_stable_ids_and_guarded_edges() {
    let source = r#"import warp as wp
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
"#;
    let t = translate(source, "selected_columns").unwrap();
    assert!(t.rust.contains("#[selected_lines("));
    assert!(t.rust.contains("#[line_links("));
    for bad in [
        source.replace("if other>=0:", "if other>=-1:"),
        source.replace("if other>=0:", "other+=1\n        if other>=0:"),
        source.replace("block.links[col,edge]", "block.links[col+1,edge]"),
        source.replace("layer*block.width+other", "layer*block.width+other+1"),
        source.replace("block.height-1-k", "block.height-k"),
        source.replace("        extra=", "        col+=2\n        extra="),
        source.replace("1,block.height", "0,block.height"),
        format!("{source}    cols[wp.tid()]=0\n"),
    ] {
        assert!(translate(&bad, "selected_columns").is_err(), "{bad}");
    }
}

#[test]
fn auxiliary_slots_need_a_unique_owner_within_the_launch_domain() {
    let src = r#"import warp as wp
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
"#;
    let result = translate(src, "summary").unwrap();
    assert!(result.rust.contains("#[worker_limit(5)]"));
    assert!(result.rust.contains("#[minimum(11)]"));
    assert!(translate(src, "shifted_summary")
        .unwrap()
        .rust
        .contains("#[offset_span(11)]"));
    for bad in [
        src.replace("slot=id-2", "slot=id-3"),
        src.replace("slot=id-2", "slot=1"),
        src.replace("active=slot>=0", "active=slot>=-1"),
        src.replace("    x=int(0)", "    slot+=1\n    x=int(0)"),
        src.replace("    x=int(0)", "    active=True\n    x=int(0)"),
        src.replace("6+2*slot", "7+2*slot"),
        src.replace("slot=id-2", "slot=2147483647"),
        src.replace("result[i]=x", "result[i]=result[i+1]"),
    ] {
        assert!(translate(&bad, "summary").is_err(), "{bad}");
    }
    let mixed = format!("{src}    result[i]=x\n");
    assert!(translate(&mixed, "shifted_summary").is_err());
}

#[test]
fn stack_indices_need_a_closed_loop_invariant_and_exhaustion_exit() {
    let src = r#"import warp as wp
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
"#;
    let result = translate(src, "count_leaves").unwrap();
    assert!(!result.single && !result.ordered);
    for bad in [
        src.replace("pending>=31", "pending>=32"),
        src.replace("if pending==0:", "if pending==1:"),
        src.replace("pending-=1", "pending-=2"),
        src.replace("pending+=2", "pending+=3"),
        src.replace("pending+1", "pending+2"),
        src.replace("pending>=31 or", "pending>=31 and"),
        src.replace("pending-=1", "pending,old=depth,pending"),
        src.replace("pending-=1", "pending=depth"),
        src.replace(
            "pending-=1",
            "if depth>0:\n            pending+=1\n        pending-=1",
        ),
        src.replace("length=32", "length=31"),
    ] {
        assert!(translate(&bad, "count_leaves").is_err(), "{bad}");
    }
}

#[test]
fn unequal_access_order_requires_binding_time_alias_checks() {
    let src = r#"import warp as wp
@wp.func
def get_value(src:wp.array(dtype=int),i:int):
    return src[i]
@wp.kernel
def update(src:wp.array(dtype=int),out:wp.array(dtype=int),ids:wp.array(dtype=int)):
    i=wp.tid()
    j=ids[i]
    out[j]=3
    out[j]+=get_value(src,j)
"#;
    let normal = translate(src, "update").unwrap();
    assert!(matches!(normal.aliases.as_slice(), [(0, 1, Some(_))]));
    let peer = translate(&src.replace("src,j", "src,i"), "update").unwrap();
    assert_eq!(peer.aliases, [(0, 1, None)]);
    let snapshot = src.replace("    out[j]=3\n    out[j]+=", "    out[j]=");
    assert!(translate(&snapshot, "update").unwrap().aliases.is_empty());
    let looped = snapshot.replace("    out[j]=", "    for step in range(2):\n        out[j]=");
    let t = translate(&looped, "update").unwrap();
    assert!(matches!(t.aliases.as_slice(), [(0, 1, Some(_))]));
}
