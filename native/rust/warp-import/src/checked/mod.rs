// SPDX-License-Identifier: AGPL-3.0-only
//! CPU and GPU backends share checked instructions for data-dependent addressing.
use super::*;
use execution_ir::{Access, Code, Instruction, Layout as Storage};
use std::collections::BTreeMap;
use std::fmt::Write;
mod calls;
mod collective;
mod control;
mod donor;
mod cpu;
mod expression;
mod groups;
mod matrix;
mod memory;
mod native_loop;
mod numeric;
mod outline;
mod regions;
mod rows;
mod signed;
mod stencil;
mod structured;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shape {
    ty: Ty,
    rows: u32,
    cols: u32,
}
impl Shape {
    fn scalar(ty: Ty) -> Self {
        Self {
            ty,
            rows: 1,
            cols: 1,
        }
    }
    fn vector(ty: Ty, count: u32) -> Self {
        Self {
            ty,
            rows: count,
            cols: 1,
        }
    }
    fn len(self) -> u32 {
        self.rows * self.cols
    }
}
#[derive(Debug, Clone, Copy)]
struct Number {
    shape: Shape,
    base: u32,
    // Only literal integers, booleans and expressions over immutable
    // constants. Never infer through a conditional definition or a loop.
    known: Option<i32>,
}
impl Number {
    fn component(self, i: u32) -> Self {
        debug_assert!(i < self.shape.len());
        if self.shape.len() == 1 {
            return self;
        }
        Self {
            shape: Shape::scalar(self.shape.ty),
            base: self.base + i,
            known: None,
        }
    }
    fn scalar(self) -> Result<Self> {
        if self.shape.len() != 1 {
            return Err("expected a scalar".into());
        }
        Ok(self)
    }
    fn index(self) -> Result<Self> {
        if self.shape.ty != "i32" {
            return Err("expected an int32 index".into());
        }
        self.scalar()
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Array {
    slot: u32,
    ty: Ty,
    rank: u32,
    width: u32,
}
#[derive(Clone)]
enum Value<'a> {
    Number(Number),
    Array(Array),
    // The selector is captured at wp.where, before any subsequent mutations.
    Selected(Number, Array, Array),
    Table(&'a ast::StmtClassDef, BTreeMap<String, Array>),
    Row(&'a ast::StmtClassDef, BTreeMap<String, Self>),
    Unbound(Shape, u32),
    Object(&'a ast::StmtClassDef, BTreeMap<String, Self>),
    Tuple(Vec<Self>),
    Tile(Tile),
    GridQuery(Number),
    MeshAabbQuery(Number),
    Native(BTreeMap<String, Self>),
    Void,
}
#[derive(Clone)]
struct Tile {
    rows: u32,
    cols: u32,
    values: Vec<Number>,
}
impl<'a> Value<'a> {
    fn number(&self) -> Result<Number> {
        if let Self::Number(n) = self {
            Ok(*n)
        } else {
            Err("expected numeric value".into())
        }
    }
    fn array(&self) -> Result<Array> {
        if let Self::Array(a) = self {
            Ok(*a)
        } else {
            Err("expected bound array".into())
        }
    }
    fn field(&self, key: &str) -> Result<Self> {
        if let Self::Object(_, fields) | Self::Row(_, fields) | Self::Native(fields) = self {
            if let Some(v) = fields.get(key) {
                return Ok(v.clone());
            }
        }
        Err(format!("unbound field {key}"))
    }
    fn bind(
        &mut self,
        path: &str,
        v: Self,
        classes: &HashMap<String, &'a ast::StmtClassDef>,
        root: &str,
    ) -> Result<()> {
        let Self::Object(_, fields) = self else {
            return Err("invalid field path".into());
        };
        if let Some((key, rest)) = path.split_once('.') {
            let child = format!("{root}.{key}");
            let class = classes.get(&child).ok_or("missing nested record")?;
            fields
                .entry(key.into())
                .or_insert(Self::Object(class, BTreeMap::new()))
                .bind(rest, v, classes, &child)
        } else if fields.insert(path.into(), v).is_some() {
            Err("duplicate field binding".into())
        } else {
            Ok(())
        }
    }
}
struct Frame<'a> {
    module: &'a Symbols<'a>,
    // Only the scheduling helper proven by spans::prove may use its
    // accelerator branch. Other native declarations stay host-only.
    span: Option<&'a ast::ExprCall>,
    span_loop: Option<&'a ast::StmtFor>,
    span_helper: bool,
    integers: HashMap<String, i32>,
    effects: flow::Effects,
    guarded: HashMap<String, u32>,
    singleton_vectors: HashSet<String>,
    locals: BTreeMap<String, Value<'a>>,
    defined: HashSet<String>,
    nesting: usize,
    result: Option<Value<'a>>,
    exits: Vec<usize>,
    loops: Vec<Loop>,
    routines: Vec<outline::Routine<'a>>,
}
#[derive(Default)]
struct Loop {
    exits: Vec<usize>,
    continues: Vec<usize>,
}
impl<'a> Frame<'a> {
    fn new(module: &'a Symbols<'a>, integers: HashMap<String, i32>, body: &[Stmt]) -> Self {
        Self {
            module,
            span: None,
            span_loop: None,
            span_helper: false,
            integers,
            effects: flow::Effects::of(body),
            guarded: HashMap::new(),
            singleton_vectors: HashSet::new(),
            locals: BTreeMap::new(),
            defined: HashSet::new(),
            nesting: 0,
            result: None,
            exits: vec![],
            loops: vec![],
            routines: vec![],
        }
    }
    fn local(&mut self, name: &str, v: Value<'a>) {
        self.defined.insert(name.into());
        self.locals.insert(name.into(), v);
    }
}
#[derive(Default)]
struct Builder {
    group: Option<groups::Group>,
    share: bool,
    host_flag: bool,
    restricted_pointers: bool,
    // Unallocated register identity survives read-only helper arguments.
    width_inputs: HashMap<u32, String>,
    resource_registers: HashSet<u32>,
    scalar_tiles: BTreeMap<String, i32>,
    tile_inputs: HashSet<u32>,
    tile_sums: HashSet<u32>,
    span_latch: Option<(usize, usize)>,
    rank: usize,
    instructions: Vec<Instruction>,
    constants: Vec<f64>,
    pool: BTreeMap<u64, u32>,
    storage: Vec<Storage>,
    loaded: HashSet<u32>,
    atomic_mutable: HashSet<u32>,
    atomic_flags: HashSet<u32>,
    constant_stores: HashMap<u32, Option<i32>>,
    // Read-only control slots may share allocation with a counter.
    // A dynamic slot rules out this disjointness proof.
    read_slots: BTreeMap<u32, HashSet<Option<i32>>>,
    snapshots: BTreeMap<u32, u32>,
    faces: HashSet<u32>,
    extreme_reads: HashMap<u32, usize>,
    next: u32,
    depth: u32,
    alias: Option<Ty>,
}
fn storage_op(op: Code) -> bool {
    matches!(
        op,
        Code::LOAD
            | Code::STORE
            | Code::W_ATOMIC_ADD
            | Code::W_ATOMIC_MAX
            | Code::F_ATOMIC_ADD
            | Code::F_ATOMIC_MIN
            | Code::TILE_SUM
            | Code::TILE_MAX
            | Code::F_ATOMIC_MAX
            | Code::I_ATOMIC_OR
            | Code::I_ATOMIC_LOAD
            | Code::I_ATOMIC_CAS
            | Code::I_ATOMIC_EXCH
            | Code::I_FETCH_INC
            | Code::I_ATOMIC_ADD
            | Code::I_ATOMIC_MAX
            | Code::I_ATOMIC_MIN
            | Code::I_ATOMIC_CAS_IDX
            | Code::SIZE
            | Code::BOUNDS
    )
}
impl Builder {
    fn limit(&self) -> Result<()> {
        if self.instructions.len() > 131072 || self.next > 131072 {
            return Err("checked program exceeds lowering budget".into());
        }
        Ok(())
    }
    fn emit(&mut self, code: Code, dest: u32, left: u32, right: u32) {
        self.instructions.push(Instruction {
            code,
            dest,
            left,
            right,
        });
    }
    fn alloc(&mut self, shape: Shape) -> Number {
        let base = self.next;
        self.next += shape.len();
        Number {
            base,
            shape,
            known: None,
        }
    }
    fn scalar(&mut self, ty: Ty) -> Number {
        self.alloc(Shape::scalar(ty))
    }
    fn literal(&mut self, ty: Ty, x: f64) -> Number {
        let bits = x.to_bits();
        let key = if let Some(&k) = self.pool.get(&bits) {
            k
        } else {
            let k = self.constants.len() as u32;
            self.constants.push(x);
            self.pool.insert(bits, k);
            k
        };
        let mut v = self.scalar(ty);
        if matches!(ty, "i32" | "bool") && (x as i32) as f64 == x {
            v.known = Some(x as i32);
        }
        self.emit(Code::LITERAL, v.base, key, 0);
        v
    }
    fn int(&mut self, x: i32) -> Number {
        self.literal("i32", f64::from(x))
    }
    fn copy(&mut self, out: Number, input: Number) -> Result<()> {
        if out.shape != input.shape {
            return Err(format!(
                "assignment type mismatch {:?} vs {:?}",
                out.shape, input.shape
            ));
        }
        for i in 0..out.shape.len() {
            self.emit(Code::MOV, out.base + i, input.base + i, 0);
        }
        if self.tile_inputs.remove(&input.base) {
            self.tile_inputs.insert(out.base);
        }
        if self.tile_sums.remove(&input.base) {
            self.tile_sums.insert(out.base);
        }
        Ok(())
    }
    fn duplicate<'a>(&mut self, v: &Value<'a>, constant: bool) -> Result<Value<'a>> {
        Ok(match v {
            Value::Number(x) => {
                let mut out = self.alloc(x.shape);
                if constant {
                    out.known = x.known;
                }
                self.copy(out, *x)?;
                Value::Number(out)
            }
            Value::Table(..) => return Err("record arrays cannot be rebound".into()),
            Value::Row(class, fields) | Value::Object(class, fields) => {
                let mut result = BTreeMap::new();
                for (key, field) in fields {
                    result.insert(key.clone(), self.duplicate(field, false)?);
                }
                if matches!(v, Value::Row(..)) {
                    Value::Row(class, result)
                } else {
                    Value::Object(class, result)
                }
            }
            Value::Tuple(items) => {
                let mut result = vec![];
                for item in items {
                    result.push(self.duplicate(item, false)?);
                }
                Value::Tuple(result)
            }
            Value::Tile(tile) => Value::Tile(tile.clone()),
            Value::GridQuery(state) => {
                let out = self.scalar("u64");
                self.copy(out, *state)?;
                Value::GridQuery(out)
            }
            Value::MeshAabbQuery(state) => {
                let out = self.scalar("u64");
                self.copy(out, *state)?;
                Value::MeshAabbQuery(out)
            }
            Value::Native(fields) => {
                let mut result = BTreeMap::new();
                for (key, value) in fields {
                    result.insert(key.clone(), self.duplicate(value, false)?);
                }
                Value::Native(result)
            }
            Value::Array(a) => Value::Array(*a),
            Value::Selected(flag, yes, no) => Value::Selected(*flag, *yes, *no),
            Value::Unbound(shape, rank) => Value::Unbound(*shape, *rank),
            Value::Void => Value::Void,
        })
    }
    fn assign(&mut self, dst: &Value<'_>, src: &Value<'_>) -> Result<()> {
        match (dst, src) {
            (Value::Number(x), Value::Number(y)) => self.copy(*x, *y)?,
            (Value::Row(a, fields), Value::Row(b, other))
            | (Value::Object(a, fields), Value::Object(b, other))
                if std::ptr::eq(*a, *b) && fields.len() == other.len() =>
            {
                for (key, v) in fields {
                    self.assign(v, other.get(key).ok_or("missing structure field")?)?;
                }
            }
            (Value::Tuple(lhs), Value::Tuple(rhs)) if lhs.len() == rhs.len() => {
                for (x, y) in lhs.iter().zip(rhs) {
                    self.assign(x, y)?;
                }
            }
            (Value::Array(a), Value::Array(b)) if a.slot == b.slot => {}
            (Value::GridQuery(x), Value::GridQuery(y)) => self.copy(*x, *y)?,
            (Value::MeshAabbQuery(x), Value::MeshAabbQuery(y)) => self.copy(*x, *y)?,
            (Value::Native(fields), Value::Native(other)) if fields.len() == other.len() => {
                for (key, value) in fields {
                    self.assign(value, other.get(key).ok_or("missing native record field")?)?;
                }
            }
            (Value::Void, Value::Void) => {}
            _ => return Err("incompatible value or storage rebinding".into()),
        }
        Ok(())
    }
    fn parameter<'a>(&mut self, arg: &mut Argument) -> Result<Value<'a>> {
        if !matches!(
            arg.ty,
            "f32" | "f64" | "i32" | "u8" | "u16" | "i16" | "u32" | "u64" | "bool" | "i64"
        ) || arg.array && arg.ty == "bool"
        {
            return Err(format!("unsupported checked parameter {}", arg.ty));
        }
        let slot = self.storage.len() as u32;
        let rank = arg.rank as u32;
        let width = arg.width as u32;
        self.storage.push(Storage {
            rank,
            width,
            access: Access::Input,
        });
        if arg.array {
            arg.layout = Layout::Shaped { rank: arg.rank };
            return Ok(Value::Array(Array {
                slot,
                ty: arg.ty,
                rank,
                width,
            }));
        }
        let zero = self.int(0);
        let x = self.scalar(arg.ty);
        self.emit(Code::LOAD, x.base, slot, zero.base);
        Ok(Value::Number(x))
    }
    // Derive row-major coordinates from the same global ID used by
    // ownership tags. Hidden trailing extents are immutable scalar inputs,
    // so recorded launches with a new shape derive new coordinates.
    fn coordinates<'a>(&mut self) -> Result<Value<'a>> {
        let rank = self.rank;
        let mut worker = self.scalar("i32");
        self.emit(Code::TID, worker.base, 0, 0);
        if rank == 1 {
            return Ok(Value::Number(worker));
        }
        let zero = self.int(0);
        let mut result = Vec::with_capacity(rank);
        for axis in (1..rank).rev() {
            let extent = self.scalar("i32");
            let slot = self.storage.len() + axis - 1;
            self.emit(Code::LOAD, extent.base, slot as u32, zero.base);
            let col = self.calc(Code::I_MOD, worker, extent)?;
            result.push(Value::Number(col));
            worker = self.calc(Code::I_DIV, worker, extent)?;
        }
        result.push(Value::Number(worker));
        result.reverse();
        Ok(Value::Tuple(result))
    }
    // Spatial operations consume a device-local numeric token. A different
    // uint64 parameter (e.g. a random seed) still carries all 64 raw bits.
    fn resource(&mut self, handle: Number) -> Number {
        self.resource_registers.insert(handle.base);
        self.unary(Code::MOV, handle, "f64")
    }
    fn resource_slots(&self) -> Result<HashSet<usize>> {
        let mut slots = HashSet::new();
        if self.resource_registers.is_empty() {
            return Ok(slots);
        }
        // Trace copies through local variables and shared helper arguments
        // before register allocation can reuse a register for another value.
        let mut sources = HashMap::<u32, Vec<&Instruction>>::new();
        for inst in &self.instructions {
            if matches!(inst.code, Code::LOAD | Code::MOV) {
                sources.entry(inst.dest).or_default().push(inst);
            }
        }
        let mut pending: Vec<_> = self.resource_registers.iter().copied().collect();
        let mut seen = HashSet::new();
        while let Some(reg) = pending.pop() {
            if !seen.insert(reg) {
                continue;
            }
            for inst in sources
                .get(&reg)
                .ok_or("expected a scalar resource argument")?
            {
                if inst.code == Code::MOV {
                    pending.push(inst.left);
                } else if self.storage[inst.left as usize].rank == 0 {
                    slots.insert(inst.left as usize);
                } else {
                    return Err("expected a scalar resource argument".into());
                }
            }
        }
        Ok(slots)
    }
    fn prune(&mut self, args: &mut Vec<Argument>) -> Result<()> {
        let mut live = HashSet::new();
        for inst in &self.instructions {
            if storage_op(inst.code) {
                live.insert(inst.left);
            }
        }
        let mut remap = vec![0; args.len()];
        for (i, (arg, spec)) in std::mem::take(args)
            .into_iter()
            .zip(std::mem::take(&mut self.storage))
            .enumerate()
        {
            if arg.field.is_some() && !live.contains(&(i as u32)) {
                continue;
            }
            remap[i] = args.len() as u32;
            args.push(arg);
            self.storage.push(spec);
        }
        for _ in 1..self.rank + usize::from(self.host_flag) {
            remap.push(self.storage.len() as u32);
            self.storage.push(Storage {
                rank: 0,
                width: 1,
                access: Access::Input,
            });
        }
        // Append immutable reads after hidden extents.
        // Only LOAD needs rewriting. BOUNDS and SIZE retain the real shape.
        let mut snapshots = BTreeMap::new();
        for (&original, slot) in &mut self.snapshots {
            let key = remap[original as usize];
            *slot = self.storage.len() as u32;
            snapshots.insert(key, *slot);
            let rank = self.storage[key as usize].rank;
            self.storage.push(Storage {
                rank,
                width: 1,
                access: Access::Input,
            });
        }
        self.snapshots = snapshots;
        for inst in &mut self.instructions {
            if storage_op(inst.code) {
                inst.left = remap[inst.left as usize];
                if inst.code == Code::LOAD {
                    if let Some(&snapshot) = self.snapshots.get(&inst.left) {
                        inst.left = snapshot;
                    }
                }
            }
        }
        Ok(())
    }
    // A proven disjoint helper returns (tid, tid+1, 1) on the device.
    // Only the final loop test is redundant. Retain the original entry
    // checks, increment, continue and exit paths. Compact floating
    // packets only if the entire old device path fit in one quantum.
    fn single_item_program(&self, original: usize, window: u32, constants: &str) -> Result<String> {
        let Some((edge, test)) = self.span_latch else {
            return Ok(String::new());
        };
        if self.instructions.len() + test > execution_ir::QUANTUM as usize
            || !self
                .instructions
                .iter()
                .any(|ins| execution_ir::packet_atomic(ins.code as u32))
        {
            return Ok(String::new());
        }
        let mut device_code = self.instructions.clone();
        device_code[edge].dest = (edge + 1) as u32;
        if device_code.iter().enumerate().any(|(pc, ins)| {
            matches!(ins.code, Code::JUMP | Code::BRANCH_ZERO) && ins.dest as usize <= pc
        }) {
            return Ok(String::new());
        }
        let (code, registers, _) = execution_ir::specialize(
            &device_code,
            self.next.max(1),
            &self.constants,
            &self.storage,
        )?;
        if registers > window || code.len() >= original {
            return Ok(String::new());
        }
        Ok(format!("static SINGLE_ITEM:gpu_execution::checked::Program<'static>=gpu_execution::checked::Program::new({registers},&{code:?},&[{constants}]).with_window_registers({window});\nlet program=if device.target()==gpu_execution::Target::Cpu{{&PROGRAM}}else{{&SINGLE_ITEM}};\n"))
    }
    fn render(
        &self,
        name: &str,
        args: &mut [Argument],
        selection: Option<&compaction::Append>,
        grid_stride: bool,
    ) -> Result<(String, bool)> {
        self.limit()?;
        let (code, registers, window) = execution_ir::specialize(
            &self.instructions,
            self.next.max(1),
            &self.constants,
            &self.storage,
        )?;
        let mut bindings = String::new();
        let mut checks = String::new();
        if let Some(group) = &self.group {
            group.checks(&mut checks);
        }
        let mut staged = String::new();
        let mut append_fallback = String::new();
        let mut unshared = String::new();
        for (width, minimum) in &self.scalar_tiles {
            let mut found = false;
            for arg in args.iter() {
                found |= arg.name == *width && arg.field.is_none() && !arg.array && arg.ty == "i32";
            }
            if !found {
                return Err("guarded tile requires an immutable int32 parameter".into());
            }
            writeln!(checks,r#"if !({minimum}..=1).contains(&v_{width}){{return Err("guarded tile reduction requires {width} in {minimum}..=1".into());}}"#).unwrap();
        }
        if self.restricted_pointers {
            checks.push_str(r#"if !aliases.is_empty() || !windows.is_empty(){return Err("native restrict bindings must be disjoint".into());}"#);
        }
        if selection.is_some() {
            checks.push_str("if !aliases.is_empty() || !windows.is_empty(){return Err(\"checked append does not support aliased arrays\".into());}\ngpu_execution::launch_size(&[n])?;\nlet mut flags=device.scratch(n,0i32)?;\n");
        }
        let mut queried = HashSet::new();
        let resources = self.resource_slots()?;
        let mut columns = HashMap::new();
        for inst in &self.instructions {
            if inst.code == Code::SIZE && inst.right == 0 {
                queried.insert(inst.left as usize);
            }
        }
        for (slot, (a, layout)) in args.iter_mut().zip(&self.storage).enumerate() {
            // A null optional argument behaves as a zero-length binding.
            // Every actual load, store and atomic in checked mode still
            // passes through per-axis bounds checks and staged commit.
            if a.record_column().is_some() {
                if layout.access != Access::Input {
                    return Err("record arrays are read-only".into());
                }
                writeln!(
                    checks,
                    "let _size_{}=v_{}.ok_or(\"missing record column\")?.len();",
                    a.name, a.name
                )
                .unwrap();
                if let Some(first) = columns.insert(a.position, &a.name) {
                    writeln!(checks, "if _size_{first}!=_size_{}{{return Err(\"record column lengths differ\".into())}}",a.name).unwrap();
                }
            } else if a.rank == 1 && a.width == 1 && queried.contains(&slot) {
                a.layout = Layout::Optional;
            }
            let id = &a.name;
            let resource = resources.contains(&slot);
            if resource && (a.array || !matches!(a.ty, "u64" | "i64")) {
                return Err("expected a 64-bit scalar resource argument".into());
            }
            a.writable = layout.access != Access::Input;
            if a.writable {
                if layout.access == Access::Update && selection.is_none() {
                    writeln!(
                        unshared,
                        r#"let v_{id}=v_{id}.as_deref_mut().ok_or("missing checked output")?;"#
                    )
                    .unwrap();
                } else {
                    let output = if selection.is_some() {
                        &mut append_fallback
                    } else {
                        &mut checks
                    };
                    writeln!(
                        output,
                        r#"let v_{id}=v_{id}.ok_or("aliased atomic or append output")?;"#
                    )
                    .unwrap();
                }
            }
            // An append can still fail the capacity check after evaluation.
            // Keep all other writes private until the scan has succeeded.
            let target = if selection.is_some_and(|plan| plan.owns(id)) {
                if !matches!(layout.access, Access::Update | Access::AtomicI32)
                    || a.rank != 1
                    || a.width != 1
                    || a.ty != "i32"
                {
                    return Err("expected an exclusive index selection".into());
                }
                // Selection replaces the original atomic reservation with
                // private output flags, bound as an ordinary update below.
                a.layout = Layout::Optional;
                writeln!(append_fallback, "v_{id}.check(device,0,false,{id:?})?;").unwrap();
                "&mut flags".into()
            } else if selection.is_some() && a.writable {
                writeln!(
                    append_fallback,
                    "let mut pending_{id}=v_{id}.scratch_copy()?;"
                )
                .unwrap();
                writeln!(
                    staged,
                    "v_{id}.copy_from(&pending_{id},0,0,pending_{id}.len())?;"
                )
                .unwrap();
                format!("&mut pending_{id}")
            } else {
                format!("v_{id}")
            };
            let binding = match layout.access {
                Access::Input if !a.array && a.ty == "bool" => {
                    format!("Scalar(v_{id} as u8 as f64)")
                }
                Access::Input if resource => format!("Resource(v_{id} as u64)"),
                Access::Input if !a.array && matches!(a.ty, "i64" | "u64") => {
                    format!("Scalar(f64::from_bits(v_{id} as u64))")
                }
                Access::Input if !a.array => format!("Scalar(v_{id} as f64)"),
                Access::Input => {
                    let (rank, width) = (a.rank, a.width);
                    write!(bindings,"match v_{id} {{Some(input)=>gpu_execution::checked::Binding::Input(input,{rank},{width}),None=>gpu_execution::checked::Binding::Alias({rank},{width})}},").unwrap();
                    continue;
                }
                Access::Update if selection.is_none() => {
                    let (rank, width) = (a.rank, a.width);
                    write!(bindings,"match v_{id} {{Some(output)=>gpu_execution::checked::Binding::Update(output,{rank},{width}),None=>gpu_execution::checked::Binding::SharedUpdate({rank},{width})}},").unwrap();
                    continue;
                }
                Access::Update => format!("Update({target},{},{})", a.rank, a.width),
                Access::AtomicBits => format!("AtomicBits({target},{})", a.rank),
                Access::AtomicI32 => format!("Atomic({target},{})", a.rank),
            };
            write!(bindings, "gpu_execution::checked::Binding::{binding},").unwrap();
        }
        for axis in 1..self.rank {
            write!(
                bindings,
                "gpu_execution::checked::Binding::Scalar(dim[{axis}] as f64),"
            )
            .unwrap();
        }
        if self.host_flag {
            bindings.push_str("gpu_execution::checked::Binding::Scalar(if device.target()==gpu_execution::Target::Cpu{1.0}else{0.0}),");
        }
        for &key in self.snapshots.keys() {
            let id = &args[key as usize].name;
            let rank = args[key as usize].rank;
            if self.storage[key as usize].access == Access::Update {
                writeln!(checks, r#"if aliases.iter().any(|&(a,b)|a=={key}||b=={key}) || windows.iter().any(|&(_,b,_)|b=={key}) {{return Err("a snapshotted output cannot have another binding".into());}}
                    let snapshot_{key}=v_{id}.as_deref().ok_or("missing update")?.scratch_copy()?;"#).unwrap();
            } else {
                writeln!(checks, "let snapshot_{key}=v_{id}.scratch_copy()?;").unwrap();
            }
            write!(
                bindings,
                "gpu_execution::checked::Binding::Input(&snapshot_{key},{rank},1),"
            )
            .unwrap();
        }
        let (shape, launch) = if self.rank == 1 {
            ("usize".to_owned(), "let n=dim;")
        } else {
            (
                format!("[usize;{}]", self.rank),
                "let n=gpu_execution::launch_size(&dim)?;",
            )
        };
        let mut constants = String::new();
        for x in &self.constants {
            write!(constants, "f64::from_bits({}),", x.to_bits()).unwrap();
        }
        let mut params = String::new();
        let mut inputs = String::new();
        let cpu_rows = rows::render(
            &code,
            registers,
            &self.constants,
            args,
            &self.storage,
            grid_stride,
            self.rank,
            self.host_flag,
            selection,
        )
        .unwrap_or_default();
        let mut alias_params = String::new();
        for a in args.iter() {
            params.push_str(&a.parameter());
            if a.array {
                let access = if a.writable { "mut " } else { "" };
                write!(
                    alias_params,
                    ",{access}v_{}:Option<&{access}gpu_execution::Buffer<{}>>",
                    a.name, a.ty
                )
                .unwrap();
                write!(inputs, ",Some(v_{})", a.name).unwrap();
            } else {
                alias_params.push_str(&a.parameter());
                write!(inputs, ",v_{}", a.name).unwrap();
            }
        }
        let (cpu, attach) = cpu::render(&code, registers, &self.constants);
        let grid = if grid_stride {
            ".with_grid_stride()"
        } else {
            ""
        };
        let mut select = self.single_item_program(code.len(), window, &constants)?;
        if select.is_empty() {
            select.push_str("let program=&PROGRAM;\n");
        }
        let ballot = self.group.as_ref().and_then(groups::Group::destination);
        let publish = if let Some((id, lanes)) = ballot {
            let valid = args.iter().zip(&self.storage).any(|(a, layout)| {
                a.name == id
                    && a.ty == "i32"
                    && a.rank == 1
                    && a.width == 1
                    && layout.access == Access::AtomicI32
            });
            if !valid
                || self
                    .storage
                    .iter()
                    .filter(|a| a.access != Access::Input)
                    .count()
                    != 1
            {
                return Err("parallel ballot requires an exclusive int32 output".into());
            }
            // The leader store overwrites the destination. Start OR at
            // zero, and publish only after every worker has succeeded.
            writeln!(
                checks,
                r#"let blocks=n/{lanes};
v_{id}.check(device,blocks,false,"ballot output")?;
let mut votes=device.scratch(blocks,0i32)?;
let output=v_{id};
(||->gpu_execution::Result<()> {{
let v_{id}=&mut votes;"#
            )
            .unwrap();
            "})()?;output.copy_from(&votes,0,0,blocks)".into()
        } else if let Some(plan) = selection {
            format!("?;\n{}{staged}Ok(())", plan.commit(true))
        } else {
            String::new()
        };
        let (stencil, fast_path) = if selection.is_none() {
            stencil::render(self, args, name).unwrap_or_default()
        } else {
            Default::default()
        };
        let specialized = if fast_path.is_empty() {
            cpu_rows
        } else {
            format!("if aliases.is_empty() && windows.is_empty(){{{unshared}{fast_path}}}\n{cpu_rows}")
        };
        let alias_entry = format!("__gpu_checked_aliases_{name}");
        let generated = format!("{stencil}#[allow(dead_code,non_snake_case,clippy::too_many_arguments,clippy::unnecessary_cast)]\npub fn {name}(device:&gpu_execution::Device,dim:{shape}{params})->gpu_execution::Result<()>{{\n{alias_entry}(device,dim{inputs},&[],&[])\n}}\n#[allow(non_snake_case,unused_mut,clippy::too_many_arguments,clippy::unnecessary_cast)]\npub fn {alias_entry}(device:&gpu_execution::Device,dim:{shape}{alias_params},aliases:&[(usize,usize)],windows:&[(usize,usize,usize)])->gpu_execution::Result<()>{{\n{launch}\n{checks}{specialized}{append_fallback}{cpu}static PROGRAM:gpu_execution::checked::Program<'static>=gpu_execution::checked::Program::new({registers},&{code:?},&[{constants}]).with_window_registers({window}){attach}{grid};\n{select}program.execute_with_views(device,n,&mut [{bindings}],aliases,windows){publish}\n}}\n");
        Ok((generated, !cpu.is_empty()))
    }
}
pub(super) fn compile<'a>(
    compiler: &Compiler<'a>,
    f: &ast::StmtFunctionDef,
    name: String,
    args: Vec<Argument>,
) -> Result<Translation> {
    let candidate = compiler.index_selection(f);
    let (f, selection) = match &candidate {
        Some((selected, plan)) => (selected, Some(plan)),
        None => (f, None),
    };
    let virtualized = if selection.is_none() {
        collective::rewrite(compiler, f, &args)
    } else {
        None
    };
    let f = virtualized.as_ref().map_or(f, |(typed, _)| typed);
    let group = || virtualized.as_ref().map(|(_, group)| group.clone());
    let mut b = Builder {
        group: group(),
        ..Default::default()
    };
    let result = lower(compiler, f, name.clone(), args.clone(), &mut b, selection);
    if b.limit().is_err() {
        // Only the largest kernels pay the cost of shared return paths.
        drop(b);
        let mut shared = Builder {
            share: true,
            group: group(),
            ..Default::default()
        };
        return lower(compiler, f, name, args, &mut shared, selection);
    }
    result
}
fn lower<'a>(
    compiler: &Compiler<'a>,
    f: &'a ast::StmtFunctionDef,
    name: String,
    mut args: Vec<Argument>,
    b: &mut Builder,
    selection: Option<&compaction::Append>,
) -> Result<Translation> {
    // The checked interpreter executes the original prelude in order. A
    // tuple tid binding need not be the first statement in a checked body.
    let mut rank = compiler.indices.len();
    for stmt in &f.body {
        if let Stmt::Assign(a) = stmt {
            if let [Expr::Tuple(t)] = a.targets.as_slice() {
                if is_tid(&a.value) {
                    let n = t.elts.len();
                    if !(2..=3).contains(&n) || (rank != 1 && rank != n) {
                        return Err("inconsistent wp.tid() dimensions".into());
                    }
                    rank = n;
                }
            }
        }
    }
    b.rank = rank;
    if rank == 1 && selection.is_none() && b.group.is_none() {
        b.group = groups::reduction(f, &compiler.constants);
        if compiler.portable && b.group.is_none() {
            b.group = groups::paired(f);
        }
    }
    b.alias = compiler.alias;
    let mut scope = Frame::new(compiler.module(), compiler.constants.clone(), &f.body);
    if let Some(span) = compiler.span(symbols::without_doc(&f.body)) {
        scope.span = Some(span.call);
        scope.span_loop = Some(span.range);
    }
    let mut parameters = vec![];
    for formal in &f.args.args {
        let key = formal.def.arg.to_string();
        if let Some(class) = compiler.structures.get(&key) {
            scope.local(&key, Value::Object(class, BTreeMap::new()));
        }
        parameters.push(key);
    }
    for a in &mut args {
        let key = &parameters[a.position];
        let v = b.parameter(a)?;
        if let Some((index, width)) = a.component {
            if index == 0 {
                let shape = Shape::vector(a.ty, width as u32);
                scope.local(key, Value::Number(b.alloc(shape)));
            }
            let vector = scope.locals[key].number()?;
            b.emit(Code::MOV, vector.base + index as u32, v.number()?.base, 0);
        } else if let Some((_, field)) = a.record_column() {
            let class = compiler.structures.get(key).ok_or("missing record type")?;
            if !matches!(scope.locals.get(key), Some(Value::Table(..))) {
                scope.local(key, Value::Table(class, BTreeMap::new()));
            }
            let Some(Value::Table(_, columns)) = scope.locals.get_mut(key) else {
                return Err("missing record table".into());
            };
            columns.insert(field.to_string(), v.array()?);
        } else if let Some(path) = &a.field {
            scope
                .locals
                .get_mut(key)
                .ok_or("missing record argument")?
                .bind(path, v, &compiler.structures, key)?;
        } else {
            if !scope.effects.rebinds(key) && !a.array && a.ty == "i32" {
                b.width_inputs.insert(v.number()?.base, key.clone());
            }
            scope.local(key, v);
        }
    }
    if !matches!(b.body(&mut scope, &f.body)?, Value::Void) {
        return Err("kernel cannot return a value".into());
    }
    b.emit(Code::END, 0, 0, 0);
    b.link_returns(scope.routines)?;
    // A tile value cannot be consumed by a same-dispatch epilogue.
    // Check the actual slot after inlining, including accesses via locals.
    if matches!(f.body.last(), Some(Stmt::If(_)))
        && b.group
            .as_ref()
            .is_some_and(|g| g.call.is_some() && g.fixed.is_some())
    {
        let destination = b
            .instructions
            .iter()
            .find(|i| matches!(i.code, Code::TILE_SUM | Code::TILE_MAX))
            .ok_or("missing tile reduction")?
            .left;
        let mut accesses = b.instructions.iter().filter(|i| {
            i.left == destination
                && storage_op(i.code)
                && !matches!(i.code, Code::SIZE | Code::BOUNDS)
        });
        if accesses.nth(1).is_some() {
            return Err("tile reduction requires an isolated destination".into());
        }
    }
    // Concurrent stores of one identical integer literal are idempotent.
    // Use the transactional atomic bank only if no worker can read this
    // binding and every store has the same statically known value.
    for (&slot, value) in &b.constant_stores {
        let spec = &mut b.storage[slot as usize];
        if value.is_some() && spec.access == Access::Update && !b.loaded.contains(&slot) {
            spec.access = Access::AtomicI32;
        }
    }
    b.snapshot_faces();
    b.prune(&mut args)?;
    if let Some(plan) = &selection {
        // The selection removes the original atomic reservation. Its
        // private output flags use ordinary update semantics on every path.
        for (arg, layout) in args.iter_mut().zip(&mut b.storage) {
            if plan.owns(&arg.name) && layout.access == Access::AtomicI32 {
                layout.access = Access::Update;
            }
        }
    }
    let grid_stride = matches!(f.body.last(),Some(Stmt::For(stmt)) if
        matches!(&*stmt.iter,Expr::Call(call) if ident(&call.func)==Some("range") && call.args.len()==3));
    let (rust, checked_cpu_blocks) = b.render(&name, &mut args, selection, grid_stride)?;
    Ok(Translation {
        factory: None,
        transfer: None,
        parameters,
        single: false,
        ordered: false,
        checked: true,
        checked_cpu_blocks,
        aliases: vec![],
        indirect: false,
        requires_empty: None,
        float32: None,
        dtype_variants: Vec::new(),
        primal: if compiler.portable
            || (compiler.differentiated
                && b.snapshots.is_empty()
                && selection.is_none()
                && !b.host_flag
                && b.group.is_none())
        {
            let slot = |name: &str| {
                args.iter()
                    .position(|a| a.name == name)
                    .ok_or("missing checked binding")
            };
            let (collapse, single_group) = b
                .group
                .as_ref()
                .map_or((false, false), groups::Group::schedule);
            let launch = derivative::Launch {
                host_flag: b.host_flag,
                restricted: b.restricted_pointers,
                snapshots: b.snapshots.keys().map(|&k| k as usize).collect(),
                atomic_bits: b
                    .storage
                    .iter()
                    .enumerate()
                    .filter_map(|(i, l)| (l.access == Access::AtomicBits).then_some(i))
                    .collect(),
                collapse,
                single_group,
                paired: b.group.as_ref().is_some_and(groups::Group::paired),
                fixed: b.group.as_ref().and_then(|g| g.fixed),
                width: b.group.as_ref().and_then(|g| g.width_slot),
                ballot: b
                    .group
                    .as_ref()
                    .and_then(groups::Group::destination)
                    .map(|(name, _)| slot(name))
                    .transpose()?,
                append: selection.map(|plan| slot(&plan.records)).transpose()?,
                scalar_tiles: b
                    .scalar_tiles
                    .iter()
                    .map(|(k, v)| Ok((args[slot(k)?].position, *v)))
                    .collect::<Result<_>>()?,
            };
            Some(derivative::Primal {
                launch,
                code: std::mem::take(&mut b.instructions),
                registers: b.next,
                literals: std::mem::take(&mut b.constants),
                layouts: std::mem::take(&mut b.storage),
            })
        } else {
            None
        },
        generic: compiler.generic,
        arity: f.args.args.len(),
        tile_width: b.group.as_ref().and_then(|g| g.width_slot),
        scalar_tiles: b.scalar_tiles.clone(),
        partial_tile: b.group.as_ref().is_some_and(|g| g.width_slot.is_some()),
        fixed_tile: b.group.as_ref().and_then(|g| g.fixed),
        name,
        rank,
        arguments: args,
        rust,
    })
}

#[cfg(test)]
mod remapping_tests {
    use super::*;

    #[test]
    fn pruning_keeps_storage_and_never_remaps_register_operands() {
        for op in [
            Code::LOAD,
            Code::STORE,
            Code::SIZE,
            Code::BOUNDS,
            Code::I_ATOMIC_LOAD,
            Code::I_ATOMIC_CAS,
            Code::I_ATOMIC_EXCH,
            Code::I_FETCH_INC,
            Code::I_ATOMIC_ADD,
            Code::I_ATOMIC_OR,
            Code::I_ATOMIC_MAX,
            Code::I_ATOMIC_MIN,
            Code::I_ATOMIC_CAS_IDX,
            Code::F_ATOMIC_ADD,
            Code::F_ATOMIC_MIN,
            Code::TILE_SUM,
            Code::TILE_MAX,
            Code::F_ATOMIC_MAX,
            Code::W_ATOMIC_ADD,
            Code::W_ATOMIC_MAX,
        ] {
            for slot in [1, 3] {
                let mut builder = Builder::default();
                let mut args = Vec::new();
                for field in ["unused", "left", "padding", "right"] {
                    args.push(Argument {
                        position: 0,
                        field: Some(field.into()),
                        name: field.into(),
                        rank: 1,
                        width: 1,
                        ty: "i32",
                        array: true,
                        writable: true,
                        uniform: false,
                        component: None,
                        layout: Layout::Direct,
                    });
                    builder.storage.push(Storage {
                        rank: 1,
                        width: 1,
                        access: Access::AtomicI32,
                    });
                }
                builder.emit(op, 3, slot, 1);
                builder.emit(Code::I_ATOMIC_LOAD, 2, 4 - slot, 0);
                builder.prune(&mut args).unwrap();
                assert_eq!(args.len(), 2);
                let inst = &builder.instructions[0];
                assert_eq!(
                    args[inst.left as usize].name,
                    if slot == 1 { "left" } else { "right" }
                );
                assert_eq!((inst.dest, inst.right), (3, 1));
                assert_ne!(inst.left, builder.instructions[1].left);
            }
        }
    }
}
