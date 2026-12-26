// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve each storage slot once, then check every logical axis before
//! converting a record index to its contiguous scalar offset.
use super::*;

pub(super) enum Place<'a> {
    Local(Value<'a>),
    Lane(Number, Number),
    Cell(Array, Number),
    Selected(Number, Array, Array, Vec<Number>),
}
impl Builder {
    pub(super) fn size(&mut self, a: Array, axis: u32) -> Result<Number> {
        if axis >= a.rank {
            return Err("axis outside array shape".into());
        }
        let x = self.scalar("i32");
        self.emit(Code::SIZE, x.base, a.slot, axis);
        Ok(x)
    }
    pub(super) fn indices(&mut self, s: &mut Frame<'_>, e: &Expr) -> Result<Vec<Number>> {
        let mut result = vec![];
        for item in items(e) {
            result.push(self.expr(s, item)?.number()?.index()?);
        }
        Ok(result)
    }
    pub(super) fn offset(&mut self, a: Array, indices: &[Number]) -> Result<Number> {
        if indices.len() != a.rank as usize || indices.is_empty() {
            return Err("wrong array index arity".into());
        }
        let mut linear = indices[0];
        for (j, &ix) in indices.iter().enumerate() {
            let axis = j as u32;
            ix.index()?;
            self.emit(Code::BOUNDS, ix.base, a.slot, axis);
            if axis > 0 {
                let size = self.size(a, axis)?;
                linear = self.calc(Code::I_MUL, linear, size)?;
                linear = self.calc(Code::I_ADD, linear, ix)?;
            }
        }
        if a.width > 1 {
            let width = self.int(a.width as i32);
            linear = self.calc(Code::I_MUL, linear, width)?;
        }
        Ok(linear)
    }
    fn component_offset(&mut self, base: Number, i: u32) -> Result<Number> {
        if i == 0 {
            return Ok(base);
        }
        let offset = self.int(i as i32);
        self.calc(Code::I_ADD, base, offset)
    }
    pub(super) fn load(&mut self, a: Array, index: Number) -> Result<Number> {
        if self.storage[a.slot as usize].access == Access::AtomicI32
            && !self.atomic_mutable.contains(&a.slot)
            && !self.atomic_flags.contains(&a.slot)
        {
            return Err("atomic target also read".into());
        }
        self.loaded.insert(a.slot);
        if a.ty == "i32" && a.width == 1 && a.rank == 1 {
            self.read_slots
                .entry(a.slot)
                .or_default()
                .insert(index.known);
        }
        let x = self.alloc(Shape::vector(a.ty, a.width));
        for i in 0..a.width {
            let at = self.component_offset(index, i)?;
            self.emit(Code::LOAD, x.base + i, a.slot, at.base);
        }
        Ok(x)
    }
    pub(super) fn load_index(&mut self, a: Array, index: Number) -> Result<Number> {
        if a.rank != 1 || index.shape != Shape::scalar("i32") {
            return Err(
                "checked scalar lookup expects a one-dimensional array and int32 index".into(),
            );
        }
        let offset = self.offset(a, &[index])?;
        self.load(a, offset)
    }
    pub(super) fn store(&mut self, a: Array, index: Number, x: Number) -> Result<()> {
        if x.shape != Shape::vector(a.ty, a.width) {
            return Err(format!(
                "invalid store to {}[{}] of {:?}",
                a.ty, a.width, x.shape
            ));
        }
        if a.ty == "i32" && a.rank == 1 && a.width == 1 {
            self.constant_stores.entry(a.slot)
                .and_modify(|value| {
                    if *value != x.known { *value = None; }
                })
                .or_insert(x.known);
        }
        let spec = &mut self.storage[a.slot as usize];
        if spec.access == Access::AtomicI32 {
            if a.ty != "i32"
                || a.width != 1
                || a.rank != 1
                || !self.atomic_mutable.contains(&a.slot)
            {
                return Err(
                    "ordinary writes to atomic storage require a scalar int32 array".into(),
                );
            }
        } else if spec.access == Access::AtomicBits {
            return Err("atomic bit storage cannot be assigned".into());
        } else {
            spec.access = Access::Update;
        }
        for i in 0..a.width {
            let at = self.component_offset(index, i)?;
            self.emit(Code::STORE, x.base + i, a.slot, at.base);
        }
        Ok(())
    }
    pub(super) fn reserve_one(&mut self, a: Array, indices: &[Number]) -> Result<Number> {
        let at = self.offset(a, indices)?;
        let spec = &mut self.storage[a.slot as usize];
        if a.ty != "i32" || a.width != 1 || spec.access == Access::Update {
            return Err("a reservation needs an isolated int32 counter".into());
        }
        if self.loaded.contains(&a.slot) {
            let Some(reads) = self.read_slots.get(&a.slot) else {
                return Err("a reservation needs an isolated int32 counter".into());
            };
            if at.known.is_none() || reads.contains(&None) || reads.contains(&at.known) {
                return Err("reservation counter overlaps a read or has an unproven index".into());
            }
            self.snapshots.insert(a.slot, 0);
        }
        spec.access = Access::AtomicI32;
        let old = self.scalar("i32");
        self.emit(Code::I_FETCH_INC, old.base, a.slot, at.base);
        Ok(old)
    }
    pub(super) fn atomic_load(&mut self, a: Array, indices: &[Number]) -> Result<Number> {
        if a.ty != "i32" || a.width != 1 {
            return Err("atomic read requires an isolated int32 array".into());
        }
        let at = self.offset(a, indices)?;
        self.storage[a.slot as usize].access = Access::AtomicI32;
        let value = self.scalar("i32");
        self.emit(Code::I_ATOMIC_LOAD, value.base, a.slot, at.base);
        Ok(value)
    }
    pub(super) fn atomic_cas(
        &mut self,
        a: Array,
        index: Number,
        expected: Number,
        replacement: Number,
    ) -> Result<Number> {
        if a.ty != "i32"
            || a.width != 1
            || a.rank != 1
            || index.known != Some(0)
            || expected.shape != Shape::scalar("i32")
            || replacement.shape != Shape::scalar("i32")
        {
            return Err(
                "checked atomic_cas requires a scalar int32 array at constant index zero".into(),
            );
        }
        self.storage[a.slot as usize].access = Access::AtomicI32;
        let prior = self.scalar("i32");
        self.copy(prior, expected)?;
        self.emit(Code::I_ATOMIC_CAS, prior.base, a.slot, replacement.base);
        Ok(prior)
    }
    pub(super) fn atomic_exchange(
        &mut self,
        a: Array,
        index: Number,
        value: Number,
    ) -> Result<Number> {
        if a.ty != "i32"
            || a.width != 1
            || a.rank != 1
            || index.known != Some(0)
            || value.shape != Shape::scalar("i32")
        {
            return Err(
                "checked atomic_exch requires a scalar int32 array at constant index zero".into(),
            );
        }
        self.storage[a.slot as usize].access = Access::AtomicI32;
        self.atomic_mutable.insert(a.slot);
        let prior = self.scalar("i32");
        self.copy(prior, value)?;
        self.emit(Code::I_ATOMIC_EXCH, prior.base, a.slot, value.base);
        Ok(prior)
    }
    pub(super) fn atomic_min_value(
        &mut self,
        a: Array,
        indices: &[Number],
        x: Number,
    ) -> Result<Number> {
        let at = self.offset(a, indices)?;
        if a.ty != "i32"
            || a.width != 1
            || x.shape != Shape::scalar("i32")
            || self.loaded.contains(&a.slot)
            || self.storage[a.slot as usize].access == Access::Update
        {
            return Err("expected an isolated int32 atomic target".into());
        }
        self.storage[a.slot as usize].access = Access::AtomicI32;
        self.atomic_mutable.insert(a.slot);
        let prior = self.scalar("i32");
        self.copy(prior, x)?;
        self.emit(Code::I_ATOMIC_MIN, prior.base, a.slot, at.base);
        Ok(prior)
    }
    pub(super) fn atomic_cas_indexed(
        &mut self,
        a: Array,
        index: Number,
        expected: Number,
        replacement: Number,
    ) -> Result<Number> {
        if a.ty != "i32"
            || a.width != 1
            || a.rank != 1
            || expected.shape != Shape::scalar("i32")
            || replacement.shape != Shape::scalar("i32")
        {
            return Err(
                "indexed checked atomic_cas requires a one-dimensional scalar int32 array".into(),
            );
        }
        let at = self.offset(a, &[index])?;
        if self.loaded.contains(&a.slot)
            || self.storage[a.slot as usize].access == Access::Update
        {
            return Err("expected an isolated int32 atomic target".into());
        }
        self.storage[a.slot as usize].access = Access::AtomicI32;
        self.atomic_mutable.insert(a.slot);
        let pair = self.alloc(Shape::vector("i32", 2));
        let slot_expected = pair.component(0);
        let slot_replacement = pair.component(1);
        self.copy(slot_expected, expected)?;
        self.copy(slot_replacement, replacement)?;
        self.emit(
            Code::I_ATOMIC_CAS_IDX,
            execution_ir::lanes(pair.base, 2)?,
            a.slot,
            at.base,
        );
        Ok(slot_expected)
    }

    pub(super) fn atomic(
        &mut self,
        op: Code,
        a: Array,
        indices: &[Number],
        x: Number,
    ) -> Result<()> {
        let at = self.offset(a, indices)?;
        let spec = &mut self.storage[a.slot as usize];
        if matches!(a.ty, "f64" | "f32")
            && x.shape == Shape::vector(a.ty, a.width)
            && execution_ir::floating_atomic(op as u32)
        {
            spec.access = Access::Update;
            for lane in 0..a.width {
                let dest = self.component_offset(at, lane)?;
                self.emit(op, x.base + lane, a.slot, dest.base);
            }
            return Ok(());
        }
        let mask = a.ty == "u32" && op == Code::I_ATOMIC_OR;
        // Loads from a status flag use the same transactional atomic bank
        // as the update. Never turn an ordinary store into an atomic store.
        let flag = a.ty == "i32" && matches!(op, Code::I_ATOMIC_MAX | Code::I_ATOMIC_OR);
        if (a.ty != "i32" && !mask)
            || execution_ir::floating_atomic(op as u32)
            || a.width != 1
            || x.shape != Shape::scalar(a.ty)
            || (self.loaded.contains(&a.slot) && !flag)
            || spec.access == Access::Update
        {
            return Err("expected an isolated int32 atomic target".into());
        }
        if flag {
            self.atomic_flags.insert(a.slot);
        }
        spec.access = if mask {
            Access::AtomicBits
        } else {
            Access::AtomicI32
        };
        // The evaluator's atomic bank holds i32 words. Map the high
        // half to its signed representation before entering the bank.
        let bits = self.cast("i32", x)?;
        self.emit(op, bits.base, a.slot, at.base);
        Ok(())
    }
    fn lane(&mut self, v: Number, indices: &[Number]) -> Result<Number> {
        let shape = v.shape;
        match indices {
            [i] if shape.cols == 1 && shape.rows > 1 => Ok(*i),
            [row, col] if shape.cols > 1 => {
                // Each axis needs its own check, even for [1,-1] which
                // would otherwise flatten to a valid component.
                for (i, n) in [(*row, shape.rows), (*col, shape.cols)] {
                    let scratch = self.scalar(shape.ty);
                    self.emit(
                        Code::LANE_GET,
                        scratch.base,
                        execution_ir::lanes(v.base, n)?,
                        i.base,
                    );
                }
                let stride = self.int(shape.cols as i32);
                let first = self.calc(Code::I_MUL, *row, stride)?;
                self.calc(Code::I_ADD, first, *col)
            }
            _ => Err("invalid local component index".into()),
        }
    }
    pub(super) fn read<'a>(&mut self, p: &Place<'a>) -> Result<Value<'a>> {
        Ok(match p {
            Place::Local(v) => v.clone(),
            Place::Cell(a, i) => Value::Number(self.load(*a, *i)?),
            Place::Selected(flag, yes, no, indices) => {
                let result = self.alloc(Shape::vector(yes.ty, yes.width));
                self.selected(*flag, *yes, *no, indices, |builder, array, offset| {
                    let value = builder.load(array, offset)?;
                    builder.copy(result, value)
                })?;
                Value::Number(result)
            }
            Place::Lane(v, i) => {
                let number = self.scalar(v.shape.ty);
                self.emit(
                    Code::LANE_GET,
                    number.base,
                    execution_ir::lanes(v.base, v.shape.len())?,
                    i.base,
                );
                Value::Number(number)
            }
        })
    }
    pub(super) fn write(&mut self, p: &Place<'_>, v: &Value<'_>) -> Result<()> {
        match p {
            Place::Local(dst) => self.assign(dst, v),
            Place::Cell(a, i) => self.store(*a, *i, v.number()?),
            Place::Selected(flag, yes, no, indices) => {
                self.selected(*flag, *yes, *no, indices, |builder, array, offset| {
                    builder.store(array, offset, v.number()?)
                })
            }
            Place::Lane(dst, i) => {
                let n = v.number()?;
                if n.shape != Shape::scalar(dst.shape.ty) {
                    return Err("invalid component type".into());
                }
                self.emit(
                    Code::LANE_SET,
                    n.base,
                    execution_ir::lanes(dst.base, dst.shape.len())?,
                    i.base,
                );
                Ok(())
            }
        }
    }
    // Only the chosen descriptor participates in bounds and ownership
    // checks. The two buffers may have different lengths.
    fn selected(
        &mut self,
        flag: Number,
        yes: Array,
        no: Array,
        indices: &[Number],
        apply: impl Fn(&mut Self, Array, Number) -> Result<()>,
    ) -> Result<()> {
        let otherwise = self.jump(Code::BRANCH_ZERO, flag.base);
        let offset = self.offset(yes, indices)?;
        apply(self, yes, offset)?;
        let end = self.jump(Code::JUMP, 0);
        self.patch(otherwise);
        let offset = self.offset(no, indices)?;
        apply(self, no, offset)?;
        self.patch(end);
        Ok(())
    }
    fn subscript<'a>(
        &mut self,
        s: &mut Frame<'a>,
        sub: &ast::ExprSubscript,
        write: bool,
    ) -> Result<Place<'a>> {
        let parent = self.expr(s, &sub.value)?;
        let indices = self.indices(s, &sub.slice)?;
        match parent {
            Value::Array(a) => Ok(Place::Cell(a, self.offset(a, &indices)?)),
            Value::Selected(flag, a, b) => Ok(Place::Selected(flag, a, b, indices)),
            Value::Table(class, columns) => {
                if write {
                    return Err("record arrays are read-only".into());
                }
                let mut fields = BTreeMap::new();
                for (name, array) in columns {
                    let index = self.offset(array, &indices)?;
                    fields.insert(name, Value::Number(self.load(array, index)?));
                }
                Ok(Place::Local(Value::Row(class, fields)))
            }
            Value::Number(v) => {
                if write && qualified(&sub.value).is_none() {
                    return Err("cannot mutate a temporary component".into());
                }
                if let [row] = indices.as_slice() {
                    if v.shape.cols > 1 && !write {
                        let cols = v.shape.cols;
                        let stride = self.int(cols as i32);
                        let base = self.calc(Code::I_MUL, *row, stride)?;
                        let out = self.alloc(Shape::vector(v.shape.ty, cols));
                        let range = execution_ir::lanes(v.base, v.shape.len())?;
                        for column in 0..cols {
                            let k = self.int(column as i32);
                            let at = self.calc(Code::I_ADD, base, k)?;
                            self.emit(Code::LANE_GET, out.base + column, range, at.base);
                        }
                        return Ok(Place::Local(Value::Number(out)));
                    }
                }
                Ok(Place::Lane(v, self.lane(v, &indices)?))
            }
            _ => Err("invalid subscript".into()),
        }
    }
    pub(super) fn access<'a>(
        &mut self,
        s: &mut Frame<'a>,
        sub: &ast::ExprSubscript,
    ) -> Result<Value<'a>> {
        if let Expr::Attribute(attr) = &*sub.value {
            if attr.attr.as_str() == "shape" {
                let a = match self.expr(s, &attr.value)? {
                    Value::Table(_, fields) => {
                        *fields.values().next().ok_or("empty record table")?
                    }
                    value => value.array()?,
                };
                let index = symbols::integer(&sub.slice).ok_or("expected literal shape axis")?;
                // A shape-only specialization can remove an unreachable
                // wide-integer branch. The generated entry checks this
                // condition on every binding, before any staged writes.
                if a.ty == "i64" && a.rank == 1 && a.width == 1 && index == 0 {
                    if self.empty.is_some_and(|other| other != a.slot) {
                        return Err("multiple empty int64 specializations are unsupported".into());
                    }
                    self.empty = Some(a.slot);
                    return Ok(Value::Number(self.int(0)));
                }
                return Ok(Value::Number(self.size(a, index as u32)?));
            }
        }
        let place = self.subscript(s, sub, false)?;
        self.read(&place)
    }
    pub(super) fn place<'a>(&mut self, s: &mut Frame<'a>, target: &Expr) -> Result<Place<'a>> {
        if let Expr::Subscript(sub) = target {
            return self.subscript(s, sub, true);
        }
        let key = qualified(target).ok_or("expected addressable location")?;
        let root = key.split('.').next().ok_or("missing target")?;
        if key.contains('.') && matches!(s.locals.get(root), Some(Value::Row(..))) {
            return Err("record array elements are read-only".into());
        }
        if !s.defined.contains(root) {
            return Err(format!("undefined target {key}"));
        }
        if let Expr::Attribute(attribute) = target {
            let owner = self.expr(s, &attribute.value)?;
            return self.field_place(owner, &attribute.attr);
        }
        Ok(Place::Local(self.expr(s, target)?))
    }
}
