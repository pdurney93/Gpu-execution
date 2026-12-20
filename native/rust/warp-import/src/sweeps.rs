// SPDX-License-Identifier: AGPL-3.0-only
//! One invocation owns a strided column. A forward and a backward
//! substitution may share that column, but never another worker's row.
use super::*;
use ast::Operator;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Shape {
    stride: String,
    height: String,
    map: Option<String>,
}
pub(super) struct Sweep {
    shape: Shape,
    induction: String,
    row: String,
    backward: bool,
    pub previous: bool,
    coordinates: Option<Coordinates>,
}
#[derive(Clone)]
pub(super) struct Coordinates {
    shape: Shape,
    column: String,
    layer: String,
}
pub(super) struct Peer {
    name: String,
    table: String,
}
#[derive(Default)]
pub(super) struct Lines {
    pub active: Option<Sweep>,
    pub coordinates: Option<Coordinates>,
    pub peer: Option<Peer>,
    accessed: HashMap<String, (Shape, usize)>,
    peers: HashMap<String, String>,
    pub selections: HashMap<String, std::collections::BTreeSet<(String, String)>>,
}
impl Lines {
    pub fn exchange(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.accessed, &mut other.accessed);
        std::mem::swap(&mut self.peers, &mut other.peers);
        std::mem::swap(&mut self.selections, &mut other.selections);
    }
    pub fn start(&mut self, sweep: Option<Sweep>) {
        if let Some(plan) = &sweep {
            if let Some(rows) = &plan.shape.map {
                self.selections
                    .entry(rows.clone())
                    .or_default()
                    .insert((plan.shape.stride.clone(), plan.shape.height.clone()));
            }
            self.coordinates = plan.coordinates.clone();
        }
        self.active = sweep;
    }
    pub fn coordinate(&self, key: &str) -> Option<grid::Axis> {
        let c = self.coordinates.as_ref()?;
        if c.column == key {
            Some(grid::Axis::Input(c.shape.stride.clone()))
        } else if c.layer == key {
            Some(grid::Axis::Input(c.shape.height.clone()))
        } else {
            None
        }
    }
    pub fn forward(&self, bindings: &HashMap<String, String>) -> Option<Coordinates> {
        let c = self.coordinates.as_ref()?;
        Some(Coordinates {
            shape: c.shape.clone(),
            column: bindings.get(&c.column)?.clone(),
            layer: bindings.get(&c.layer)?.clone(),
        })
    }
    pub fn current(&self, key: &str) -> bool {
        matches!(&self.active, Some(plan) if plan.row==key)
    }
    pub fn assume(&mut self, test: &Expr) -> bool {
        let Some(plan) = &mut self.active else {
            return false;
        };
        let prior = plan.previous;
        if let Expr::Compare(c) = test {
            if c.ops.as_slice() == [ast::CmpOp::Gt]
                && expression::zero(&c.comparators[0])
                && ident(&c.left) == Some(&plan.induction)
                && !plan.backward
            {
                plan.previous = true;
            }
        }
        prior
    }
    pub fn restore(&mut self, previous: bool) {
        if let Some(plan) = &mut self.active {
            plan.previous = previous;
        }
    }
}
fn binary(e: &Expr, op: Operator) -> Option<(&Expr, &Expr)> {
    let Expr::BinOp(b) = e else { return None };
    (b.op == op).then_some((b.left.as_ref(), b.right.as_ref()))
}
impl Compiler<'_> {
    pub(super) fn sweep(&self, index: &str, bounds: &[Expr], body: &[Stmt]) -> Option<Sweep> {
        let [thread_id] = self.indices.as_slice() else {
            return None;
        };
        if self.depth != 0 || self.loop_depth != 0 || self.expanded || self.checked_single {
            return None;
        }
        let (height, backward) = match bounds {
            [end] => (self.reference(end)?, false),
            [start, end] if self.constant_index(start) == Some(1) => (self.reference(end)?, true),
            _ => return None,
        };
        let effects = flow::Effects::of(body);
        let mut layer = index;
        let mut assignment = body.first()?;
        let mut descending = None;
        // Accept either the inline reverse coordinate or a single local
        // definition immediately preceding the row calculation.
        if backward {
            if let Stmt::Assign(a) = assignment {
                if binary(&a.value, Operator::Sub).is_some() {
                    let [key] = a.targets.as_slice() else {
                        return None;
                    };
                    layer = ident(key)?;
                    if !effects.stable(layer)
                        || self.locals.contains_key(layer)
                        || self.params.contains(layer)
                    {
                        return None;
                    }
                    descending = Some(a.value.as_ref());
                    assignment = body.get(1)?;
                }
            }
        }
        let Stmt::Assign(start) = assignment else {
            return None;
        };
        let [target] = start.targets.as_slice() else {
            return None;
        };
        let row = ident(target)?;
        if !effects.stable(row)
            || effects.modifies(index)
            || self.locals.contains_key(row)
            || self.params.contains(row)
        {
            return None;
        }
        let (multiple, thread) = binary(&start.value, Operator::Add)?;
        let (level, step) = binary(multiple, Operator::Mult)?;
        let stride = self.reference(step)?;
        let column = ident(thread)?;
        if !self.effects.stable(column) {
            return None;
        }
        let map = if column == thread_id {
            None
        } else {
            Some(self.row_aliases.get(column)?.clone())
        };
        for parameter in [&height, &stride] {
            if self.locals.get(parameter) != Some(&"i32")
                || !self.params.contains(parameter)
                || self.effects.modifies(parameter)
            {
                return None;
            }
        }
        if backward {
            if descending.is_some() && ident(level) != Some(layer) {
                return None;
            }
            let (last, k) = binary(descending.unwrap_or(level), Operator::Sub)?;
            let (end, one) = binary(last, Operator::Sub)?;
            if ident(k) != Some(index)
                || self.reference(end).as_ref() != Some(&height)
                || self.constant_index(one) != Some(1)
            {
                return None;
            }
        } else if ident(level) != Some(index) {
            return None;
        }
        let shape = Shape {
            stride,
            height,
            map,
        };
        let coordinates = if (!backward || descending.is_some()) && shape.map.is_some() {
            Some(Coordinates {
                shape: shape.clone(),
                column: column.into(),
                layer: layer.into(),
            })
        } else {
            None
        };
        Some(Sweep {
            shape,
            row: row.into(),
            induction: index.into(),
            backward,
            previous: false,
            coordinates,
        })
    }
    // A peer is valid only in the loop whose first definition fetched
    // it from this column of an immutable adjacency table. The loop
    // bound and the lookup must refer to the same physical binding.
    pub(super) fn peer_loop(&self, index: &str, bounds: &[Expr], body: &[Stmt]) -> Option<Peer> {
        let coords = self.sweeps.coordinates.as_ref()?;
        let [end] = bounds else {
            return None;
        };
        let grid::Axis::Dimension(table, 2, 1) = self.grid_extent(end)? else {
            return None;
        };
        if self.arrays.get(&table) != Some(&"i32") || self.vectors.contains_key(&table) {
            return None;
        }
        let Stmt::Assign(start) = body.first()? else {
            return None;
        };
        let [target] = start.targets.as_slice() else {
            return None;
        };
        let name = ident(target)?;
        let effects = flow::Effects::of(body);
        if self.params.contains(name)
            || self.locals.contains_key(name)
            || !effects.stable(name)
            || effects.modifies(index)
        {
            return None;
        }
        let Expr::Subscript(s) = start.value.as_ref() else {
            return None;
        };
        let [col, edge] = items(&s.slice) else {
            return None;
        };
        if self.reference(&s.value).as_ref() != Some(&table)
            || ident(col) != Some(&coords.column)
            || ident(edge) != Some(index)
        {
            return None;
        }
        Some(Peer {
            name: name.into(),
            table,
        })
    }
    pub(super) fn peer_access(&mut self, name: &str, e: &Expr) -> Result<bool> {
        let (Some(c), Some(peer)) = (&self.sweeps.coordinates, &self.sweeps.peer) else {
            return Ok(false);
        };
        let Some((multiple, link)) = binary(e, Operator::Add) else {
            return Ok(false);
        };
        let Some((level, step)) = binary(multiple, Operator::Mult) else {
            return Ok(false);
        };
        if ident(level) != Some(&c.layer)
            || self.reference(step).as_ref() != Some(&c.shape.stride)
            || ident(link) != Some(&peer.name)
        {
            return Ok(false);
        }
        if !self.bands.nonnegative.contains(&peer.name) {
            return Err("line peer requires a nonnegative guard".into());
        }
        let (previous, _) = self
            .sweeps
            .accessed
            .entry(name.into())
            .or_insert((c.shape.clone(), 1));
        if previous != &c.shape {
            return Err("incompatible adjacent line shapes".into());
        }
        if let Some(prior) = self.sweeps.peers.insert(name.into(), peer.table.clone()) {
            if prior != peer.table {
                return Err("incompatible peer mappings".into());
            }
        }
        self.indexed.insert(name.into());
        Ok(true)
    }
    pub(super) fn selection_checks(&mut self, name: &str) -> Result<String> {
        let mut checks = String::new();
        if let Some(dimensions) = self.sweeps.selections.remove(name) {
            if self.writes.contains(name) {
                return Err("a line selection must be immutable".into());
            }
            for (stride, height) in dimensions {
                checks.push_str(&format!("#[selected_lines(v_{stride},v_{height})] "));
            }
        }
        Ok(checks)
    }
    pub(super) fn line_access(&mut self, name: &str, e: &Expr, write: bool) -> Result<bool> {
        let Some(plan) = &self.sweeps.active else {
            return Ok(false);
        };
        let [row, rest @ ..] = items(e) else {
            return Ok(false);
        };
        if ident(row) != Some(&plan.row) {
            let Expr::BinOp(adj) = row else {
                return Ok(false);
            };
            if ident(&adj.left) != Some(&plan.row)
                || self.reference(&adj.right).as_ref() != Some(&plan.shape.stride)
            {
                return Ok(false);
            }
            if write
                || !matches!(
                    (adj.op, plan.backward, plan.previous),
                    (Operator::Add, true, _) | (Operator::Sub, false, true)
                )
            {
                return Err("adjacent level access requires a proven interior row".into());
            }
        }
        let required = match rest {
            [] if self.ranks[name] == 1 => self.vectors.get(name).copied().unwrap_or(1),
            [column] if !write && self.ranks[name] == 2 => {
                if let Some(k) = self.constant_index(column) {
                    k.checked_add(1).ok_or("invalid sweep width")?
                } else {
                    *self
                        .fixed
                        .get(ident(column).ok_or("expected bounded column")?)
                        .ok_or("unbounded sweep column")?
                }
            }
            _ => return Err("invalid strided line access".into()),
        };
        let (previous, width) = self
            .sweeps
            .accessed
            .entry(name.into())
            .or_insert((plan.shape.clone(), required));
        if previous != &plan.shape {
            return Err("incompatible line shapes".into());
        }
        *width = (*width).max(required);
        self.indexed.insert(name.into());
        if write {
            self.writes.insert(name.into());
        }
        Ok(true)
    }
    pub(super) fn line_check(&self, name: &str) -> Result<String> {
        let Some((shape, width)) = self.sweeps.accessed.get(name) else {
            return Ok(String::new());
        };
        if self.packed.contains_key(name)
            || self.direct.contains(name)
            || self.tables.contains_key(name)
            || self.segmented.contains_key(name)
            || self.partitions.contains_key(name)
            || self.slots.contains_key(name)
            || self.neighbours.contains(name)
            || self.band_accesses.contains_key(name)
            || self.reductions.contains_key(name)
            || self.tile_width.is_some()
            || self.single
            || self.ordered
        {
            return Err("cannot mix line ownership and other access patterns".into());
        }
        let rank = self.ranks[name];
        let policy = if self.vectors.contains_key(name) {
            format!("#[vectors({width})] ")
        } else if self.writes.contains(name) {
            "#[covers(1)] ".to_owned()
        } else {
            format!("#[independent({rank})] ")
        };
        let mut edges = String::new();
        if let Some(links) = self.sweeps.peers.get(name) {
            let map = shape
                .map
                .as_ref()
                .ok_or("line peers require selected columns")?;
            if self.writes.contains(links) || self.writes.contains(map) {
                return Err("line selection and adjacency must remain immutable".into());
            }
            edges = format!("#[line_links(v_{map},v_{links},v_{})] ", shape.stride);
        }
        Ok(format!(
            "{edges}#[sweep(v_{},v_{},{width},{rank})] {policy}",
            shape.stride, shape.height
        ))
    }
}
