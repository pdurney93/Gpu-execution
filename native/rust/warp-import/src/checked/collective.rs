// SPDX-License-Identifier: AGPL-3.0-only
//! Lower converged Warp collectives to checked operations. Phases run
//! in order. Bitwise ballots can distribute over independent lanes.
use super::*;

fn native<'a>(
    module: &'a Symbols<'_>,
    call: &ast::ExprCall,
) -> Option<(&'a ast::StmtFunctionDef, &'a str)> {
    if !call.keywords.is_empty() {
        return None;
    }
    let [f] = module.helpers.get(ident(&call.func)?)?.as_slice() else {
        return None;
    };
    let d = intrinsics::declaration(f)?;
    let [Expr::Constant(c)] = d.args.as_slice() else {
        return None;
    };
    if !d.keywords.is_empty() || call.args.len() != f.args.args.len() {
        return None;
    }
    let Constant::Str(text) = &c.value else {
        return None;
    };
    Some((f, text))
}
fn parse(source: &str) -> Option<Vec<Stmt>> {
    ast::Suite::parse(source, "<collective>").ok()
}
fn i32_array(args: &[Argument], id: &str) -> bool {
    args.iter()
        .any(|a| a.name == id && a.array && a.ty == "i32" && a.rank == 1 && a.width == 1)
}

fn phase(module: &Symbols<'_>, body: &[Stmt], lane: &str, args: &[Argument]) -> Option<Vec<Stmt>> {
    let [_, Stmt::For(level)] = body else {
        return None;
    };
    let [work @ .., Stmt::Expr(end)] = level.body.as_slice() else {
        return None;
    };
    let Expr::Call(call) = &*end.value else {
        return None;
    };
    let (f, text) = native(module, call)?;
    let lines: Vec<_> = text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !matches!(
        lines.as_slice(),
        [
            "#if defined(__CUDA_ARCH__)" | "#ifdef __CUDA_ARCH__",
            "__syncwarp();",
            "#endif"
        ]
    ) || !call.args.is_empty()
        || f.returns.is_some()
        || !level.orelse.is_empty()
    {
        return None;
    }
    let Expr::Call(range) = &*level.iter else {
        return None;
    };
    if ident(&range.func) != Some("range")
        || range
            .args
            .iter()
            .any(|a| ident(a) == Some(lane) || ident(a).is_none() && symbols::integer(a).is_none())
    {
        return None;
    }
    let effects = flow::Effects::of(work);
    if effects.exits
        || effects.breaks
        || effects.continues
        || effects.modifies(lane)
        || effects.modifies(ident(&level.target)?)
    {
        return None;
    }
    let mut lanes = parse(&format!("for {lane} in range(32):\n    pass"))?;
    let Stmt::For(group) = lanes.first_mut()? else {
        return None;
    };
    group.body = work.to_vec();
    skip_inactive_tail(&mut group.body, lane, ident(&level.target)?, args);
    let mut outer = level.clone();
    outer.body = lanes;
    Some(vec![Stmt::For(outer)])
}

// A guard on base[level] + lane is false for a contiguous suffix.
// Check the final addition too, so pruning never hides int32 overflow.
fn skip_inactive_tail(body: &mut [Stmt], lane: &str, level: &str, args: &[Argument]) {
    let [Stmt::Assign(a), Stmt::If(guard)] = body else {
        return;
    };
    let [Expr::Name(index)] = a.targets.as_slice() else {
        return;
    };
    let Expr::BinOp(add) = &*a.value else { return };
    let Expr::Subscript(base) = &*add.left else {
        return;
    };
    let Expr::Compare(test) = &*guard.test else {
        return;
    };
    let [Expr::Subscript(limit)] = test.comparators.as_slice() else {
        return;
    };
    let Expr::BinOp(next) = &*limit.slice else {
        return;
    };
    let Some(table) = ident(&base.value) else {
        return;
    };
    if add.op != ast::Operator::Add
        || ident(&add.right) != Some(lane)
        || ident(&base.slice) != Some(level)
        || test.ops != [ast::CmpOp::Lt]
        || ident(&test.left) != Some(index.id.as_str())
        || ident(&limit.value) != Some(table)
        || next.op != ast::Operator::Add
        || ident(&next.left) != Some(level)
        || symbols::integer(&next.right) != Some(1)
        || !guard.orelse.is_empty()
        || [level, table, lane].contains(&index.id.as_str())
        || [level, lane].contains(&table)
        || !i32_array(args, table)
    {
        return;
    }
    let safe_start = i32::MAX - 31;
    if let Some(tail) = parse(&format!("if {table}[{level}] <= {safe_start}:\n    break")) {
        guard.orelse = tail;
    }
}

// Translate only unsigned bit expressions over constant ballot rows.
// The grammar excludes calls, stores, arbitrary indexing and casts.
fn bits(e: &Expr, rows: &str, n: usize, union: Option<&str>) -> Option<String> {
    let emit = |e| bits(e, rows, n, union);
    match e {
        Expr::Name(v) if Some(v.id.as_str()) == union => Some("_wg_union".into()),
        Expr::Subscript(s) if ident(&s.value) == Some(rows) => {
            let i = usize::try_from(symbols::integer(&s.slice)?).ok()?;
            (i < n).then(|| format!("_wg_mask{i}"))
        }
        Expr::Compare(c) if c.ops == [ast::CmpOp::NotEq] => Some(format!(
            "wp.uint32({} != {})",
            emit(&c.left)?,
            emit(&c.comparators[0])?
        )),
        Expr::BinOp(b) => {
            use ast::Operator::*;
            let op = match b.op {
                BitOr => "|",
                BitAnd => "&",
                LShift => "<<",
                RShift => ">>",
                _ => return None,
            };
            Some(format!("({} {op} {})", emit(&b.left)?, emit(&b.right)?))
        }
        _ => Some(format!("wp.uint32({})", symbols::integer(e)?)),
    }
}
fn bit_expr(source: &str) -> Option<Expr> {
    let mut out = String::new();
    for ch in source.chars() {
        if ch == 'u' && out.ends_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        if !ch.is_ascii_alphanumeric() && !"_()[] |&!<>=\n\t".contains(ch) {
            return None;
        }
        out.push(ch);
    }
    Expr::parse(&format!("({out})"), "<ballot>").ok()
}
// Only expressions that preserve OR and map zero to zero can be
// reduced directly. In particular, the AND of two ballot rows cannot.
fn distributes(e: &Expr) -> bool {
    use ast::Operator::*;
    match e {
        Expr::Name(_) | Expr::Subscript(_) => true,
        Expr::Compare(c) => {
            c.ops == [ast::CmpOp::NotEq]
                && symbols::integer(&c.comparators[0]) == Some(0)
                && distributes(&c.left)
        }
        Expr::BinOp(b) => match b.op {
            BitOr => distributes(&b.left) && distributes(&b.right),
            BitAnd => distributes(&b.left) && symbols::integer(&b.right).is_some(),
            LShift | RShift => {
                distributes(&b.left)
                    && symbols::integer(&b.right).is_some_and(|v| (0..32).contains(&v))
            }
            _ => false,
        },
        _ => symbols::integer(e) == Some(0),
    }
}

fn ballot(f: &ast::StmtFunctionDef, text: &str) -> Option<(usize, String, String, bool)> {
    let [input] = f.args.args.as_slice() else {
        return None;
    };
    if ident(input.def.annotation.as_deref()?) != Some("bool")
        || ident(f.returns.as_deref()?) != Some("int")
        || text.contains(['\\', '\r'])
    {
        return None;
    }
    let flag = &input.def.arg;
    let lines = text
        .lines()
        .map(|s| s.split("//").next().unwrap().trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    let [guard, cuda @ .., "#else", host, "#endif"] = lines.as_slice() else {
        return None;
    };
    if *guard != "#ifdef __CUDA_ARCH__" || *host != format!("return {flag} ? 1 : 0;") {
        return None;
    }
    let source = cuda.join(" ");
    let parts = source.split(';').map(str::trim).collect::<Vec<_>>();
    let [shared, vote, write, sync, leader, combine, result, ""] = parts.as_slice() else {
        return None;
    };
    let (rows, n) = shared
        .strip_prefix("__shared__ unsigned int ")?
        .strip_suffix(']')?
        .split_once('[')?;
    let n = n.parse::<usize>().ok()?;
    let (mask, value) = vote
        .strip_prefix("const unsigned int ")?
        .split_once(" = ")?;
    let (union, expr) = combine
        .strip_prefix("const unsigned int ")?
        .split_once(" = ")?;
    for key in [rows, mask, union] {
        checked_name(key).ok()?;
    }
    if !(1..=32).contains(&n)
        || value != format!("__ballot_sync(0xffffffffu, {flag})")
        || *write != format!("if ((threadIdx.x & 31) == 0) {rows}[threadIdx.x >> 5] = {mask}")
        || *sync != "__syncthreads()"
        || *leader != "if (threadIdx.x != 0) return 0"
    {
        return None;
    }
    let expression = bit_expr(expr)?;
    let returned = bit_expr(result.strip_prefix("return ")?)?;
    let combined = bits(&expression, rows, n, None)?;
    let output = bits(&returned, rows, n, Some(union))?;
    Some((
        n,
        combined,
        output,
        distributes(&expression) && distributes(&returned),
    ))
}

fn store<'a>(guard: &'a ast::StmtIf, tile: &str) -> Option<(String, &'a Expr)> {
    let [Stmt::Assign(a)] = guard.body.as_slice() else {
        return None;
    };
    let [Expr::Subscript(cell)] = a.targets.as_slice() else {
        return None;
    };
    if ident(&cell.slice) != Some(tile) {
        return None;
    }
    Some((checked_name(ident(&cell.value)?).ok()?.to_owned(), &a.value))
}

fn vote(
    compiler: &Compiler<'_>,
    body: &[Stmt],
    lane: &str,
    args: &[Argument],
) -> Option<(Vec<Stmt>, groups::Group)> {
    let [_, Stmt::Assign(block), producer @ .., Stmt::Assign(result), Stmt::If(last)] = body else {
        return None;
    };
    let mut leaders = vec![last];
    let work = match producer {
        [Stmt::If(early), rest @ ..] if early.orelse.is_empty() => {
            // Hoist only a uniform block exit with a leader-only store.
            let [Stmt::If(first), Stmt::Return(r)] = early.body.as_slice() else {
                return None;
            };
            if r.value.is_some() || adapters::references(&body[2..3], lane) != 1 {
                return None;
            }
            leaders.push(first);
            rest
        }
        _ => producer,
    };
    let Expr::Call(call) = &*result.value else {
        return None;
    };
    let (f, text) = native(compiler.module(), call)?;
    let (rows, combine, output, parallel) = ballot(f, text)?;
    let width = 32 * rows;
    let flag = ident(&call.args[0])?;
    let [dst] = result.targets.as_slice() else {
        return None;
    };
    let dst = ident(dst)?;
    let Expr::BinOp(div) = &*block.value else {
        return None;
    };
    let size = ident(&div.right)?;
    let [target] = block.targets.as_slice() else {
        return None;
    };
    let tile = ident(target)?;
    let effects = flow::Effects::of(work);
    if !matches!(div.op, ast::Operator::Div | ast::Operator::FloorDiv)
        || ident(&div.left) != Some(lane)
        || compiler.constants.get(size) != Some(&(width as i32))
        || effects.exits
        || effects.breaks
        || effects.continues
        || effects.modifies(lane)
        || effects.modifies(tile)
        || !last.orelse.is_empty()
    {
        return None;
    }
    for guard in &leaders {
        let Expr::Compare(test) = &*guard.test else {
            return None;
        };
        let Expr::BinOp(rem) = &*test.left else {
            return None;
        };
        if test.ops != [ast::CmpOp::Eq]
            || symbols::integer(test.comparators.first()?) != Some(0)
            || rem.op != ast::Operator::Mod
            || ident(&rem.left) != Some(lane)
            || ident(&rem.right) != Some(size)
            || !guard.orelse.is_empty()
        {
            return None;
        }
    }
    // One contribution per set bit avoids a serial walk over the
    // block. Only the final, exclusive store can be replaced this way.
    if parallel {
        if let Some((target, value)) = store(last, tile) {
            let clears = leaders.get(1).is_none_or(|first| {
                store(first, tile)
                    .is_some_and(|(key, v)| key == target && symbols::integer(v) == Some(0))
            });
            if clears
                && i32_array(args, &target)
                && ident(value) == Some(dst)
                && adapters::references(body, &target) == leaders.len()
            {
                let mut out = body[..2].to_vec();
                if leaders.len() == 2 {
                    let Stmt::If(mut exit) = body[2].clone() else {
                        return None;
                    };
                    exit.body.remove(0);
                    out.push(Stmt::If(exit));
                }
                out.extend_from_slice(work);
                let mut expr = format!(
                    "if {flag}:\n    _wg_lane = {lane} % {width}\n    _wg_bit = wp.uint32(1) << wp.uint32(_wg_lane % 32)\n"
                );
                for i in 0..rows {
                    writeln!(
                        expr,
                        "    _wg_mask{i} = wp.where(_wg_lane / 32 == {i}, _wg_bit, wp.uint32(0))"
                    )
                    .ok()?;
                }
                writeln!(expr, "    _wg_union = {combine}").ok()?;
                writeln!(
                    expr,
                    "    wp.atomic_or({target}, {tile}, wp.int32({output}))"
                )
                .ok()?;
                out.extend(parse(&expr)?);
                return Some((out, groups::Group::ballot(width, target)));
            }
        }
    }
    // Only the leader may consume the mask. A uniform early return
    // precedes the lane loop and executes once per block.
    let mut out = parse(&format!("_wg_base = wp.tid() * {width}\n{lane} = _wg_base"))?;
    out.extend_from_slice(&body[1..2 + producer.len() - work.len()]);
    for i in 0..rows {
        out.extend(parse(&format!("_wg_mask{i} = wp.uint32(0)"))?);
    }
    let mut lanes = parse(&format!(
        "for _wg_lane in range({width}):\n    {lane} = _wg_base + _wg_lane"
    ))?;
    let Stmt::For(group) = lanes.first_mut()? else {
        return None;
    };
    group.body.extend_from_slice(work);
    for i in 0..rows {
        group.body.extend(parse(&format!("if {flag} and _wg_lane / 32 == {i}:\n    _wg_mask{i} = _wg_mask{i} | (wp.uint32(1) << wp.uint32(_wg_lane % 32))"))?);
    }
    out.extend(lanes);
    out.extend(parse(&format!(
        "{lane} = _wg_base\n_wg_union = {combine}\n{dst} = wp.int32({output})"
    ))?);
    out.push(Stmt::If(last.clone()));
    Some((out, groups::Group::virtualized(width, false)))
}
pub(super) fn rewrite(
    compiler: &Compiler<'_>,
    f: &ast::StmtFunctionDef,
    args: &[Argument],
) -> Option<(ast::StmtFunctionDef, groups::Group)> {
    let body = symbols::without_doc(&f.body);
    let lane = checked_name(adapters::tid(body.first()?)?).ok()?;
    let (stmts, group) = if let Some(steps) = phase(compiler.module(), body, lane, args) {
        (steps, groups::Group::virtualized(32, true))
    } else {
        vote(compiler, body, lane, args)?
    };
    let effects = flow::Effects::of(body);
    // Any additional tid would observe the physical worker instead
    // of the virtual lane, including one nested in another expression.
    struct ThreadId(bool);
    impl ast::Visitor for ThreadId {
        fn visit_expr_call(&mut self, c: ast::ExprCall) {
            self.0 |= warp(&c.func) == Some("tid");
            self.generic_visit_expr_call(c);
        }
    }
    use ast::Visitor;
    let mut extra = ThreadId(false);
    for stmt in &body[1..] {
        extra.visit_stmt(stmt.clone());
    }
    if extra.0
        || f.args
            .args
            .iter()
            .any(|a| a.def.arg.starts_with("_wg_") || effects.rebinds(a.def.arg.as_str()))
        || compaction::uses(body).keys().any(|k| k.starts_with("_wg_"))
    {
        return None;
    }
    let mut typed = f.clone();
    typed.body = stmts;
    Some((typed, group))
}
