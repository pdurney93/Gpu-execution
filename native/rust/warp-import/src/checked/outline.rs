// SPDX-License-Identifier: AGPL-3.0-only
//! Share a large checked helper across sites with the same typed inputs,
//! constants and storage bindings. Each logical worker owns its registers.
//! All branches, including the possible return edges, have static targets
//! and are visible to verification, liveness and register allocation.
use super::*;

pub(super) struct Routine<'a> {
    function: &'a ast::StmtFunctionDef,
    inputs: Vec<Value<'a>>,
    result: Value<'a>,
    entry: u32,
    site: Number,
    exit: usize,
    continuations: Vec<u32>,
}

fn compatible(left: &Value<'_>, right: &Value<'_>) -> bool {
    match (left, right) {
        (Value::Number(x), Value::Number(y)) => x.shape == y.shape && x.known == y.known,
        (Value::Array(a), Value::Array(b)) => a == b,
        (Value::Object(a, xs), Value::Object(b, ys)) | (Value::Row(a, xs), Value::Row(b, ys)) => {
            if !std::ptr::eq(*a, *b) || xs.len() != ys.len() {
                return false;
            }
            for (key, x) in xs {
                let Some(y) = ys.get(key) else { return false };
                if !compatible(x, y) {
                    return false;
                }
            }
            true
        }
        (Value::Tuple(xs), Value::Tuple(ys)) => compatible_arguments(xs, ys),
        _ => false,
    }
}
fn compatible_arguments(xs: &[Value<'_>], ys: &[Value<'_>]) -> bool {
    if xs.len() != ys.len() {
        return false;
    }
    for (x, y) in xs.iter().zip(ys) {
        if !compatible(x, y) {
            return false;
        }
    }
    true
}

impl Builder {
    pub(super) fn shared_call<'a>(
        &mut self,
        parent: &mut Frame<'a>,
        mut child: Frame<'a>,
        function: &'a ast::StmtFunctionDef,
        values: Vec<Value<'a>>,
    ) -> Result<Value<'a>> {
        for routine in &mut parent.routines {
            if !std::ptr::eq(routine.function, function)
                || !compatible_arguments(&routine.inputs, &values)
            {
                continue;
            }
            for (dst, src) in routine.inputs.iter().zip(&values) {
                self.assign(dst, src)?;
            }
            let caller = self.int(routine.continuations.len() as i32);
            self.copy(routine.site, caller)?;
            self.emit(Code::JUMP, routine.entry, 0, 0);
            routine.continuations.push(self.instructions.len() as u32);
            // A second expression can call the same routine before the
            // first result is used. Always snapshot the value at return.
            return self.duplicate(&routine.result, false);
        }
        let mut inputs = vec![];
        for (arg, value) in function.args.args.iter().zip(values) {
            let input = self.duplicate(&value, true)?;
            child.local(arg.def.arg.as_str(), input.clone());
            inputs.push(input);
        }
        let mut site = self.int(0);
        site.known = None;
        let entry = self.instructions.len() as u32;
        // Do not publish a partially lowered body. Recursive calls still
        // hit the ordinary bounded call depth and cannot alias this frame.
        std::mem::swap(&mut parent.routines, &mut child.routines);
        self.depth += 1;
        let result = self.body(&mut child, &function.body);
        self.depth -= 1;
        std::mem::swap(&mut parent.routines, &mut child.routines);
        let result = result?;
        let exit = self.jump(Code::JUMP, 0);
        let continuation = self.instructions.len() as u32;
        let returned = self.duplicate(&result, false)?;
        parent.routines.push(Routine {
            function,
            inputs,
            result,
            entry,
            site,
            exit,
            continuations: vec![continuation],
        });
        Ok(returned)
    }

    pub(super) fn link_returns(&mut self, routines: Vec<Routine<'_>>) -> Result<()> {
        if routines.is_empty() {
            return Ok(());
        }
        for routine in routines {
            let Some((&last, rest)) = routine.continuations.split_last() else {
                return Err("helper has no continuation".into());
            };
            if rest.is_empty() {
                self.instructions[routine.exit].dest = last;
                continue;
            }
            self.patch(routine.exit);
            for (id, &target) in rest.iter().enumerate() {
                let index = self.int(id as i32);
                let other = self.calc(Code::NE, routine.site, index)?;
                self.emit(Code::BRANCH_ZERO, target, other.base, 0);
            }
            self.emit(Code::JUMP, last, 0, 0);
        }
        self.emit(Code::END, 0, 0, 0);
        Ok(())
    }
}
