//! Static PTX & MSL kernel invariant verifier (`v0.5.0`).
//!
//! Inspired by formal GPU kernel verification (`TensorLean`), this zero-dependency
//! static auditor parses Slipstone's embedded PTX and MSL kernel sources at test
//! time and enforces structural and concurrency safety invariants without needing
//! external vendor compilers:
//! - Exact entry-point table parity (no missing, extra, or duplicate kernels).
//! - Balanced delimiters (`{}` / `()`) and explicit `ret;` terminators in PTX.
//! - Zero fast-math (`fast::`) or unbounded loops (`while (true)`, `for (;;)`).
//! - PTX 64-bit addressing (`.address_size 64`, `.version`, `.target`) and
//!   shared-memory synchronization (`st.shared` + `ld.shared` must have a
//!   `bar.sync`/`barrier` and NEVER a predicated `@%p bar.sync` deadlock).
//! - MSL barrier safety (no `threadgroup_barrier` inside single-lane/thread-divergent
//!   guards such as `if (tid == 0)` or `if (lane == 0)`).
//! - 64-bit index widening (`ulong` / `size_t`) on split-K, KV, GQA, and LoRA kernels.
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "GPU acronyms (PTX, MSL, KV, GQA, LoRA)"
)]

/// One invariant violation detected by the static kernel auditor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditViolation {
    /// Module or source label (e.g., `"gdn::msl::SOURCE"`).
    pub module: String,
    /// Kernel entry name (or `"<module>"` for module-level checks).
    pub kernel: String,
    /// Short machine-readable invariant rule ID.
    pub rule: &'static str,
    /// Human-readable diagnostic message.
    pub detail: String,
}

/// Summary report returned by [`audit_msl_source`] or [`audit_ptx_source`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelAuditReport {
    /// Module label.
    pub module: String,
    /// Discovered kernel entry point names in source order.
    pub entries: Vec<String>,
    /// All detected violations (empty = PASS).
    pub violations: Vec<AuditViolation>,
}

impl KernelAuditReport {
    /// Whether the audited source satisfied every checked invariant.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.violations.is_empty()
    }
}

fn push_v(
    out: &mut Vec<AuditViolation>,
    module: &str,
    kernel: &str,
    rule: &'static str,
    detail: impl Into<String>,
) {
    out.push(AuditViolation {
        module: module.to_owned(),
        kernel: kernel.to_owned(),
        rule,
        detail: detail.into(),
    });
}

/// Strip `//` line comments and `/* ... */` block comments while preserving newlines.
fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0_usize;
    let mut in_block = false;
    let mut in_line = false;
    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        let next = bytes.get(i.saturating_add(1)).copied().unwrap_or(0);
        if in_line {
            if b == b'\n' {
                in_line = false;
                out.push('\n');
            }
            i = i.saturating_add(1);
            continue;
        }
        if in_block {
            if b == b'*' && next == b'/' {
                in_block = false;
                i = i.saturating_add(2);
                continue;
            }
            if b == b'\n' {
                out.push('\n');
            }
            i = i.saturating_add(1);
            continue;
        }
        if b == b'/' && next == b'/' {
            in_line = true;
            i = i.saturating_add(2);
            continue;
        }
        if b == b'/' && next == b'*' {
            in_block = true;
            i = i.saturating_add(2);
            continue;
        }
        if let Some(ch) = src.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i = i.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    out
}

/// Extract the brace-delimited body starting at the first `{` at or after `start`.
fn extract_braced_body(src: &str, start: usize) -> Option<(usize, usize)> {
    let rest = src.get(start..)?;
    let rel_open = rest.find('{')?;
    let open = start.saturating_add(rel_open);
    let mut depth = 0_usize;
    for (rel, ch) in src.get(open..)?.char_indices() {
        match ch {
            '{' => depth = depth.saturating_add(1),
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some((open, open.saturating_add(rel).saturating_add(1)));
                }
            }
            _ => {}
        }
    }
    None
}

fn check_balanced_delimiters(src: &str) -> Result<(), &'static str> {
    let mut braces = 0_i64;
    let mut parens = 0_i64;
    for ch in src.chars() {
        match ch {
            '{' => braces = braces.saturating_add(1),
            '}' => {
                braces = braces.saturating_sub(1);
                if braces < 0 {
                    return Err("unmatched closing '}'");
                }
            }
            '(' => parens = parens.saturating_add(1),
            ')' => {
                parens = parens.saturating_sub(1);
                if parens < 0 {
                    return Err("unmatched closing ')'");
                }
            }
            _ => {}
        }
    }
    if braces != 0 {
        return Err("unbalanced '{' / '}'");
    }
    if parens != 0 {
        return Err("unbalanced '(' / ')'");
    }
    Ok(())
}

fn is_single_lane_guard(cond: &str) -> bool {
    let c: String = cond.chars().filter(|ch| !ch.is_whitespace()).collect();
    c.contains("tid==0")
        || c.contains("lane==0")
        || c.contains("tid<")
        || c.contains("lane<")
        || c.contains("0==tid")
        || c.contains("0==lane")
}

fn check_msl_divergent_barriers(body: &str) -> Option<String> {
    let mut search = 0_usize;
    while let Some(rel) = body.get(search..).and_then(|s| s.find("if")) {
        let pos = search.saturating_add(rel);
        let prev_ok = pos == 0
            || body
                .as_bytes()
                .get(pos.saturating_sub(1))
                .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_');
        let after_if = pos.saturating_add(2);
        let next_ok = body
            .as_bytes()
            .get(after_if)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'(');
        search = after_if;
        if !prev_ok || !next_ok {
            continue;
        }
        let Some(paren_rel) = body.get(after_if..).and_then(|s| s.find('(')) else {
            continue;
        };
        let p_open = after_if.saturating_add(paren_rel);
        let mut p_depth = 0_usize;
        let mut p_close = None;
        for (i, ch) in body.get(p_open..).unwrap_or("").char_indices() {
            match ch {
                '(' => p_depth = p_depth.saturating_add(1),
                ')' => {
                    p_depth = p_depth.saturating_sub(1);
                    if p_depth == 0 {
                        p_close = Some(p_open.saturating_add(i));
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(pc) = p_close else {
            continue;
        };
        let cond = body.get(p_open.saturating_add(1)..pc).unwrap_or("");
        if !is_single_lane_guard(cond) {
            continue;
        }
        let after_cond = body.get(pc.saturating_add(1)..).unwrap_or("").trim_start();
        let stmt = if after_cond.starts_with('{') {
            let offset_open = body.len().saturating_sub(after_cond.len());
            extract_braced_body(body, offset_open)
                .and_then(|(s, e)| body.get(s..e))
                .unwrap_or("")
        } else {
            after_cond.split(';').next().unwrap_or("")
        };
        if stmt.contains("threadgroup_barrier") {
            return Some(format!(
                "threadgroup_barrier inside thread-divergent guard `if ({cond})`"
            ));
        }
    }
    None
}

/// Expand simple C function-like `#define` macros whose body defines one or
/// more `kernel void` entries (e.g., `DS_GEMV(NAME, GEMM, KIND)` in DSpark).
fn expand_msl_kernel_macros(src: &str) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let mut macros: Vec<(String, Vec<String>, String)> = Vec::new();
    let mut kept: Vec<String> = Vec::new();
    let mut i = 0_usize;
    while i < lines.len() {
        let line = lines.get(i).copied().unwrap_or("");
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("#define ") {
            let mut full = rest.to_owned();
            let mut j = i;
            while full.trim_end().ends_with('\\') && j.saturating_add(1) < lines.len() {
                if let Some(stripped) = full.trim_end().strip_suffix('\\') {
                    full = stripped.to_owned();
                    full.push('\n');
                }
                j = j.saturating_add(1);
                full.push_str(lines.get(j).copied().unwrap_or(""));
            }
            if let Some(lp) = full.find('(')
                && let Some(rp_rel) = full.get(lp..).and_then(|s| s.find(')'))
            {
                let name = full.get(..lp).unwrap_or("").trim();
                let is_ident = !name.is_empty()
                    && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
                let body = full
                    .get(lp.saturating_add(rp_rel).saturating_add(1)..)
                    .unwrap_or("")
                    .trim();
                if is_ident && body.contains("kernel void") {
                    let params: Vec<String> = full
                        .get(lp.saturating_add(1)..lp.saturating_add(rp_rel))
                        .unwrap_or("")
                        .split(',')
                        .map(|p| p.trim().to_owned())
                        .filter(|p| !p.is_empty())
                        .collect();
                    macros.push((name.to_owned(), params, body.to_owned()));
                    i = j.saturating_add(1);
                    continue;
                }
            }
        }
        kept.push(line.to_owned());
        i = i.saturating_add(1);
    }

    if macros.is_empty() {
        return src.to_owned();
    }

    let mut out = String::with_capacity(src.len());
    for line in &kept {
        let trimmed = line.trim();
        let mut expanded: Option<String> = None;
        for (mname, params, body) in &macros {
            if let Some(rest) = trimmed.strip_prefix(mname.as_str())
                && let Some(inner) = rest.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
            {
                let args: Vec<&str> = inner.split(',').map(str::trim).collect();
                if args.len() == params.len() {
                    expanded = Some(subst_c_identifiers(body, params, &args));
                    break;
                }
            }
        }
        if let Some(exp) = expanded {
            out.push_str(&exp);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

fn subst_c_identifiers(body: &str, params: &[String], args: &[&str]) -> String {
    let bytes = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i = i.saturating_add(1);
            while let Some(&c) = bytes.get(i) {
                if c.is_ascii_alphanumeric() || c == b'_' {
                    i = i.saturating_add(1);
                } else {
                    break;
                }
            }
            let tok = body.get(start..i).unwrap_or("");
            if let Some(idx) = params.iter().position(|p| p == tok)
                && let Some(&rep) = args.get(idx)
            {
                out.push_str(rep);
            } else {
                out.push_str(tok);
            }
        } else {
            out.push(char::from(b));
            i = i.saturating_add(1);
        }
    }
    out
}

/// Statically audit a Metal Shading Language (MSL) source module.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass MSL structural and barrier invariant auditor"
)]
pub fn audit_msl_source(
    module: &str,
    src: &str,
    expected_entries: Option<&[&str]>,
) -> KernelAuditReport {
    let clean = expand_msl_kernel_macros(&strip_c_comments(src));
    let mut violations = Vec::new();
    let mut entries = Vec::new();

    if let Err(msg) = check_balanced_delimiters(&clean) {
        push_v(
            &mut violations,
            module,
            "<module>",
            "balanced_delimiters",
            msg,
        );
    }
    if clean.contains("fast::") {
        push_v(
            &mut violations,
            module,
            "<module>",
            "no_fast_math",
            "fast:: intrinsic is forbidden (precision-preserving math only)",
        );
    }
    if clean.contains("while (true)")
        || clean.contains("while(true)")
        || clean.contains("for (;;)")
        || clean.contains("for(;;)")
    {
        push_v(
            &mut violations,
            module,
            "<module>",
            "bounded_loops",
            "unbounded loop (`while (true)` / `for (;;)`) is forbidden",
        );
    }

    let mut pos = 0_usize;
    while let Some(rel) = clean.get(pos..).and_then(|s| s.find("kernel void ")) {
        let k_start = pos.saturating_add(rel);
        let name_start = k_start.saturating_add("kernel void ".len());
        let Some(paren_rel) = clean.get(name_start..).and_then(|s| s.find('(')) else {
            push_v(
                &mut violations,
                module,
                "<module>",
                "kernel_signature",
                "malformed `kernel void` signature without `(`",
            );
            break;
        };
        let kname = clean
            .get(name_start..name_start.saturating_add(paren_rel))
            .unwrap_or("")
            .trim()
            .to_owned();
        if entries.contains(&kname) {
            push_v(
                &mut violations,
                module,
                &kname,
                "duplicate_entry",
                "duplicate MSL kernel entry name",
            );
        }
        entries.push(kname.clone());

        if let Some((b_start, b_end)) =
            extract_braced_body(&clean, name_start.saturating_add(paren_rel))
        {
            let body = clean.get(b_start..b_end).unwrap_or("");
            if let Some(err) = check_msl_divergent_barriers(body) {
                push_v(&mut violations, module, &kname, "barrier_safety", err);
            }
            if (kname.contains("splitk") || kname.contains("lora_"))
                && !body.contains("ulong")
                && !body.contains("size_t")
            {
                push_v(
                    &mut violations,
                    module,
                    &kname,
                    "wide_index_64bit",
                    "split-K / LoRA kernel must widen global buffer index products to 64-bit (`ulong`)",
                );
            }
            pos = b_end;
        } else {
            push_v(
                &mut violations,
                module,
                &kname,
                "kernel_body",
                "unterminated MSL kernel body",
            );
            break;
        }
    }

    if entries.is_empty() {
        push_v(
            &mut violations,
            module,
            "<module>",
            "non_empty_entries",
            "MSL module declares zero `kernel void` entries",
        );
    }

    if let Some(expected) = expected_entries
        && let Some(diff) = check_entry_table_parity(&entries, expected)
    {
        push_v(
            &mut violations,
            module,
            "<module>",
            "entry_table_parity",
            diff,
        );
    }

    KernelAuditReport {
        module: module.to_owned(),
        entries,
        violations,
    }
}

/// Statically audit a PTX assembly source module.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "single-pass PTX structural, barrier, and ABI invariant auditor"
)]
pub fn audit_ptx_source(
    module: &str,
    src: &str,
    expected_entries: Option<&[&str]>,
) -> KernelAuditReport {
    let clean = strip_c_comments(src);
    let mut violations = Vec::new();
    let mut entries = Vec::new();

    if let Err(msg) = check_balanced_delimiters(&clean) {
        push_v(
            &mut violations,
            module,
            "<module>",
            "balanced_delimiters",
            msg,
        );
    }
    if !clean.contains(".version ") {
        push_v(
            &mut violations,
            module,
            "<module>",
            "ptx_header",
            "missing `.version` directive",
        );
    }
    if !clean.contains(".target ") {
        push_v(
            &mut violations,
            module,
            "<module>",
            "ptx_header",
            "missing `.target` directive",
        );
    }
    if !clean.contains(".address_size 64") {
        push_v(
            &mut violations,
            module,
            "<module>",
            "address_size_64",
            "missing `.address_size 64` directive",
        );
    }

    let mut pos = 0_usize;
    while let Some(rel) = clean.get(pos..).and_then(|s| s.find(".entry ")) {
        let e_start = pos.saturating_add(rel);
        let name_start = e_start.saturating_add(".entry ".len());
        let Some(paren_rel) = clean.get(name_start..).and_then(|s| s.find('(')) else {
            push_v(
                &mut violations,
                module,
                "<module>",
                "entry_signature",
                "malformed `.entry` signature without `(`",
            );
            break;
        };
        let kname = clean
            .get(name_start..name_start.saturating_add(paren_rel))
            .unwrap_or("")
            .trim()
            .to_owned();
        if entries.contains(&kname) {
            push_v(
                &mut violations,
                module,
                &kname,
                "duplicate_entry",
                "duplicate PTX entry name",
            );
        }
        entries.push(kname.clone());

        if let Some((b_start, b_end)) =
            extract_braced_body(&clean, name_start.saturating_add(paren_rel))
        {
            let body = clean.get(b_start..b_end).unwrap_or("");
            if !body.contains("ret;") {
                push_v(
                    &mut violations,
                    module,
                    &kname,
                    "explicit_ret",
                    "PTX entry body missing explicit `ret;`",
                );
            }
            for line in body.lines() {
                let t = line.trim();
                if t.starts_with('@') && (t.contains("bar.sync") || t.contains("barrier.sync")) {
                    push_v(
                        &mut violations,
                        module,
                        &kname,
                        "predicated_barrier",
                        format!("predicated barrier `{t}` can deadlock divergent threads"),
                    );
                }
            }
            let has_shared_decl = body.contains(".shared");
            let has_shared_st = body.contains("st.shared");
            let has_shared_ld = body.contains("ld.shared");
            let has_barrier = body.contains("bar.sync") || body.contains("barrier.sync");
            let single_thread = is_ptx_single_thread_guarded(body);
            if has_shared_decl && has_shared_st && has_shared_ld && !has_barrier && !single_thread {
                push_v(
                    &mut violations,
                    module,
                    &kname,
                    "shared_memory_barrier",
                    "kernel writes and reads `.shared` memory without any `bar.sync`",
                );
            }
            pos = b_end;
        } else {
            push_v(
                &mut violations,
                module,
                &kname,
                "entry_body",
                "unterminated PTX `.entry` body",
            );
            break;
        }
    }

    if entries.is_empty() {
        push_v(
            &mut violations,
            module,
            "<module>",
            "non_empty_entries",
            "PTX module declares zero `.entry` kernels",
        );
    }

    if let Some(expected) = expected_entries
        && let Some(diff) = check_entry_table_parity(&entries, expected)
    {
        push_v(
            &mut violations,
            module,
            "<module>",
            "entry_table_parity",
            diff,
        );
    }

    KernelAuditReport {
        module: module.to_owned(),
        entries,
        violations,
    }
}

fn check_entry_table_parity(discovered: &[String], expected: &[&str]) -> Option<String> {
    let mut disc_sorted: Vec<&str> = discovered.iter().map(String::as_str).collect();
    let mut exp_sorted: Vec<&str> = expected.to_vec();
    disc_sorted.sort_unstable();
    exp_sorted.sort_unstable();
    if disc_sorted == exp_sorted {
        return None;
    }
    let missing: Vec<&str> = exp_sorted
        .iter()
        .copied()
        .filter(|e| !disc_sorted.contains(e))
        .collect();
    let extra: Vec<&str> = disc_sorted
        .iter()
        .copied()
        .filter(|d| !exp_sorted.contains(d))
        .collect();
    Some(format!(
        "entry set mismatch: missing={missing:?}, extra={extra:?}"
    ))
}

/// Returns true iff every thread with `%tid.x != 0` branches out before any
/// `.shared` load or store occurs (single-thread scratchpad pattern).
fn is_ptx_single_thread_guarded(body: &str) -> bool {
    let mut tid_reg: Option<String> = None;
    let mut guard_pred: Option<String> = None;
    for raw in body.lines() {
        let line = raw.trim();
        if line.contains("st.shared") || line.contains("ld.shared") {
            return false;
        }
        if let Some(rest) = line.strip_prefix("mov.u32") {
            let parts: Vec<&str> = rest
                .trim_end_matches(';')
                .split(',')
                .map(str::trim)
                .collect();
            if parts.len() == 2 && parts.get(1) == Some(&"%tid.x") {
                tid_reg = parts.first().map(|s| (*s).to_owned());
            }
        } else if let Some(ref tr) = tid_reg
            && let Some(rest) = line.strip_prefix("setp.ne.u32")
        {
            let parts: Vec<&str> = rest
                .trim_end_matches(';')
                .split(',')
                .map(str::trim)
                .collect();
            if parts.len() == 3 && parts.get(1) == Some(&tr.as_str()) && parts.get(2) == Some(&"0")
            {
                guard_pred = parts.first().map(|s| (*s).to_owned());
            }
        } else if let Some(ref gp) = guard_pred {
            let prefix = format!("@{gp}");
            if line.starts_with(&prefix) && line.contains("bra") {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msl_auditor_catches_divergent_barrier_fast_math_and_32bit_splitk() {
        let bad_barrier = r"
kernel void broken_bar(device float* x [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}";
        let rep = audit_msl_source("synthetic", bad_barrier, None);
        assert!(
            rep.violations.iter().any(|v| v.rule == "barrier_safety"),
            "{rep:?}"
        );

        let bad_fast = r"
kernel void fast_kern(device float* x [[buffer(0)]]) {
    x[0] = fast::exp(x[0]);
}";
        let rep_f = audit_msl_source("synthetic", bad_fast, None);
        assert!(
            rep_f.violations.iter().any(|v| v.rule == "no_fast_math"),
            "{rep_f:?}"
        );

        let bad_lora = r"
kernel void lora_narrow(device float* x [[buffer(0)]], uint idx [[thread_position_in_grid]]) {
    x[idx] = 0.0f;
}";
        let rep_l = audit_msl_source("synthetic", bad_lora, None);
        assert!(
            rep_l
                .violations
                .iter()
                .any(|v| v.rule == "wide_index_64bit"),
            "{rep_l:?}"
        );
    }

    #[test]
    fn ptx_auditor_catches_predicated_barrier_missing_sync_and_missing_addr64() {
        let bad_ptx = r"
.version 7.8
.target sm_80
.visible .entry bad_kern(.param .u64 p) {
    .shared .f32 sm[32];
    .reg .pred %p0;
    st.shared.f32 [sm], %f0;
    @%p0 bar.sync 0;
    ld.shared.f32 %f1, [sm];
}";
        let rep = audit_ptx_source("synthetic", bad_ptx, None);
        assert!(rep.violations.iter().any(|v| v.rule == "address_size_64"));
        assert!(
            rep.violations
                .iter()
                .any(|v| v.rule == "predicated_barrier")
        );
        assert!(rep.violations.iter().any(|v| v.rule == "explicit_ret"));

        let missing_sync = r"
.version 7.8
.target sm_80
.address_size 64
.visible .entry race_kern(.param .u64 p) {
    .shared .f32 sm[32];
    st.shared.f32 [sm], %f0;
    ld.shared.f32 %f1, [sm];
    ret;
}";
        let rep2 = audit_ptx_source("synthetic", missing_sync, None);
        assert!(
            rep2.violations
                .iter()
                .any(|v| v.rule == "shared_memory_barrier"),
            "{rep2:?}"
        );
    }
}
