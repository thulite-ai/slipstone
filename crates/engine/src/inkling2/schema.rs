//! Structured output for the loopback server: a request's `text.format`
//! JSON schema compiled ([`CompiledSchema`]) into a bounded pushdown
//! automaton stepped a byte at a time ([`SchemaStepper`]), the
//! highest-scoring token it allows ([`select_constrained_token`]), and the
//! Inkling 2 frames around the answer ([`AnswerGuide`]): reasoning free,
//! the answer held to the schema byte for byte, then the end token.
//!
//! - Keywords: `type` (one name or a list), `properties`, `required`,
//!   `additionalProperties` (a boolean or a schema), `items`, `minItems`,
//!   `maxItems`, `minLength`, `maxLength`, `enum`, `const`, `anyOf`,
//!   `oneOf` (branches that provably never match one value), a one-entry
//!   `allOf`, local `$ref` (JSON pointers into the schema, `$defs` and
//!   `definitions` among them); annotations (`title`, `description`,
//!   `default`, `examples`, ...) are skipped. Any other keyword is refused,
//!   so nothing the schema asks is silently dropped.
//! - Refused as well: a cyclic `$ref` (a recursive schema among them),
//!   nesting past [`SCHEMA_DEPTH_MAX`], more than [`SCHEMA_NODES_MAX`]
//!   nodes and properties, an unknown type, a malformed keyword, and a
//!   schema no value satisfies.
//! - The language: strict RFC 8259 JSON (valid UTF-8 and escapes, paired
//!   surrogates, no control bytes in strings, no leading zeros, no trailing
//!   commas, no repeated keys), whitespace before the value and between its
//!   tokens, none after it. `enum` and `const` values and the keys of a
//!   closed object are spelled compactly, as `go_json` writes them.
//! - No dead ends: unsatisfiable subschemas are dropped when compiled and
//!   every state an accepted prefix reaches has a completion, so a step
//!   always has a legal byte (the end, once the value is whole).
//! - Bounded: at most [`BRANCHES_MAX`] live parses a step (identical ones
//!   merged; past the bound the first are kept, each still completable),
//!   and an open (`{}`-schema) value nests at most [`VALUE_DEPTH_MAX`]
//!   containers deep.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    reason = "counts bounded by the bytes stepped and the compiled schema's own sizes"
)]

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use slipstone_text::go_json::{self, Json};
use slipstone_text::parsers::inkling2::{
    INKLING_END, INKLING_END_SAMPLE, INKLING_MODEL, INKLING_TEXT, INKLING_THOUGHT, INKLING_TOOL,
    INKLING_TOOL_ERROR, INKLING_TOOL_TEXT,
};

/// Deepest a schema nests (subschema in subschema, through `$ref` too).
pub const SCHEMA_DEPTH_MAX: usize = 32;

/// Most nodes and properties a schema compiles to.
pub const SCHEMA_NODES_MAX: usize = 2048;

/// Most live parses kept a step.
pub const BRANCHES_MAX: usize = 64;

/// Most containers an open value nests.
pub const VALUE_DEPTH_MAX: usize = 32;

/// Steps the `oneOf` disjointness proof may take before it gives up (and
/// the schema is refused).
const DISJOINT_STEPS_MAX: usize = 1 << 16;

/// Why a schema is refused, or bytes are not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaError(pub String);

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn refuse<T>(why: impl Into<String>) -> Result<T, SchemaError> {
    Err(SchemaError(why.into()))
}

// ---- the compiled schema ----

/// No value (`false`, or a schema nothing satisfies).
const NEVER: usize = 0;
/// Any value (`true`, `{}`).
const ANY: usize = 1;
/// An open value's literals: `false`, `null`, `true`.
const ANY_LITS: usize = 2;
/// An open value's strings.
const ANY_STR: usize = 3;
/// An open value's numbers.
const ANY_NUM: usize = 4;
/// An open value's arrays.
const ANY_ARR: usize = 5;
/// An open value's objects.
const ANY_OBJ: usize = 6;

#[derive(Clone, PartialEq, Eq)]
struct Prop {
    /// The name, decoded.
    name: Vec<u8>,
    /// The name as a compact JSON string (its quotes included).
    key: Vec<u8>,
    node: usize,
    required: bool,
}

#[derive(Clone, PartialEq, Eq)]
enum Node {
    Never,
    Any,
    Union(Vec<usize>),
    /// Compact JSON texts, sorted and distinct.
    Lits(Vec<Vec<u8>>),
    Int,
    Num,
    Str {
        min: u64,
        max: u64,
    },
    Arr {
        items: usize,
        min: u64,
        max: u64,
    },
    Obj {
        props: Vec<Prop>,
        /// Other keys' schema; `None`: no other keys.
        extra: Option<usize>,
    },
}

/// A JSON schema compiled for constrained decoding.
#[derive(Clone)]
pub struct CompiledSchema {
    nodes: Vec<Node>,
    root: usize,
}

impl fmt::Debug for CompiledSchema {
    /// Counts only: the nodes hold the request's names and values.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledSchema")
            .field("nodes", &self.nodes.len())
            .finish_non_exhaustive()
    }
}

const ANNOTATIONS: [&str; 9] = [
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "$schema",
    "deprecated",
    "readOnly",
    "writeOnly",
];

const TYPES: [&str; 7] = [
    "object", "array", "string", "integer", "number", "boolean", "null",
];

/// A schema object's keywords.
#[derive(Default)]
struct Keywords<'j> {
    reference: Option<&'j Json>,
    any_of: Option<&'j Json>,
    one_of: Option<&'j Json>,
    all_of: Option<&'j Json>,
    types: Option<&'j Json>,
    values: Option<&'j Json>,
    constant: Option<&'j Json>,
    properties: Option<&'j Json>,
    required: Option<&'j Json>,
    additional: Option<&'j Json>,
    items: Option<&'j Json>,
    min_items: Option<&'j Json>,
    max_items: Option<&'j Json>,
    min_length: Option<&'j Json>,
    max_length: Option<&'j Json>,
}

impl<'j> Keywords<'j> {
    fn read(m: &'j [(String, Json)]) -> Result<Self, SchemaError> {
        let mut k = Keywords::default();
        for (i, (key, v)) in m.iter().enumerate() {
            if m.iter().take(i).any(|(j, _)| j == key) {
                return refuse(format!("a repeated keyword {key:?}"));
            }
            let slot = match key.as_str() {
                "$ref" => &mut k.reference,
                "anyOf" => &mut k.any_of,
                "oneOf" => &mut k.one_of,
                "allOf" => &mut k.all_of,
                "type" => &mut k.types,
                "enum" => &mut k.values,
                "const" => &mut k.constant,
                "properties" => &mut k.properties,
                "required" => &mut k.required,
                "additionalProperties" => &mut k.additional,
                "items" => &mut k.items,
                "minItems" => &mut k.min_items,
                "maxItems" => &mut k.max_items,
                "minLength" => &mut k.min_length,
                "maxLength" => &mut k.max_length,
                "$defs" | "definitions" => {
                    if !matches!(v, Json::Object(_)) {
                        return refuse(format!("{key}: not an object"));
                    }
                    continue;
                }
                a if ANNOTATIONS.contains(&a) => continue,
                other => return refuse(format!("the keyword {other:?} is not supported")),
            };
            *slot = Some(v);
        }
        Ok(k)
    }

    /// The assertion keywords present beside the combinators, by name.
    fn assertions(&self) -> Vec<&'static str> {
        [
            ("type", self.types),
            ("enum", self.values),
            ("const", self.constant),
            ("properties", self.properties),
            ("required", self.required),
            ("additionalProperties", self.additional),
            ("items", self.items),
            ("minItems", self.min_items),
            ("maxItems", self.max_items),
            ("minLength", self.min_length),
            ("maxLength", self.max_length),
        ]
        .into_iter()
        .filter_map(|(n, v)| v.map(|_| n))
        .collect()
    }
}

/// A count keyword: a whole number of 0 or more.
fn count(v: Option<&Json>, what: &str) -> Result<Option<u64>, SchemaError> {
    match v {
        None => Ok(None),
        Some(Json::Number(n)) => match n.parse::<u64>() {
            Ok(c) => Ok(Some(c)),
            Err(_) => refuse(format!("{what}: not a whole number of 0 or more")),
        },
        Some(_) => refuse(format!("{what}: not a number")),
    }
}

#[allow(clippy::float_cmp, reason = "an exact whole-number test")]
fn integral(n: &str) -> bool {
    !n.contains(['.', 'e', 'E'])
        || n.parse::<f64>()
            .is_ok_and(|f| f.is_finite() && f == f.trunc())
}

/// Whether `v` is of one of `types`.
fn fits(v: &Json, types: &[&str]) -> bool {
    types.iter().any(|t| match (*t, v) {
        ("null", Json::Null)
        | ("boolean", Json::Bool(_))
        | ("string", Json::String(_))
        | ("array", Json::Array(_))
        | ("object", Json::Object(_))
        | ("number", Json::Number(_)) => true,
        ("integer", Json::Number(n)) => integral(n),
        _ => false,
    })
}

/// One step of a JSON pointer's path (`~1` is `/`, `~0` is `~`).
fn unescape(token: &str) -> String {
    token.replace("~1", "/").replace("~0", "~")
}

/// Linear two-pointer disjointness check for two sorted literal lists.
fn sorted_lits_disjoint(xs: &[Vec<u8>], ys: &[Vec<u8>]) -> bool {
    let (mut i, mut j) = (0_usize, 0_usize);
    while let (Some(x), Some(y)) = (xs.get(i), ys.get(j)) {
        match x.cmp(y) {
            std::cmp::Ordering::Equal => return false,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    true
}

fn lit_kind(l: &[u8]) -> u8 {
    match l.first() {
        Some(b'n') => 1,
        Some(b't' | b'f') => 2,
        Some(b'"') => 8,
        Some(b'[') => 16,
        Some(b'{') => 32,
        _ => 4,
    }
}

struct Compiler<'j> {
    root: &'j Json,
    nodes: Vec<Node>,
    /// Cached JSON kind bitmask per compiled node, computed once at push time.
    node_kinds: Vec<u8>,
    /// Nodes and properties made.
    cost: usize,
    /// `$ref` targets compiled: `pointer -> (node id, max depth below target)`.
    done: HashMap<String, (usize, usize)>,
    /// `$ref` targets currently being compiled (cycle detection).
    active: HashSet<String>,
    /// Fast lookup tables for top-level `$defs` and `definitions` objects.
    defs: HashMap<&'j str, HashMap<&'j str, &'j Json>>,
    /// Deepest schema depth reached in the current compilation scope.
    deepest: usize,
}

impl<'j> Compiler<'j> {
    fn charge(&mut self, n: usize) -> Result<(), SchemaError> {
        self.cost = self.cost.saturating_add(n);
        if self.cost > SCHEMA_NODES_MAX {
            return refuse(format!(
                "more than {SCHEMA_NODES_MAX} schema nodes and properties"
            ));
        }
        Ok(())
    }

    fn compute_kinds(&self, n: &Node) -> u8 {
        match n {
            Node::Never => 0,
            Node::Any => 63,
            Node::Union(ids) => ids.iter().fold(0, |k, i| k | self.kinds(*i)),
            Node::Lits(ls) => ls.iter().fold(0, |k, l| k | lit_kind(l)),
            Node::Int | Node::Num => 4,
            Node::Str { .. } => 8,
            Node::Arr { .. } => 16,
            Node::Obj { .. } => 32,
        }
    }

    fn push(&mut self, n: Node) -> Result<usize, SchemaError> {
        if n == Node::Never {
            return Ok(NEVER);
        }
        self.charge(1)?;
        let kind = self.compute_kinds(&n);
        self.nodes.push(n);
        self.node_kinds.push(kind);
        Ok(self.nodes.len() - 1)
    }

    fn node(&self, id: usize) -> &Node {
        self.nodes.get(id).unwrap_or(&Node::Never)
    }

    fn union(&mut self, ids: Vec<usize>) -> Result<usize, SchemaError> {
        let mut kept: Vec<usize> = Vec::new();
        let mut seen_kept: HashSet<usize> = HashSet::new();
        let mut seen_unions: HashSet<usize> = HashSet::new();
        let mut stack: Vec<usize> = ids.into_iter().rev().collect();
        while let Some(id) = stack.pop() {
            if id == NEVER {
                continue;
            }
            if let Node::Union(children) = self.node(id) {
                if seen_unions.insert(id) {
                    for &child in children.iter().rev() {
                        stack.push(child);
                    }
                }
            } else if seen_kept.insert(id) {
                kept.push(id);
            }
        }
        match kept.as_slice() {
            [] => Ok(NEVER),
            [one] => Ok(*one),
            _ => self.push(Node::Union(kept)),
        }
    }

    fn resolve(&self, pointer: &str) -> Option<&'j Json> {
        let path = pointer.strip_prefix('#')?;
        let mut at = self.root;
        if path.is_empty() {
            return Some(at);
        }
        let mut iter = path.strip_prefix('/')?.split('/');
        if let Some(first) = iter.next() {
            let first = unescape(first);
            if let Some(table) = self.defs.get(first.as_str())
                && let Some(second) = iter.next()
            {
                let second = unescape(second);
                at = *table.get(second.as_str())?;
            } else {
                at = match at {
                    Json::Object(m) => m.iter().find(|(k, _)| *k == first).map(|(_, v)| v)?,
                    Json::Array(a) => a.get(first.parse::<usize>().ok()?)?,
                    _ => return None,
                };
            }
        }
        for token in iter {
            let token = unescape(token);
            at = match at {
                Json::Object(m) => m.iter().find(|(k, _)| *k == token).map(|(_, v)| v)?,
                Json::Array(a) => a.get(token.parse::<usize>().ok()?)?,
                _ => return None,
            };
        }
        Some(at)
    }

    fn reference(&mut self, pointer: &str, depth: usize) -> Result<usize, SchemaError> {
        self.charge(1)?;
        if let Some(&(id, rel)) = self.done.get(pointer) {
            let reached = depth + 1 + rel;
            if reached > SCHEMA_DEPTH_MAX {
                return refuse(format!("a schema nested deeper than {SCHEMA_DEPTH_MAX}"));
            }
            self.deepest = self.deepest.max(reached);
            return Ok(id);
        }
        if self.active.contains(pointer) {
            return refuse(format!("a cyclic $ref {pointer:?}"));
        }
        let Some(target) = self.resolve(pointer) else {
            return refuse(format!("$ref {pointer:?} names nothing in this schema"));
        };
        self.active.insert(pointer.to_owned());
        let saved = self.deepest;
        let start_depth = depth + 1;
        self.deepest = start_depth;
        let id = self.schema(target, start_depth);
        let sub_deepest = self.deepest;
        self.deepest = saved.max(sub_deepest);
        self.active.remove(pointer);
        let id = id?;
        self.done
            .insert(pointer.to_owned(), (id, sub_deepest - start_depth));
        Ok(id)
    }

    fn schemas(
        &mut self,
        v: &'j Json,
        what: &str,
        depth: usize,
    ) -> Result<Vec<usize>, SchemaError> {
        let Json::Array(list) = v else {
            return refuse(format!("{what}: not an array"));
        };
        if list.is_empty() {
            return refuse(format!("{what}: no schemas"));
        }
        list.iter().map(|s| self.schema(s, depth + 1)).collect()
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one arm a combinator, then the type keywords in order"
    )]
    fn schema(&mut self, s: &'j Json, depth: usize) -> Result<usize, SchemaError> {
        if depth > SCHEMA_DEPTH_MAX {
            return refuse(format!("a schema nested deeper than {SCHEMA_DEPTH_MAX}"));
        }
        self.deepest = self.deepest.max(depth);
        let m = match s {
            Json::Bool(true) => return Ok(ANY),
            Json::Bool(false) => return Ok(NEVER),
            Json::Object(m) => m,
            _ => return refuse("a schema that is neither an object nor a boolean"),
        };
        let k = Keywords::read(m)?;
        let combinators = [
            ("$ref", k.reference),
            ("anyOf", k.any_of),
            ("oneOf", k.one_of),
            ("allOf", k.all_of),
        ];
        let mut named = combinators.iter().filter(|(_, v)| v.is_some());
        if let Some((name, Some(v))) = named.next() {
            let beside = k.assertions();
            if let Some(other) = named.next().map(|(n, _)| *n).or(beside.first().copied()) {
                return refuse(format!("{name} beside {other}"));
            }
            return match *name {
                "$ref" => match v {
                    Json::String(p) => self.reference(p, depth),
                    _ => refuse("$ref: not a string"),
                },
                "allOf" => match v {
                    Json::Array(list) => match list.as_slice() {
                        [one] => self.schema(one, depth + 1),
                        _ => refuse("allOf: only one schema"),
                    },
                    _ => refuse("allOf: not an array"),
                },
                "anyOf" => {
                    let ids = self.schemas(v, "anyOf", depth)?;
                    self.union(ids)
                }
                _ => {
                    let ids = self.schemas(v, "oneOf", depth)?;
                    let mut steps = 0;
                    for (i, a) in ids.iter().enumerate() {
                        for b in ids.iter().skip(i + 1) {
                            if !self.disjoint(*a, *b, &mut steps) {
                                return refuse("oneOf branches that may match one value");
                            }
                        }
                    }
                    self.union(ids)
                }
            };
        }
        let types: Option<Vec<&str>> = match k.types {
            None => None,
            Some(Json::String(t)) => {
                if !TYPES.contains(&t.as_str()) {
                    return refuse(format!("an unknown type {t:?}"));
                }
                Some(vec![t.as_str()])
            }
            Some(Json::Array(list)) if !list.is_empty() => {
                let mut ts = Vec::with_capacity(list.len().min(TYPES.len()));
                for t in list {
                    let Json::String(t) = t else {
                        return refuse("type: a list of distinct type names");
                    };
                    if !TYPES.contains(&t.as_str()) {
                        return refuse(format!("an unknown type {t:?}"));
                    }
                    if ts.len() >= TYPES.len() || ts.contains(&t.as_str()) {
                        return refuse("type: a list of distinct type names");
                    }
                    ts.push(t.as_str());
                }
                Some(ts)
            }
            Some(_) => return refuse("type: a name or a list of names"),
        };
        if k.values.is_some() || k.constant.is_some() {
            return self.literals(&k, types.as_deref());
        }
        let types = types.unwrap_or_else(|| {
            let mut inferred = Vec::new();
            if k.properties.is_some() || k.required.is_some() || k.additional.is_some() {
                inferred.push("object");
            }
            if k.items.is_some() || k.min_items.is_some() || k.max_items.is_some() {
                inferred.push("array");
            }
            if k.min_length.is_some() || k.max_length.is_some() {
                inferred.push("string");
            }
            inferred
        });
        if types.is_empty() {
            return Ok(ANY);
        }
        let number = types.contains(&"number");
        let mut ids = Vec::new();
        for t in types {
            let id = match t {
                "null" => self.push(Node::Lits(vec![b"null".to_vec()]))?,
                "boolean" => self.push(Node::Lits(vec![b"false".to_vec(), b"true".to_vec()]))?,
                // A number schema takes the integers too.
                "integer" if number => continue,
                "integer" => self.push(Node::Int)?,
                "number" => self.push(Node::Num)?,
                "string" => {
                    let min = count(k.min_length, "minLength")?.unwrap_or(0);
                    let max = count(k.max_length, "maxLength")?.unwrap_or(u64::MAX);
                    if min > max {
                        NEVER
                    } else {
                        self.push(Node::Str { min, max })?
                    }
                }
                "array" => self.array(&k, depth)?,
                _ => self.object(&k, depth)?,
            };
            ids.push(id);
        }
        self.union(ids)
    }

    fn literals(&mut self, k: &Keywords<'j>, types: Option<&[&str]>) -> Result<usize, SchemaError> {
        if let Some(other) = k
            .assertions()
            .iter()
            .find(|n| !matches!(**n, "type" | "enum" | "const"))
        {
            return refuse(format!("enum or const beside {other}"));
        }
        let values: Vec<&Json> = match (k.values, k.constant) {
            (Some(_), Some(_)) => return refuse("enum beside const"),
            (Some(Json::Array(list)), None) if !list.is_empty() => list.iter().collect(),
            (Some(_), None) => return refuse("enum: a list of one value or more"),
            (None, Some(c)) => vec![c],
            (None, None) => Vec::new(),
        };
        // Charge each literal value against SCHEMA_NODES_MAX before serializing/sorting.
        self.charge(values.len())?;
        let mut lits: Vec<Vec<u8>> = values
            .into_iter()
            .filter(|v| types.is_none_or(|ts| fits(v, ts)))
            .map(|v| go_json::write_json(v).into_bytes())
            .collect();
        lits.sort();
        lits.dedup();
        if lits.is_empty() {
            return Ok(NEVER);
        }
        self.push(Node::Lits(lits))
    }

    fn array(&mut self, k: &Keywords<'j>, depth: usize) -> Result<usize, SchemaError> {
        let items = match k.items {
            None => ANY,
            Some(Json::Array(_)) => return refuse("items: a list (prefixItems) is not supported"),
            Some(s) => self.schema(s, depth + 1)?,
        };
        let min = count(k.min_items, "minItems")?.unwrap_or(0);
        let mut max = count(k.max_items, "maxItems")?.unwrap_or(u64::MAX);
        if items == NEVER {
            max = 0;
        }
        if min > max {
            return Ok(NEVER);
        }
        self.push(Node::Arr { items, min, max })
    }

    fn object(&mut self, k: &Keywords<'j>, depth: usize) -> Result<usize, SchemaError> {
        let mut props: Vec<Prop> = Vec::new();
        match k.properties {
            None => {}
            Some(Json::Object(m)) => {
                let mut seen_props: HashSet<&str> =
                    HashSet::with_capacity(m.len().min(SCHEMA_NODES_MAX));
                for (name, s) in m {
                    if !seen_props.insert(name.as_str()) {
                        return refuse(format!("properties: a repeated {name:?}"));
                    }
                    self.charge(1)?;
                    let node = self.schema(s, depth + 1)?;
                    props.push(Prop {
                        name: name.as_bytes().to_vec(),
                        key: go_json::quote(name, false).into_bytes(),
                        node,
                        required: false,
                    });
                }
            }
            Some(_) => return refuse("properties: not an object"),
        }
        let extra = match k.additional {
            None | Some(Json::Bool(true)) => Some(ANY),
            Some(Json::Bool(false)) => None,
            Some(s @ Json::Object(_)) => Some(self.schema(s, depth + 1)?).filter(|id| *id != NEVER),
            Some(_) => return refuse("additionalProperties: a boolean or a schema"),
        };
        match k.required {
            None => {}
            Some(Json::Array(list)) => {
                let mut named = BTreeSet::new();
                for r in list {
                    let Json::String(r) = r else {
                        return refuse("required: a list of names");
                    };
                    // A set, not a scan: the list is checked before any
                    // of it is charged.
                    if !named.insert(r.as_str()) {
                        return refuse(format!("required: a repeated {r:?}"));
                    }
                    if let Some(p) = props.iter_mut().find(|p| p.name == r.as_bytes()) {
                        p.required = true;
                    } else if let Some(x) = extra {
                        self.charge(1)?;
                        props.push(Prop {
                            name: r.as_bytes().to_vec(),
                            key: go_json::quote(r, false).into_bytes(),
                            node: x,
                            required: true,
                        });
                    } else {
                        // Required, yet no key may name it.
                        return Ok(NEVER);
                    }
                }
            }
            Some(_) => return refuse("required: not an array"),
        }
        if props.iter().any(|p| p.required && p.node == NEVER) {
            return Ok(NEVER);
        }
        self.push(Node::Obj { props, extra })
    }

    /// The JSON kinds `id` may produce: null, boolean, number, string,
    /// array, object (one bit each), cached at node push time.
    fn kinds(&self, id: usize) -> u8 {
        self.node_kinds.get(id).copied().unwrap_or(0)
    }

    /// Whether no value matches both `a` and `b` (false when unproven).
    fn disjoint(&self, a: usize, b: usize, steps: &mut usize) -> bool {
        *steps += 1;
        if *steps > DISJOINT_STEPS_MAX {
            return false;
        }
        if a == NEVER || b == NEVER {
            return true;
        }
        if a == b {
            return false;
        }
        match (self.node(a), self.node(b)) {
            (Node::Union(xs), _) => xs.iter().all(|x| self.disjoint(*x, b, steps)),
            (_, Node::Union(ys)) => ys.iter().all(|y| self.disjoint(a, *y, steps)),
            (Node::Lits(xs), Node::Lits(ys)) => {
                // Numbers, arrays and objects are compared by text only: unproven.
                sorted_lits_disjoint(xs, ys) && (self.kinds(a) & self.kinds(b) & (4 | 16 | 32)) == 0
            }
            (Node::Obj { props: px, .. }, Node::Obj { props: py, .. }) => px.iter().any(|p| {
                p.required
                    && py.iter().any(|q| {
                        q.required && q.name == p.name && self.disjoint(p.node, q.node, steps)
                    })
            }),
            _ => (self.kinds(a) & self.kinds(b)) == 0,
        }
    }
}

impl CompiledSchema {
    /// Compile `schema` (a `text.format` `json_schema`'s `schema`).
    ///
    /// # Errors
    ///
    /// The reason it is refused: a keyword outside the supported set, a
    /// malformed one, a cyclic or dangling `$ref`, a bound passed, or no
    /// value satisfying it.
    pub fn compile(schema: &Json) -> Result<Self, SchemaError> {
        let mut defs: HashMap<&str, HashMap<&str, &Json>> = HashMap::new();
        if let Json::Object(top) = schema {
            for (k, v) in top {
                if (k == "$defs" || k == "definitions")
                    && let Json::Object(entries) = v
                {
                    let mut map = HashMap::with_capacity(entries.len());
                    for (dk, dv) in entries {
                        map.entry(dk.as_str()).or_insert(dv);
                    }
                    defs.entry(k.as_str()).or_insert(map);
                }
            }
        }
        let mut c = Compiler {
            root: schema,
            nodes: vec![
                Node::Never,
                Node::Any,
                Node::Lits(vec![b"false".to_vec(), b"null".to_vec(), b"true".to_vec()]),
                Node::Str {
                    min: 0,
                    max: u64::MAX,
                },
                Node::Num,
                Node::Arr {
                    items: ANY,
                    min: 0,
                    max: u64::MAX,
                },
                Node::Obj {
                    props: Vec::new(),
                    extra: Some(ANY),
                },
            ],
            node_kinds: vec![0, 63, 1 | 2, 8, 4, 16, 32],
            cost: 0,
            done: HashMap::new(),
            active: HashSet::new(),
            defs,
            deepest: 0,
        };
        let root = c.reference("#", 0)?;
        if root == NEVER {
            return refuse("no value satisfies the schema");
        }
        Ok(CompiledSchema {
            nodes: c.nodes,
            root,
        })
    }

    /// Nodes compiled (the seven fixed ones included).
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }

    fn node(&self, id: usize) -> &Node {
        self.nodes.get(id).unwrap_or(&Node::Never)
    }

    fn lits(&self, id: usize) -> &[Vec<u8>] {
        match self.node(id) {
            Node::Lits(l) => l,
            _ => &[],
        }
    }

    fn props(&self, id: usize) -> (&[Prop], Option<usize>) {
        match self.node(id) {
            Node::Obj { props, extra } => (props, *extra),
            _ => (&[], None),
        }
    }
}

// ---- the stepper ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ScanSt {
    #[default]
    Plain,
    /// Continuation bytes still owed, and the next one's range.
    Utf8 {
        left: u8,
        lo: u8,
        hi: u8,
    },
    Esc,
    /// `\u` digits read and their value.
    Hex {
        n: u8,
        acc: u32,
    },
    /// A high surrogate read: the low half's `\` next.
    Back {
        hi: u32,
    },
    /// Its `u` next.
    LowU {
        hi: u32,
    },
    /// The low half's digits.
    Low {
        hi: u32,
        n: u8,
        acc: u32,
    },
}

/// A JSON string's body being read: characters (code points) so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Scan {
    count: u64,
    st: ScanSt,
}

enum Scanned {
    More,
    Close,
    Bad,
}

fn put(out: &mut Option<&mut Vec<u8>>, bytes: &[u8]) {
    if let Some(o) = out {
        o.extend_from_slice(bytes);
    }
}

fn put_char(out: &mut Option<&mut Vec<u8>>, c: u32) {
    if let Some(c) = char::from_u32(c) {
        let mut buf = [0; 4];
        put(out, c.encode_utf8(&mut buf).as_bytes());
    }
}

impl Scan {
    /// Take `b` in a string of `min` to `max` characters, its decoded bytes
    /// added to `out`.
    #[allow(
        clippy::too_many_lines,
        reason = "one arm a string state: UTF-8 leads, escapes and surrogate halves"
    )]
    fn step(&mut self, b: u8, (min, max): (u64, u64), mut out: Option<&mut Vec<u8>>) -> Scanned {
        let hex = |b: u8| char::from(b).to_digit(16);
        match self.st {
            ScanSt::Plain => {
                if b == b'"' {
                    return if self.count >= min {
                        Scanned::Close
                    } else {
                        Scanned::Bad
                    };
                }
                let next = match b {
                    b'\\' => ScanSt::Esc,
                    0x20..=0x7f => ScanSt::Plain,
                    0xc2..=0xdf => ScanSt::Utf8 {
                        left: 1,
                        lo: 0x80,
                        hi: 0xbf,
                    },
                    0xe0 => ScanSt::Utf8 {
                        left: 2,
                        lo: 0xa0,
                        hi: 0xbf,
                    },
                    0xe1..=0xec | 0xee | 0xef => ScanSt::Utf8 {
                        left: 2,
                        lo: 0x80,
                        hi: 0xbf,
                    },
                    0xed => ScanSt::Utf8 {
                        left: 2,
                        lo: 0x80,
                        hi: 0x9f,
                    },
                    0xf0 => ScanSt::Utf8 {
                        left: 3,
                        lo: 0x90,
                        hi: 0xbf,
                    },
                    0xf1..=0xf3 => ScanSt::Utf8 {
                        left: 3,
                        lo: 0x80,
                        hi: 0xbf,
                    },
                    0xf4 => ScanSt::Utf8 {
                        left: 3,
                        lo: 0x80,
                        hi: 0x8f,
                    },
                    _ => return Scanned::Bad,
                };
                if self.count >= max {
                    return Scanned::Bad;
                }
                self.count += 1;
                if b != b'\\' {
                    put(&mut out, &[b]);
                }
                self.st = next;
            }
            ScanSt::Utf8 { left, lo, hi } => {
                if !(lo..=hi).contains(&b) {
                    return Scanned::Bad;
                }
                put(&mut out, &[b]);
                self.st = if left <= 1 {
                    ScanSt::Plain
                } else {
                    ScanSt::Utf8 {
                        left: left - 1,
                        lo: 0x80,
                        hi: 0xbf,
                    }
                };
            }
            ScanSt::Esc => {
                let c = match b {
                    b'"' | b'\\' | b'/' => b,
                    b'b' => 0x08,
                    b'f' => 0x0c,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'u' => {
                        self.st = ScanSt::Hex { n: 0, acc: 0 };
                        return Scanned::More;
                    }
                    _ => return Scanned::Bad,
                };
                put(&mut out, &[c]);
                self.st = ScanSt::Plain;
            }
            ScanSt::Hex { n, acc } => {
                let Some(d) = hex(b) else {
                    return Scanned::Bad;
                };
                let (n, acc) = (n + 1, acc * 16 + d);
                if n == 2 && (0xdc..=0xdf).contains(&acc) {
                    // A low half with no high half before it.
                    return Scanned::Bad;
                }
                self.st = if n < 4 {
                    ScanSt::Hex { n, acc }
                } else if (0xd800..=0xdbff).contains(&acc) {
                    ScanSt::Back { hi: acc }
                } else {
                    put_char(&mut out, acc);
                    ScanSt::Plain
                };
            }
            ScanSt::Back { hi } => {
                if b != b'\\' {
                    return Scanned::Bad;
                }
                self.st = ScanSt::LowU { hi };
            }
            ScanSt::LowU { hi } => {
                if b != b'u' {
                    return Scanned::Bad;
                }
                self.st = ScanSt::Low { hi, n: 0, acc: 0 };
            }
            ScanSt::Low { hi, n, acc } => {
                let Some(d) = hex(b) else {
                    return Scanned::Bad;
                };
                let (n, acc) = (n + 1, acc * 16 + d);
                if (n == 1 && acc != 0xd) || (n == 2 && !(0xdc..=0xdf).contains(&acc)) {
                    return Scanned::Bad;
                }
                self.st = if n < 4 {
                    ScanSt::Low { hi, n, acc }
                } else {
                    put_char(&mut out, 0x1_0000 + ((hi - 0xd800) << 10) + (acc - 0xdc00));
                    ScanSt::Plain
                };
            }
        }
        Scanned::More
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumSt {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    Exp,
}

const fn num_first(b: u8) -> Option<NumSt> {
    match b {
        b'-' => Some(NumSt::Minus),
        b'0' => Some(NumSt::Zero),
        b'1'..=b'9' => Some(NumSt::Int),
        _ => None,
    }
}

const fn num_next(st: NumSt, int: bool, b: u8) -> Option<NumSt> {
    match (st, b) {
        (NumSt::Minus, b'0') => Some(NumSt::Zero),
        (NumSt::Minus | NumSt::Int, b'1'..=b'9') | (NumSt::Int, b'0') => Some(NumSt::Int),
        (NumSt::Zero | NumSt::Int, b'.') if !int => Some(NumSt::Dot),
        (NumSt::Zero | NumSt::Int | NumSt::Frac, b'e' | b'E') if !int => Some(NumSt::E),
        (NumSt::Dot | NumSt::Frac, b'0'..=b'9') => Some(NumSt::Frac),
        (NumSt::E, b'+' | b'-') => Some(NumSt::ESign),
        (NumSt::E | NumSt::ESign | NumSt::Exp, b'0'..=b'9') => Some(NumSt::Exp),
        _ => None,
    }
}

const fn num_whole(st: NumSt) -> bool {
    matches!(st, NumSt::Zero | NumSt::Int | NumSt::Frac | NumSt::Exp)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrSt {
    Open,
    Item,
    After,
    Comma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjSt {
    Open,
    Key,
    /// The key read (a property's index, or another key): `:` next.
    Colon(Option<usize>),
    /// After the `:`, before the value.
    Before(Option<usize>),
    Value,
    After,
    Comma,
}

/// One level of a parse.
#[derive(Clone, PartialEq, Eq)]
enum Frame {
    Top {
        done: bool,
    },
    /// Literals `lo..hi` of `node` share the `pos` bytes read.
    Lit {
        node: usize,
        lo: usize,
        hi: usize,
        pos: usize,
    },
    Num {
        int: bool,
        st: NumSt,
    },
    Str {
        min: u64,
        max: u64,
        scan: Scan,
    },
    Arr {
        node: usize,
        count: u64,
        st: ArrSt,
    },
    Obj {
        node: usize,
        /// The properties given, a bit each.
        seen: Vec<u64>,
        /// The other keys given, decoded.
        others: Vec<Vec<u8>>,
        st: ObjSt,
    },
    /// A closed object's key: the bytes typed (its quote first).
    Key {
        typed: Vec<u8>,
    },
    /// An open object's key, decoded as it comes.
    OpenKey {
        scan: Scan,
        name: Vec<u8>,
    },
}

fn bit(seen: &[u64], i: usize) -> bool {
    seen.get(i >> 6).is_some_and(|w| w & (1 << (i & 63)) != 0)
}

fn set_bit(seen: &mut [u64], i: usize) {
    if let Some(w) = seen.get_mut(i >> 6) {
        *w |= 1 << (i & 63);
    }
}

/// The literals of `lits[lo..hi]` (sharing their first `pos` bytes) whose
/// next byte is `b`.
fn narrow(lits: &[Vec<u8>], (lo, hi): (usize, usize), pos: usize, b: u8) -> (usize, usize) {
    let s = lits.get(lo..hi).unwrap_or_default();
    let next = |l: &Vec<u8>| l.get(pos).copied();
    let a = s.partition_point(|l| next(l) < Some(b));
    let z = s.partition_point(|l| next(l) <= Some(b));
    (lo + a, lo + z)
}

const fn white(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

type Thread = Vec<Frame>;

impl CompiledSchema {
    /// The parent's step once its child value is whole.
    fn done(t: &mut Thread) {
        match t.last_mut() {
            Some(Frame::Top { done }) => *done = true,
            Some(Frame::Arr { count, st, .. }) => {
                *count += 1;
                *st = ArrSt::After;
            }
            Some(Frame::Obj { st, .. }) => *st = ObjSt::After,
            _ => {}
        }
    }

    fn all_required(&self, node: usize, seen: &[u64]) -> bool {
        let (props, _) = self.props(node);
        props
            .iter()
            .enumerate()
            .all(|(i, p)| !p.required || bit(seen, i))
    }

    /// Whether a property is left to give.
    fn key_left(&self, node: usize, seen: &[u64]) -> bool {
        let (props, extra) = self.props(node);
        extra.is_some()
            || props
                .iter()
                .enumerate()
                .any(|(i, p)| p.node != NEVER && !bit(seen, i))
    }

    /// Record a live parse, bounded to [`BRANCHES_MAX`] distinct parses.
    fn push_thread(out: &mut Vec<Thread>, t: Thread) {
        if out.len() < BRANCHES_MAX && !out.contains(&t) {
            out.push(t);
        }
    }

    /// A value of `node` begun by the non-space byte `b` on `t`.
    fn start(&self, mut t: Thread, node: usize, b: u8, out: &mut Vec<Thread>) {
        if out.len() >= BRANCHES_MAX {
            return;
        }
        match self.node(node) {
            Node::Never => {}
            Node::Any => {
                let next = match b {
                    // Each open container is one frame over the top's.
                    b'{' | b'[' if t.len() > VALUE_DEPTH_MAX => return,
                    b'{' => ANY_OBJ,
                    b'[' => ANY_ARR,
                    b'"' => ANY_STR,
                    b'-' | b'0'..=b'9' => ANY_NUM,
                    b't' | b'f' | b'n' => ANY_LITS,
                    _ => return,
                };
                self.start(t, next, b, out);
            }
            Node::Union(ids) => {
                for id in ids {
                    if out.len() >= BRANCHES_MAX {
                        break;
                    }
                    self.start(t.clone(), *id, b, out);
                }
            }
            Node::Lits(lits) => {
                let (lo, hi) = narrow(lits, (0, lits.len()), 0, b);
                if lo < hi {
                    t.push(Frame::Lit {
                        node,
                        lo,
                        hi,
                        pos: 1,
                    });
                    Self::push_thread(out, t);
                }
            }
            Node::Int | Node::Num => {
                if let Some(st) = num_first(b) {
                    t.push(Frame::Num {
                        int: matches!(self.node(node), Node::Int),
                        st,
                    });
                    Self::push_thread(out, t);
                }
            }
            Node::Str { min, max } => {
                if b == b'"' {
                    t.push(Frame::Str {
                        min: *min,
                        max: *max,
                        scan: Scan::default(),
                    });
                    Self::push_thread(out, t);
                }
            }
            Node::Arr { .. } => {
                if b == b'[' && t.len() <= VALUE_DEPTH_MAX {
                    t.push(Frame::Arr {
                        node,
                        count: 0,
                        st: ArrSt::Open,
                    });
                    Self::push_thread(out, t);
                }
            }
            Node::Obj { props, .. } => {
                if b == b'{' && t.len() <= VALUE_DEPTH_MAX {
                    t.push(Frame::Obj {
                        node,
                        seen: vec![0; props.len().div_ceil(64)],
                        others: Vec::new(),
                        st: ObjSt::Open,
                    });
                    Self::push_thread(out, t);
                }
            }
        }
    }

    /// Every parse `t` becomes on `b`, added to `out`.
    #[allow(
        clippy::too_many_lines,
        reason = "one arm a frame kind, each with its states"
    )]
    fn step(&self, mut t: Thread, b: u8, out: &mut Vec<Thread>) {
        if out.len() >= BRANCHES_MAX {
            return;
        }
        let Some(top) = t.pop() else {
            return;
        };
        match top {
            Frame::Top { done: true } => {}
            Frame::Top { done: false } => {
                t.push(top);
                if white(b) {
                    Self::push_thread(out, t);
                } else {
                    self.start(t, self.root, b, out);
                }
            }
            Frame::Lit { node, lo, hi, pos } => {
                let lits = self.lits(node);
                if lits.get(lo).is_some_and(|l| l.len() == pos) {
                    // Whole: the byte may be the parent's.
                    let mut parent = t.clone();
                    Self::done(&mut parent);
                    self.step(parent, b, out);
                }
                let (lo, hi) = narrow(lits, (lo, hi), pos, b);
                if lo < hi {
                    t.push(Frame::Lit {
                        node,
                        lo,
                        hi,
                        pos: pos + 1,
                    });
                    Self::push_thread(out, t);
                }
            }
            Frame::Num { int, st } => {
                if num_whole(st) {
                    let mut parent = t.clone();
                    Self::done(&mut parent);
                    self.step(parent, b, out);
                }
                if let Some(st) = num_next(st, int, b) {
                    t.push(Frame::Num { int, st });
                    Self::push_thread(out, t);
                }
            }
            Frame::Str { min, max, mut scan } => match scan.step(b, (min, max), None) {
                Scanned::More => {
                    t.push(Frame::Str { min, max, scan });
                    Self::push_thread(out, t);
                }
                Scanned::Close => {
                    Self::done(&mut t);
                    Self::push_thread(out, t);
                }
                Scanned::Bad => {}
            },
            Frame::Key { mut typed } => {
                typed.push(b);
                let Some(Frame::Obj { node, seen, st, .. }) = t.last_mut() else {
                    return;
                };
                let (props, _) = self.props(*node);
                let mut exact = None;
                let mut open = false;
                for (i, p) in props.iter().enumerate() {
                    if p.node != NEVER && !bit(seen, i) && p.key.starts_with(&typed) {
                        open = true;
                        if p.key.len() == typed.len() {
                            exact = Some(i);
                        }
                    }
                }
                if let Some(i) = exact {
                    *st = ObjSt::Colon(Some(i));
                    Self::push_thread(out, t);
                } else if open {
                    t.push(Frame::Key { typed });
                    Self::push_thread(out, t);
                }
            }
            Frame::OpenKey { mut scan, mut name } => {
                match scan.step(b, (0, u64::MAX), Some(&mut name)) {
                    Scanned::More => {
                        t.push(Frame::OpenKey { scan, name });
                        Self::push_thread(out, t);
                    }
                    Scanned::Close => {
                        let Some(Frame::Obj {
                            node,
                            seen,
                            others,
                            st,
                        }) = t.last_mut()
                        else {
                            return;
                        };
                        let (props, _) = self.props(*node);
                        if let Some(i) = props.iter().position(|p| p.name == name) {
                            if props.get(i).is_none_or(|p| p.node == NEVER) || bit(seen, i) {
                                return;
                            }
                            *st = ObjSt::Colon(Some(i));
                        } else {
                            if others.contains(&name) {
                                return;
                            }
                            others.push(name);
                            *st = ObjSt::Colon(None);
                        }
                        Self::push_thread(out, t);
                    }
                    Scanned::Bad => {}
                }
            }
            Frame::Arr { node, count, st } => {
                let (items, min, max) = match self.node(node) {
                    Node::Arr { items, min, max } => (*items, *min, *max),
                    _ => return,
                };
                let again = |t: &mut Thread, st| t.push(Frame::Arr { node, count, st });
                match st {
                    _ if white(b) && st != ArrSt::Item => {
                        again(&mut t, st);
                        Self::push_thread(out, t);
                    }
                    ArrSt::Open | ArrSt::Comma => {
                        if st == ArrSt::Open && b == b']' {
                            if count >= min {
                                Self::done(&mut t);
                                Self::push_thread(out, t);
                            }
                        } else if count < max {
                            again(&mut t, ArrSt::Item);
                            self.start(t, items, b, out);
                        }
                    }
                    ArrSt::After => {
                        if b == b',' && count < max {
                            again(&mut t, ArrSt::Comma);
                            Self::push_thread(out, t);
                        } else if b == b']' && count >= min {
                            Self::done(&mut t);
                            Self::push_thread(out, t);
                        }
                    }
                    ArrSt::Item => {}
                }
            }
            Frame::Obj {
                node,
                mut seen,
                others,
                st,
            } => {
                let (props, extra) = self.props(node);
                match st {
                    _ if white(b) && !matches!(st, ObjSt::Key | ObjSt::Value) => {
                        t.push(Frame::Obj {
                            node,
                            seen,
                            others,
                            st,
                        });
                        Self::push_thread(out, t);
                    }
                    ObjSt::Open | ObjSt::Comma => {
                        if b == b'"' && self.key_left(node, &seen) {
                            let key = if extra.is_some() {
                                Frame::OpenKey {
                                    scan: Scan::default(),
                                    name: Vec::new(),
                                }
                            } else {
                                Frame::Key { typed: vec![b'"'] }
                            };
                            t.push(Frame::Obj {
                                node,
                                seen,
                                others,
                                st: ObjSt::Key,
                            });
                            t.push(key);
                            Self::push_thread(out, t);
                        } else if b == b'}' && st == ObjSt::Open && self.all_required(node, &seen) {
                            Self::done(&mut t);
                            Self::push_thread(out, t);
                        }
                    }
                    ObjSt::Colon(p) => {
                        if b == b':' {
                            t.push(Frame::Obj {
                                node,
                                seen,
                                others,
                                st: ObjSt::Before(p),
                            });
                            Self::push_thread(out, t);
                        }
                    }
                    ObjSt::Before(p) => {
                        let child = match p {
                            Some(i) => {
                                set_bit(&mut seen, i);
                                props.get(i).map_or(NEVER, |p| p.node)
                            }
                            None => extra.unwrap_or(NEVER),
                        };
                        t.push(Frame::Obj {
                            node,
                            seen,
                            others,
                            st: ObjSt::Value,
                        });
                        self.start(t, child, b, out);
                    }
                    ObjSt::After => {
                        if b == b',' && self.key_left(node, &seen) {
                            t.push(Frame::Obj {
                                node,
                                seen,
                                others,
                                st: ObjSt::Comma,
                            });
                            Self::push_thread(out, t);
                        } else if b == b'}' && self.all_required(node, &seen) {
                            Self::done(&mut t);
                            Self::push_thread(out, t);
                        }
                    }
                    ObjSt::Key | ObjSt::Value => {}
                }
            }
        }
    }

    /// Whether `t` is a whole value (a number or literal at the top level
    /// ends with the text).
    fn ends(&self, t: &[Frame]) -> bool {
        match t {
            [Frame::Top { done }] => *done,
            [Frame::Top { done: false }, Frame::Num { st, .. }] => num_whole(*st),
            [Frame::Top { done: false }, Frame::Lit { node, lo, pos, .. }] => {
                self.lits(*node).get(*lo).is_some_and(|l| l.len() == *pos)
            }
            _ => false,
        }
    }
}

/// What a constrained step asks of its grammar.
pub trait Constraint {
    /// Whether appending `bytes` keeps the text a prefix of at least one
    /// whole value (exactly: no prefix it takes is a dead end).
    fn can_advance_bytes(&self, bytes: &[u8]) -> bool;

    /// Whether the text is whole (the end token is allowed now).
    fn is_complete(&self) -> bool;
}

/// A schema's incremental parse: the live parses of the bytes taken.
#[derive(Clone)]
pub struct SchemaStepper {
    schema: Arc<CompiledSchema>,
    threads: Vec<Thread>,
}

impl fmt::Debug for SchemaStepper {
    /// Counts only: the parses hold the model's text.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SchemaStepper")
            .field("threads", &self.threads.len())
            .finish_non_exhaustive()
    }
}

impl SchemaStepper {
    /// A parse of `schema` before any byte.
    #[must_use]
    pub fn new(schema: Arc<CompiledSchema>) -> Self {
        SchemaStepper {
            schema,
            threads: vec![vec![Frame::Top { done: false }]],
        }
    }

    fn run(&self, bytes: &[u8]) -> Option<Vec<Thread>> {
        let mut cur = self.threads.clone();
        for &b in bytes {
            let mut next = Vec::with_capacity(BRANCHES_MAX);
            for t in cur {
                if next.len() >= BRANCHES_MAX {
                    break;
                }
                self.schema.step(t, b, &mut next);
            }
            if next.is_empty() {
                return None;
            }
            cur = next;
        }
        Some(cur)
    }

    /// Take `bytes`.
    ///
    /// # Errors
    ///
    /// When the schema does not allow them (nothing is taken).
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), SchemaError> {
        match self.run(bytes) {
            Some(t) => {
                self.threads = t;
                Ok(())
            }
            None => refuse("bytes the schema does not allow"),
        }
    }

    /// Live parses.
    #[must_use]
    pub fn branches(&self) -> usize {
        self.threads.len()
    }
}

impl Constraint for SchemaStepper {
    fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        self.run(bytes).is_some()
    }

    fn is_complete(&self) -> bool {
        self.threads.iter().any(|t| self.schema.ends(t))
    }
}

/// The highest-scoring token `c` allows from `logits` (`vocab_pieces[t]`
/// token `t`'s bytes; `is_eos` the end tokens, allowed only once `c` is
/// complete; a token without bytes is never taken otherwise). The argmax
/// is checked first, so a step the schema does not bend costs one check;
/// else the finite logits are taken in falling order (ties by the lower
/// id), in widening slices, and the rest last. `None` when nothing is
/// allowed.
pub fn select_constrained_token<C: Constraint + ?Sized>(
    c: &C,
    logits: &[f32],
    vocab_pieces: &[Vec<u8>],
    is_eos: impl Fn(u32) -> bool,
) -> Option<u32> {
    let legal = |t: usize| -> bool {
        let Ok(id) = u32::try_from(t) else {
            return false;
        };
        if is_eos(id) {
            return c.is_complete();
        }
        vocab_pieces
            .get(t)
            .is_some_and(|p| !p.is_empty() && c.can_advance_bytes(p))
    };
    let first = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let best = logits
        .iter()
        .enumerate()
        .filter(|(_, l)| l.is_finite())
        .map(|(i, l)| (i, *l))
        .min_by(first);
    if let Some((i, _)) = best
        && legal(i)
    {
        return u32::try_from(i).ok();
    }
    let mut rest: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(i, l)| l.is_finite() && Some(*i) != best.map(|b| b.0))
        .map(|(i, l)| (i, *l))
        .collect();
    let mut slice = rest.as_mut_slice();
    let mut k = 64_usize;
    while !slice.is_empty() {
        let n = k.min(slice.len());
        if n < slice.len() {
            slice.select_nth_unstable_by(n - 1, first);
        }
        let (head, tail) = core::mem::take(&mut slice).split_at_mut(n);
        head.sort_unstable_by(first);
        if let Some((i, _)) = head.iter().find(|(i, _)| legal(*i)) {
            return u32::try_from(*i).ok();
        }
        slice = tail;
        k = k.saturating_mul(4);
    }
    (0..logits.len())
        .filter(|i| logits.get(*i).is_some_and(|l| !l.is_finite()))
        .find(|i| legal(*i))
        .and_then(|i| u32::try_from(i).ok())
}

// ---- the Inkling 2 frames ----

/// Every Inkling 2 frame marker.
const MARKERS: [&str; 8] = [
    INKLING_MODEL,
    INKLING_TEXT,
    INKLING_THOUGHT,
    INKLING_TOOL,
    INKLING_TOOL_TEXT,
    INKLING_TOOL_ERROR,
    INKLING_END,
    INKLING_END_SAMPLE,
];

#[derive(Clone)]
enum Then {
    Thought,
    Answer,
    Tool(Arc<CompiledSchema>),
}

#[derive(Clone)]
struct Opener {
    bytes: Vec<u8>,
    then: Then,
}

#[derive(Clone)]
enum Phase {
    /// At a message boundary: an opener's bytes so far (after a thought
    /// when `thought`).
    Open { thought: bool, typed: Vec<u8> },
    /// In a thought: the last bytes that may begin a marker.
    Thinking { tail: Vec<u8> },
    /// The answer, held to the schema.
    Answer(SchemaStepper),
    /// A tool call's `{"name","args"}` object.
    Tool(SchemaStepper),
    /// The call's end marker: its bytes typed.
    Closing(usize),
    /// The call ended.
    Done,
}

/// The Inkling 2 output around a structured answer, as Ollama's
/// structured-output frames lay it out: an optional thought
/// (`<|message_model|><|content_thinking|>` ... `<|end_message|>`, free but
/// for other markers, none when the effort is `none`), then the answer
/// frame (`<|message_model|><|content_text|>`) holding one value of the
/// schema followed by the end token, or (with tools) a call frame
/// (`<|message_model|>NAME<|content_invoke_tool_json|>`) holding
/// `{"name":NAME,"args":{...}}` and `<|end_message|>`.
#[derive(Clone)]
pub struct AnswerGuide {
    phase: Phase,
    answer: Arc<CompiledSchema>,
    openers: Arc<Vec<Opener>>,
    suppress: bool,
}

impl fmt::Debug for AnswerGuide {
    /// The phase's name only.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phase = match &self.phase {
            Phase::Open { .. } => "open",
            Phase::Thinking { .. } => "thinking",
            Phase::Answer(_) => "answer",
            Phase::Tool(_) => "tool",
            Phase::Closing(_) => "closing",
            Phase::Done => "done",
        };
        f.debug_struct("AnswerGuide")
            .field("phase", &phase)
            .finish_non_exhaustive()
    }
}

impl AnswerGuide {
    /// The guide for an answer of `schema` after `prompt` (the rendered
    /// turn: its last frame sets where the output starts, as the parser's
    /// structured frames do), with `tools`' calls allowed and no thought
    /// when `suppress` (the effort `none`).
    ///
    /// # Errors
    ///
    /// When a tool's call schema does not compile (a name `parse_turn`
    /// refuses).
    pub fn new(
        schema: &Arc<CompiledSchema>,
        tools: &[String],
        suppress: bool,
        prompt: &str,
    ) -> Result<Self, SchemaError> {
        let mut openers = vec![
            Opener {
                bytes: format!("{INKLING_MODEL}{INKLING_THOUGHT}").into_bytes(),
                then: Then::Thought,
            },
            Opener {
                bytes: format!("{INKLING_MODEL}{INKLING_TEXT}").into_bytes(),
                then: Then::Answer,
            },
        ];
        for name in tools {
            let q = go_json::quote(name, false);
            let call = go_json::parse(&format!(
                "{{\"type\":\"object\",\"properties\":{{\"name\":{{\"const\":{q}}},\"args\":{{\"type\":\"object\"}}}},\"required\":[\"name\",\"args\"],\"additionalProperties\":false}}"
            ))
            .map_err(|e| SchemaError(e.0))?;
            openers.push(Opener {
                bytes: format!("{INKLING_MODEL}{name}{INKLING_TOOL}").into_bytes(),
                then: Then::Tool(Arc::new(CompiledSchema::compile(&call)?)),
            });
        }
        let prompt = prompt.trim_end_matches([' ', '\t', '\r', '\n']);
        let phase = if prompt.ends_with(&format!("{INKLING_MODEL}{INKLING_THOUGHT}")) {
            Phase::Thinking { tail: Vec::new() }
        } else if prompt.ends_with(INKLING_END) || prompt.ends_with(INKLING_END_SAMPLE) {
            Phase::Open {
                thought: false,
                typed: Vec::new(),
            }
        } else {
            // Inside the answer frame, or an unframed prompt: the value now.
            Phase::Answer(SchemaStepper::new(Arc::clone(schema)))
        };
        Ok(AnswerGuide {
            phase,
            answer: Arc::clone(schema),
            openers: Arc::new(openers),
            suppress,
        })
    }

    /// Whether the answer frame has begun (or the call's).
    #[must_use]
    pub const fn answering(&self) -> bool {
        !matches!(self.phase, Phase::Open { .. } | Phase::Thinking { .. })
    }

    fn feed_byte(&mut self, b: u8) -> bool {
        match &mut self.phase {
            Phase::Open { thought, typed } => {
                typed.push(b);
                let mut hit = None;
                let mut open = false;
                for o in self.openers.iter() {
                    if matches!(o.then, Then::Thought) && (*thought || self.suppress) {
                        continue;
                    }
                    if o.bytes.starts_with(typed) {
                        open = true;
                        if o.bytes.len() == typed.len() {
                            hit = Some(o.then.clone());
                        }
                    }
                }
                match hit {
                    Some(Then::Thought) => self.phase = Phase::Thinking { tail: Vec::new() },
                    Some(Then::Answer) => {
                        self.phase = Phase::Answer(SchemaStepper::new(Arc::clone(&self.answer)));
                    }
                    Some(Then::Tool(s)) => self.phase = Phase::Tool(SchemaStepper::new(s)),
                    None => return open,
                }
                true
            }
            Phase::Thinking { tail } => {
                tail.push(b);
                while !tail.is_empty() && !MARKERS.iter().any(|m| m.as_bytes().starts_with(tail)) {
                    tail.remove(0);
                }
                match MARKERS.iter().find(|m| m.as_bytes() == tail.as_slice()) {
                    None => true,
                    Some(&m) if m == INKLING_END => {
                        self.phase = Phase::Open {
                            thought: true,
                            typed: Vec::new(),
                        };
                        true
                    }
                    // Another marker inside a thought.
                    Some(_) => false,
                }
            }
            Phase::Answer(s) => s.advance_bytes(&[b]).is_ok(),
            Phase::Tool(s) => {
                if s.advance_bytes(&[b]).is_ok() {
                    return true;
                }
                if !s.is_complete() {
                    return false;
                }
                self.phase = Phase::Closing(0);
                self.feed_byte(b)
            }
            Phase::Closing(n) => {
                if INKLING_END.as_bytes().get(*n) != Some(&b) {
                    return false;
                }
                *n += 1;
                if *n == INKLING_END.len() {
                    self.phase = Phase::Done;
                }
                true
            }
            Phase::Done => false,
        }
    }

    fn feed(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|b| self.feed_byte(*b))
    }

    /// Choose the next token from `logits` ([`select_constrained_token`]
    /// over this guide) and take it.
    pub fn pick(
        &mut self,
        logits: &[f32],
        vocab_pieces: &[Vec<u8>],
        is_eos: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        let t = select_constrained_token(&*self, logits, vocab_pieces, &is_eos)?;
        if is_eos(t) {
            self.phase = Phase::Done;
        } else {
            let piece = usize::try_from(t)
                .ok()
                .and_then(|i| vocab_pieces.get(i))
                .map_or(&[][..], Vec::as_slice);
            if !self.feed(piece) {
                return None;
            }
        }
        Some(t)
    }
}

impl Constraint for AnswerGuide {
    fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        if let Phase::Answer(s) = &self.phase {
            return s.can_advance_bytes(bytes);
        }
        self.clone().feed(bytes)
    }

    fn is_complete(&self) -> bool {
        match &self.phase {
            Phase::Answer(s) => s.is_complete(),
            Phase::Done => true,
            _ => false,
        }
    }
}

#[cfg(test)]
#[path = "tests_schema.rs"]
mod tests;
