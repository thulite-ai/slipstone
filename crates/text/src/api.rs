// The minimum of Ollama's api/types.go (Message, ToolCall, ToolCallFunction,
// ToolCallFunctionArguments, Tool, ToolFunction, ToolFunctionParameters, ToolProperty,
// PropertyType, ToolPropertiesMap), internal/orderedmap/orderedmap.go, and of types/model
// (thinking.go's ThinkValue and Thinking, structured.go, think_budget.go) that the Inkling 2
// renderer, parser and thinking budget use.
// Ported from Ollama (MIT licence), see LICENSE-ollama.
//
// Plain structs; another crate maps the wire onto them. The `from_json` readers follow Go's
// `json.Unmarshal` rules for these types (a field name matched exactly or else case-insensitively,
// unknown keys ignored, `null` leaving a value unset, the last of a repeated key winning), because
// the renderer's bytes depend on what Go kept: a float64, a `json.Number`'s text, a map's keys.
#![allow(
    clippy::indexing_slicing,
    reason = "a one-to-one port; indices are below lengths checked on the line before"
)]

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::go_json::{self, Any, ByteCount, Error, Json};

/// `api.ImageData`: an attachment's bytes (`[]byte`, base64 on the wire).
pub type ImageData = Vec<u8>;

/// `api.Message`.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct Message {
    /// `role`, lower-cased when read from JSON.
    pub role: String,
    /// `content`.
    pub content: String,
    /// `thinking`.
    pub thinking: String,
    /// `images`.
    pub images: Vec<ImageData>,
    /// `tool_calls`.
    pub tool_calls: Vec<ToolCall>,
    /// `tool_name`.
    pub tool_name: String,
    /// `tool_call_id`.
    pub tool_call_id: String,
}

/// `api.ToolCall`.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct ToolCall {
    /// `id`.
    pub id: String,
    /// `function`.
    pub function: ToolCallFunction,
}

/// `api.ToolCallFunction`.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct ToolCallFunction {
    /// `index`.
    pub index: i64,
    /// `name`.
    pub name: String,
    /// `arguments`.
    pub arguments: ToolCallFunctionArguments,
}

/// `orderedmap.Map[string, V]`: `om` is the wrapped map, `None` when Go's pointer is nil.
#[derive(Clone, Default)]
pub struct OrderedMap<V> {
    om: Option<Vec<(String, V)>>,
    index: HashMap<String, usize>,
}

impl<V: PartialEq> PartialEq for OrderedMap<V> {
    fn eq(&self, other: &Self) -> bool {
        self.om == other.om
    }
}

impl<V: Clone> OrderedMap<V> {
    /// `orderedmap.New`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            om: Some(Vec::new()),
            index: HashMap::new(),
        }
    }
    /// `Get`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&V> {
        let &idx = self.index.get(key)?;
        self.om.as_ref()?.get(idx).map(|(_, v)| v)
    }
    /// `Set`: a new key is appended; an existing one keeps its position.
    pub fn set(&mut self, key: &str, value: V) {
        let om = self.om.get_or_insert_with(Vec::new);
        if let Some(&idx) = self.index.get(key)
            && let Some(slot) = om.get_mut(idx)
        {
            slot.1 = value;
        } else {
            let idx = om.len();
            om.push((key.to_owned(), value));
            self.index.insert(key.to_owned(), idx);
        }
    }
    /// `Len`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.om.as_ref().map_or(0, Vec::len)
    }
    /// Whether `Len` is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `All`: the pairs in insertion order.
    pub fn all(&self) -> impl Iterator<Item = (&String, &V)> {
        self.om.iter().flatten().map(|(k, v)| (k, v))
    }
    /// `ToMap`: `None` when the wrapped map is nil.
    #[must_use]
    pub fn to_map(&self) -> Option<BTreeMap<String, V>> {
        Some(self.om.as_ref()?.iter().cloned().collect())
    }
    fn is_nil(&self) -> bool {
        self.om.is_none()
    }
}

/// `api.ToolCallFunctionArguments`: tool call arguments in insertion order.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct ToolCallFunctionArguments {
    om: Option<OrderedMap<Any>>,
}

impl ToolCallFunctionArguments {
    /// `NewToolCallFunctionArguments`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            om: Some(OrderedMap::new()),
        }
    }
    /// `Get`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Any> {
        self.om.as_ref()?.get(key)
    }
    /// `Set`.
    pub fn set(&mut self, key: &str, value: Any) {
        self.om.get_or_insert_with(OrderedMap::new).set(key, value);
    }
    /// `Len`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.om.as_ref().map_or(0, OrderedMap::len)
    }
    /// Whether `Len` is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `All`.
    pub fn all(&self) -> impl Iterator<Item = (&String, &Any)> {
        self.om.iter().flat_map(OrderedMap::all)
    }
    /// `ToMap` (order not kept): `None` for Go's nil map.
    #[must_use]
    pub fn to_map(&self) -> Option<BTreeMap<String, Any>> {
        self.om.as_ref()?.to_map()
    }
    /// The arguments as the ordered Go value `json.Marshal` writes.
    fn ordered(&self) -> Option<Any> {
        let om = self.om.as_ref()?;
        if om.is_nil() {
            return Some(Any::Null);
        }
        Some(Any::Ordered(
            om.all().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ))
    }
    /// `String`: `{}` for a nil map, else `json.Marshal` of the ordered map (`null` when its
    /// inner map is nil).
    #[must_use]
    pub fn string(&self) -> String {
        match self.ordered() {
            None => "{}".to_owned(),
            Some(v) => go_json::marshal(&v, true).unwrap_or_default(),
        }
    }
    /// `MarshalJSON`.
    ///
    /// # Errors
    /// A value `json.Marshal` refuses.
    pub fn marshal_json(&self) -> Result<String, Error> {
        match self.ordered() {
            None => Ok("{}".to_owned()),
            Some(v) => go_json::marshal(&v, true),
        }
    }
    /// `UnmarshalJSON`: a fresh ordered map filled from `data` (each value as `json.Unmarshal`
    /// into `any` makes it; a repeated key keeps its first position and last value; `null`
    /// leaves the inner map nil).
    ///
    /// # Errors
    /// Invalid JSON, a value that is neither an object nor `null`, or a number past float64.
    pub fn unmarshal_json(text: &str) -> Result<Self, Error> {
        let doc = go_json::parse(text)?;
        Self::from_parsed(&doc)
    }
    pub(crate) fn from_parsed(doc: &Json) -> Result<Self, Error> {
        let mut out = Self {
            om: Some(OrderedMap {
                om: None,
                index: HashMap::new(),
            }),
        };
        match doc {
            Json::Null => Ok(out),
            Json::Object(members) => {
                let mut om = OrderedMap::new();
                for (k, v) in members {
                    om.set(k, go_json::to_any(v, false)?);
                }
                out.om = Some(om);
                Ok(out)
            }
            _ => Err(Error(JSONPARSER_NOT_AN_OBJECT.to_owned())),
        }
    }
}

/// What Go returns when an ordered map (`ToolCallFunctionArguments`, `ToolPropertiesMap`) is
/// decoded from a JSON value that is not an object and not `null`.
///
/// The chain, READ in the fetched sources: api/types.go:305-308 (and :425-428) call
/// `json.Unmarshal(data, t.om)`; GO/internal/orderedmap/orderedmap.go:91-94 calls
/// `json.Unmarshal(data, &m.om)`; encoding/json hands the raw value to the Unmarshaler it finds
/// (decode.go `indirect`); wk8/go-ordered-map v2.1.8 json.go:104-111 passes it to
/// `jsonparser.ObjectEach`, which refuses anything but `{`. So the text is
/// github.com/buger/jsonparser v1.1.2's (go.mod:43), not an encoding/json `UnmarshalTypeError`,
/// and encoding/json's `addErrorContext` passes it on unchanged. These are jsonparser's words,
/// READ in its fetched source (module hash equal to the Go engine's go.sum line):
/// buger/jsonparser@v1.1.2 parser.go:17 defines `MalformedObjectError` with this text, and
/// parser.go:1089-1093 (`ObjectEach`) returns it when the first token is not `{`. `null` is no
/// error: encoding/json stops at the settable pointer and sets it to nil (decode.go `indirect`
/// with `decodingNull`, `literalStore`).
pub(crate) const JSONPARSER_NOT_AN_OBJECT: &str =
    "Value looks like object, but can't find closing '}' symbol";

/// `api.Tool`.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct Tool {
    /// `type`.
    pub type_: String,
    /// `items`.
    pub items: Any,
    /// `function`.
    pub function: ToolFunction,
}

/// `api.ToolFunction`.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct ToolFunction {
    /// `name`.
    pub name: String,
    /// `description`.
    pub description: String,
    /// `parameters`.
    pub parameters: ToolFunctionParameters,
}

/// `api.PropertyType`: a string or an array of strings.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PropertyType(pub Vec<String>);

/// `api.ToolPropertiesMap`: `None` when either of Go's two wrapped pointers is nil (both write
/// `null`). Its `Debug` prints only a count; its `PartialEq` exists in test builds only.
#[derive(Clone, Default)]
pub struct ToolPropertiesMap {
    om: Option<Vec<(String, ToolProperty)>>,
    index: HashMap<String, usize>,
}

impl ToolPropertiesMap {
    /// `NewToolPropertiesMap`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            om: Some(Vec::new()),
            index: HashMap::new(),
        }
    }
    /// `Set`, keeping an existing key's position.
    pub fn set(&mut self, key: &str, value: ToolProperty) {
        let om = self.om.get_or_insert_with(Vec::new);
        if let Some(&idx) = self.index.get(key)
            && let Some(slot) = om.get_mut(idx)
        {
            slot.1 = value;
        } else {
            let idx = om.len();
            om.push((key.to_owned(), value));
            self.index.insert(key.to_owned(), idx);
        }
    }
    /// `Get`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&ToolProperty> {
        let &idx = self.index.get(key)?;
        self.om.as_ref()?.get(idx).map(|(_, v)| v)
    }
    /// `Len`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.om.as_ref().map_or(0, Vec::len)
    }
    /// Whether `Len` is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `MarshalJSON`.
    fn marshal_json(&self) -> Result<String, Error> {
        let Some(om) = &self.om else {
            return Ok("null".to_owned());
        };
        write_properties(PropertyWrite::bare_map(om))
    }
    /// `UnmarshalJSON`.
    ///
    /// # Errors
    /// Invalid JSON, a value that is not an object, or a property Go refuses.
    pub fn unmarshal_json(text: &str) -> Result<Self, Error> {
        Self::from_parsed(&go_json::parse(text)?)
    }
    fn from_parsed(doc: &Json) -> Result<Self, Error> {
        match doc {
            Json::Null => Ok(Self {
                om: None,
                index: HashMap::new(),
            }),
            Json::Object(members) => {
                let mut p = read_properties(PropertyRead::bare_map(members))?;
                Ok(p.properties.take().unwrap_or_default())
            }
            _ => Err(Error(JSONPARSER_NOT_AN_OBJECT.to_owned())),
        }
    }
}

/// `api.ToolProperty`.
///
/// Read, written, cloned and dropped with a heap stack, not recursion, so that a schema nested
/// 10,000 levels deep (Go's limit) does not run a small thread out of stack. Its `Debug`
/// prints only counts; its `PartialEq` exists in test builds only, iterative too.
#[derive(Default)]
pub struct ToolProperty {
    /// `anyOf`.
    pub any_of: Vec<ToolProperty>,
    /// `type`.
    pub type_: PropertyType,
    /// `items`.
    pub items: Any,
    /// `description`.
    pub description: String,
    /// `enum`.
    pub enum_: Vec<Any>,
    /// `properties`.
    pub properties: Option<ToolPropertiesMap>,
    /// `required`.
    pub required: Vec<String>,
    /// Schema keywords the struct does not model, kept as `json.Number` values.
    pub extra: BTreeMap<String, Any>,
}

const TOOL_PROPERTY_KEYS: &[&str] = &[
    "anyOf",
    "type",
    "items",
    "description",
    "enum",
    "properties",
    "required",
];

impl ToolProperty {
    /// `MarshalJSON`: the modelled fields in struct order with `omitempty`, then the extra
    /// keywords sorted.
    ///
    /// # Errors
    /// A value `json.Marshal` refuses.
    pub fn marshal_json(&self) -> Result<String, Error> {
        write_properties(PropertyWrite::new(self))
    }

    /// `UnmarshalJSON` of one schema object.
    ///
    /// # Errors
    /// As Go's decoder for this type.
    pub fn unmarshal_json(text: &str) -> Result<Self, Error> {
        Self::from_parsed(&go_json::parse(text)?)
    }

    fn from_parsed(doc: &Json) -> Result<Self, Error> {
        match PropertyRead::start(doc)? {
            None => Ok(Self::default()),
            Some(frame) => read_properties(frame),
        }
    }

    /// A copy of `self` whose `anyOf` and `properties` hold default properties in place of
    /// each member, keys kept.
    fn shallow(&self) -> Self {
        let defaults = |n: usize| std::iter::repeat_with(Self::default).take(n);
        Self {
            any_of: defaults(self.any_of.len()).collect(),
            type_: self.type_.clone(),
            items: self.items.clone(),
            description: self.description.clone(),
            enum_: self.enum_.clone(),
            properties: self.properties.as_ref().map(|m| ToolPropertiesMap {
                om: m.om.as_ref().map(|om| {
                    om.iter()
                        .map(|(k, _)| k.clone())
                        .zip(defaults(om.len()))
                        .collect()
                }),
                index: m.index.clone(),
            }),
            required: self.required.clone(),
            extra: self.extra.clone(),
        }
    }

    /// The nested properties, `anyOf` then `properties`, in order.
    fn children(&self) -> impl Iterator<Item = &Self> {
        let map = self.properties.iter().flat_map(|m| m.om.iter().flatten());
        self.any_of.iter().chain(map.map(|(_, v)| v))
    }

    fn children_mut(&mut self) -> impl Iterator<Item = &mut Self> {
        let map = self
            .properties
            .iter_mut()
            .flat_map(|m| m.om.iter_mut().flatten());
        self.any_of.iter_mut().chain(map.map(|(_, v)| v))
    }
}

impl fmt::Debug for ToolPropertiesMap {
    /// A count only: never the schema's text, never recursion.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.om {
            None => f.write_str("ToolPropertiesMap(nil)"),
            Some(om) => write!(f, "ToolPropertiesMap({} properties)", om.len()),
        }
    }
}

impl fmt::Debug for ToolProperty {
    /// Counts only: never the schema's text, never recursion.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let properties = self
            .properties
            .as_ref()
            .and_then(|m| m.om.as_ref())
            .map_or(0, Vec::len);
        write!(
            f,
            "ToolProperty(anyOf {}, properties {})",
            self.any_of.len(),
            properties
        )
    }
}

#[cfg(test)]
impl PartialEq for ToolPropertiesMap {
    /// Test builds only: each property compared without recursion.
    fn eq(&self, other: &Self) -> bool {
        self.om == other.om
    }
}

#[cfg(test)]
impl PartialEq for ToolProperty {
    /// Test builds only: compared level by level with a heap stack, not recursion.
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        while let Some((a, b)) = stack.pop() {
            if a.type_ != b.type_
                || a.items != b.items
                || a.description != b.description
                || a.enum_ != b.enum_
                || a.required != b.required
                || a.extra != b.extra
                || a.any_of.len() != b.any_of.len()
            {
                return false;
            }
            match (&a.properties, &b.properties) {
                (None, None) => {}
                (Some(ma), Some(mb)) => match (&ma.om, &mb.om) {
                    (None, None) => {}
                    (Some(x), Some(y)) if x.len() == y.len() => {
                        for ((ka, va), (kb, vb)) in x.iter().zip(y) {
                            if ka != kb {
                                return false;
                            }
                            stack.push((va, vb));
                        }
                    }
                    _ => return false,
                },
                _ => return false,
            }
            stack.extend(a.any_of.iter().zip(&b.any_of));
        }
        true
    }
}

impl Clone for ToolProperty {
    /// Copied level by level with a heap stack of (source, place) pairs, not recursion.
    fn clone(&self) -> Self {
        let mut out = Self::default();
        {
            let mut stack: Vec<(&Self, &mut Self)> = vec![(self, &mut out)];
            while let Some((src, place)) = stack.pop() {
                *place = src.shallow();
                stack.extend(src.children().zip(place.children_mut()));
            }
        }
        out
    }
}

impl Drop for ToolProperty {
    /// Dropped with a heap stack, not recursion.
    fn drop(&mut self) {
        let mut stack: Vec<Self> = Vec::new();
        let take_children = |p: &mut Self, stack: &mut Vec<Self>| {
            stack.append(&mut p.any_of);
            if let Some(m) = p.properties.as_mut() {
                m.index.clear();
                if let Some(om) = m.om.as_mut() {
                    stack.extend(om.drain(..).map(|(_, v)| v));
                }
            }
        };
        take_children(self, &mut stack);
        while let Some(mut p) = stack.pop() {
            take_children(&mut p, &mut stack);
        }
    }
}

/// A list of nested properties being read: an `anyOf` array or a `properties` object.
enum ListRead<'a> {
    AnyOf(std::slice::Iter<'a, Json>, Vec<ToolProperty>),
    Map(
        std::slice::Iter<'a, (String, Json)>,
        ToolPropertiesMap,
        &'a str,
    ),
}

/// One `ToolProperty` object being read: the members still to read, all of them (for the
/// unmodelled keywords), and the nested list open now.
struct PropertyRead<'a> {
    p: ToolProperty,
    members: std::slice::Iter<'a, (String, Json)>,
    all: &'a [(String, Json)],
    list: Option<ListRead<'a>>,
}

impl<'a> PropertyRead<'a> {
    /// `ToolProperty.UnmarshalJSON` of one value: `None` for `null` (a default property), a
    /// frame for an object, Go's type error otherwise.
    fn start(doc: &'a Json) -> Result<Option<Self>, Error> {
        match doc {
            Json::Null => Ok(None),
            Json::Object(members) => Ok(Some(Self {
                p: ToolProperty::default(),
                members: members.iter(),
                all: members,
                list: None,
            })),
            _ => Err(type_error(doc, "api.plain")),
        }
    }

    /// A frame with no members of its own whose `properties` list is `members`.
    fn bare_map(members: &'a [(String, Json)]) -> Self {
        Self {
            p: ToolProperty::default(),
            members: [].iter(),
            all: &[],
            list: Some(ListRead::Map(members.iter(), ToolPropertiesMap::new(), "")),
        }
    }
}

/// What one step of [`read_properties`] does with the frame on top.
enum ReadStep<'a> {
    Next,
    Open(PropertyRead<'a>),
    Finished(ToolProperty),
}

/// One step on the top frame: the next list item, or else the next member, or else the end.
fn read_step<'a>(top: &mut PropertyRead<'a>) -> Result<ReadStep<'a>, Error> {
    match &mut top.list {
        Some(ListRead::AnyOf(items, built)) => {
            if let Some(item) = items.next() {
                match PropertyRead::start(item)? {
                    None => built.push(ToolProperty::default()),
                    Some(frame) => return Ok(ReadStep::Open(frame)),
                }
            } else {
                top.p.any_of = std::mem::take(built);
                top.list = None;
            }
            return Ok(ReadStep::Next);
        }
        Some(ListRead::Map(members, built, key)) => {
            if let Some((k, v)) = members.next() {
                *key = k.as_str();
                match PropertyRead::start(v)? {
                    None => built.set(k, ToolProperty::default()),
                    Some(frame) => return Ok(ReadStep::Open(frame)),
                }
            } else {
                top.p.properties = Some(std::mem::take(built));
                top.list = None;
            }
            return Ok(ReadStep::Next);
        }
        None => {}
    }
    let p = &mut top.p;
    let Some((key, v)) = top.members.next() else {
        p.extra = unmodeled_schema_keys(top.all, TOOL_PROPERTY_KEYS)?;
        return Ok(ReadStep::Finished(std::mem::take(p)));
    };
    match field_index(key, TOOL_PROPERTY_KEYS) {
        Some(0) => match v {
            Json::Null => p.any_of = Vec::new(),
            Json::Array(items) => top.list = Some(ListRead::AnyOf(items.iter(), Vec::new())),
            _ => return Err(type_error(v, "[]api.ToolProperty")),
        },
        Some(1) => p.type_ = property_type_from(v)?,
        Some(2) => p.items = go_json::to_any(v, false)?,
        Some(3) => set_string(&mut p.description, v)?,
        Some(4) => match v {
            Json::Null => p.enum_ = Vec::new(),
            Json::Array(items) => {
                p.enum_ = items
                    .iter()
                    .map(|i| go_json::to_any(i, false))
                    .collect::<Result<_, _>>()?;
            }
            _ => return Err(type_error(v, "[]interface {}")),
        },
        Some(5) => match v {
            Json::Null => p.properties = None,
            Json::Object(members) => {
                let map = ToolPropertiesMap::new();
                top.list = Some(ListRead::Map(members.iter(), map, ""));
            }
            _ => return Err(Error(JSONPARSER_NOT_AN_OBJECT.to_owned())),
        },
        Some(6) => p.required = strings_from(v)?,
        _ => {}
    }
    Ok(ReadStep::Next)
}

/// `ToolProperty.UnmarshalJSON` (and `ToolPropertiesMap`'s) read with a heap stack of open
/// frames, not recursion, members in document order: the first error is the one the recursive
/// reader met first.
fn read_properties(root: PropertyRead<'_>) -> Result<ToolProperty, Error> {
    let mut open = vec![root];
    loop {
        let Some(top) = open.last_mut() else {
            return Ok(ToolProperty::default());
        };
        match read_step(top)? {
            ReadStep::Next => {}
            ReadStep::Open(frame) => open.push(frame),
            ReadStep::Finished(p) => {
                open.pop();
                let Some(parent) = open.last_mut() else {
                    return Ok(p);
                };
                // A frame is only opened for an item of its parent's open list.
                match &mut parent.list {
                    Some(ListRead::AnyOf(_, built)) => built.push(p),
                    Some(ListRead::Map(_, built, key)) => built.set(key, p),
                    None => {}
                }
            }
        }
    }
}

/// A list of nested properties being written: `anyOf` or `properties`, its text so far.
enum ListWrite<'a> {
    AnyOf(std::slice::Iter<'a, ToolProperty>, String),
    Map(std::slice::Iter<'a, (String, ToolProperty)>, String),
}

/// One `ToolProperty` being written: the fields so far, how far it got, its open list, and
/// whether it is only a frame for a bare `ToolPropertiesMap`.
struct PropertyWrite<'a> {
    p: Option<&'a ToolProperty>,
    fields: Vec<(String, String)>,
    stage: u8,
    list: Option<ListWrite<'a>>,
}

impl<'a> PropertyWrite<'a> {
    fn new(p: &'a ToolProperty) -> Self {
        Self {
            p: Some(p),
            fields: Vec::new(),
            stage: 0,
            list: None,
        }
    }

    /// A frame with no property of its own: it writes `om` as a `properties` object, alone.
    fn bare_map(om: &'a [(String, ToolProperty)]) -> Self {
        Self {
            p: None,
            fields: Vec::new(),
            stage: 0,
            list: Some(ListWrite::Map(om.iter(), String::from("{"))),
        }
    }
}

/// What one step of [`write_properties`] does with the frame on top.
enum WriteStep<'a> {
    Next,
    Open(PropertyWrite<'a>),
    Finished(String),
}

/// One step on the top frame: the next list item, or else the next group of fields, or else the
/// end. The fields come in the order the recursive writer wrote them, errors included.
fn write_step<'a>(top: &mut PropertyWrite<'a>) -> Result<WriteStep<'a>, Error> {
    match &mut top.list {
        Some(ListWrite::AnyOf(items, s)) => {
            if let Some(item) = items.next() {
                if s.len() > 1 {
                    s.push(',');
                }
                return Ok(WriteStep::Open(PropertyWrite::new(item)));
            }
            s.push(']');
            top.fields.push(("anyOf".to_owned(), std::mem::take(s)));
            top.list = None;
            return Ok(WriteStep::Next);
        }
        Some(ListWrite::Map(members, s)) => {
            if let Some((k, item)) = members.next() {
                if s.len() > 1 {
                    s.push(',');
                }
                s.push_str(&go_json::quote(k, true));
                s.push(':');
                return Ok(WriteStep::Open(PropertyWrite::new(item)));
            }
            s.push('}');
            let s = std::mem::take(s);
            top.list = None;
            if top.p.is_none() {
                return Ok(WriteStep::Finished(s));
            }
            top.fields.push(("properties".to_owned(), s));
            return Ok(WriteStep::Next);
        }
        None => {}
    }
    let Some(p) = top.p else {
        return Ok(WriteStep::Finished("{}".to_owned()));
    };
    let fields = &mut top.fields;
    match top.stage {
        0 => {
            top.stage = 1;
            if !p.any_of.is_empty() {
                top.list = Some(ListWrite::AnyOf(p.any_of.iter(), String::from("[")));
            }
        }
        1 => {
            top.stage = 2;
            if !p.type_.0.is_empty() {
                fields.push(("type".to_owned(), marshal_property_type(&p.type_)));
            }
            if !p.items.is_null() {
                fields.push(("items".to_owned(), go_json::marshal(&p.items, false)?));
            }
            if !p.description.is_empty() {
                fields.push((
                    "description".to_owned(),
                    go_json::quote(&p.description, false),
                ));
            }
            if !p.enum_.is_empty() {
                fields.push((
                    "enum".to_owned(),
                    go_json::marshal(&Any::Array(p.enum_.clone()), false)?,
                ));
            }
            match p.properties.as_ref().map(|m| m.om.as_deref()) {
                None => {}
                Some(None) => fields.push(("properties".to_owned(), "null".to_owned())),
                Some(Some(om)) => top.list = Some(ListWrite::Map(om.iter(), String::from("{"))),
            }
        }
        _ => {
            if !p.required.is_empty() {
                fields.push(("required".to_owned(), marshal_strings(&p.required)));
            }
            let fields = std::mem::take(fields);
            return Ok(WriteStep::Finished(marshal_with_extra(
                fields,
                &p.extra,
                TOOL_PROPERTY_KEYS,
            )?));
        }
    }
    Ok(WriteStep::Next)
}

/// `ToolProperty.MarshalJSON` (and `ToolPropertiesMap`'s) written with a heap stack of open
/// frames, not recursion.
fn write_properties(root: PropertyWrite<'_>) -> Result<String, Error> {
    let mut open = vec![root];
    loop {
        let Some(top) = open.last_mut() else {
            return Ok(String::new());
        };
        match write_step(top)? {
            WriteStep::Next => {}
            WriteStep::Open(frame) => open.push(frame),
            WriteStep::Finished(text) => {
                open.pop();
                let Some(parent) = open.last_mut() else {
                    return Ok(text);
                };
                // A frame is only opened for an item of its parent's open list.
                match &mut parent.list {
                    Some(ListWrite::AnyOf(_, s) | ListWrite::Map(_, s)) => s.push_str(&text),
                    None => {}
                }
            }
        }
    }
}

/// `api.ToolFunctionParameters`.
#[derive(Clone, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub struct ToolFunctionParameters {
    /// `type`.
    pub type_: String,
    /// `$defs`.
    pub defs: Any,
    /// `items`.
    pub items: Any,
    /// `required`.
    pub required: Vec<String>,
    /// `properties`.
    pub properties: Option<ToolPropertiesMap>,
    /// Schema keywords the struct does not model, kept as `json.Number` values.
    pub extra: BTreeMap<String, Any>,
}

const TOOL_FUNCTION_PARAMETERS_KEYS: &[&str] =
    &["type", "$defs", "items", "required", "properties"];

impl ToolFunctionParameters {
    /// `MarshalJSON`: `type` always, `$defs`, `items` and `required` when set, `properties`
    /// always (`null` when nil), then the extra keywords sorted.
    ///
    /// # Errors
    /// A value `json.Marshal` refuses.
    pub fn marshal_json(&self) -> Result<String, Error> {
        let mut fields: Vec<(String, String)> =
            vec![("type".to_owned(), go_json::quote(&self.type_, false))];
        if !self.defs.is_null() {
            fields.push(("$defs".to_owned(), go_json::marshal(&self.defs, false)?));
        }
        if !self.items.is_null() {
            fields.push(("items".to_owned(), go_json::marshal(&self.items, false)?));
        }
        if !self.required.is_empty() {
            fields.push(("required".to_owned(), marshal_strings(&self.required)));
        }
        let properties = match &self.properties {
            None => "null".to_owned(),
            Some(p) => p.marshal_json()?,
        };
        fields.push(("properties".to_owned(), properties));
        marshal_with_extra(fields, &self.extra, TOOL_FUNCTION_PARAMETERS_KEYS)
    }

    fn from_parsed(doc: &Json) -> Result<Self, Error> {
        let mut p = Self::default();
        let Json::Object(members) = doc else {
            if doc.is_null() {
                return Ok(p);
            }
            return Err(type_error(doc, "api.plain"));
        };
        for (key, v) in members {
            match field_index(key, TOOL_FUNCTION_PARAMETERS_KEYS) {
                Some(0) => set_string(&mut p.type_, v)?,
                Some(1) => p.defs = go_json::to_any(v, false)?,
                Some(2) => p.items = go_json::to_any(v, false)?,
                Some(3) => p.required = strings_from(v)?,
                Some(4) => {
                    p.properties = if v.is_null() {
                        None
                    } else {
                        Some(ToolPropertiesMap::from_parsed(v)?)
                    };
                }
                _ => {}
            }
        }
        p.extra = unmodeled_schema_keys(members, TOOL_FUNCTION_PARAMETERS_KEYS)?;
        Ok(p)
    }
}

fn marshal_strings(v: &[String]) -> String {
    let mut s = String::from("[");
    for (i, item) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&go_json::quote(item, false));
    }
    s.push(']');
    s
}

/// `PropertyType.MarshalJSON`: one type as a string, otherwise an array.
fn marshal_property_type(pt: &PropertyType) -> String {
    if pt.0.len() == 1 {
        return go_json::quote(&pt.0[0], false);
    }
    marshal_strings(&pt.0)
}

/// `isModeledKey`: `strings.EqualFold` against the modelled names.
fn is_modeled_key(key: &str, known: &[&str]) -> bool {
    known.iter().any(|k| equal_fold(k, key))
}

/// `marshalWithExtra`: the struct's own fields, then each extra keyword (sorted) that is not
/// modelled.
fn marshal_with_extra(
    fields: Vec<(String, String)>,
    extra: &BTreeMap<String, Any>,
    known: &[&str],
) -> Result<String, Error> {
    let mut out = String::from("{");
    let mut empty = true;
    for (k, v) in fields {
        if !empty {
            out.push(',');
        }
        empty = false;
        out.push_str(&go_json::quote(&k, false));
        out.push(':');
        out.push_str(&v);
    }
    for (k, v) in extra {
        if is_modeled_key(k, known) {
            continue;
        }
        let vb = go_json::marshal(v, false).map_err(|e| {
            Error(format!(
                "marshal schema keyword {}: {e}",
                go_json::quote(k, true)
            ))
        })?;
        if !empty {
            out.push(',');
        }
        empty = false;
        out.push_str(&go_json::quote(k, true));
        out.push(':');
        out.push_str(&vb);
    }
    out.push('}');
    Ok(out)
}

/// `unmodeledSchemaKeys`: every key no modelled name matches case-insensitively, its value read
/// with `UseNumber` (the last of a repeated key wins, as in a Go map).
fn unmodeled_schema_keys(
    members: &[(String, Json)],
    known: &[&str],
) -> Result<BTreeMap<String, Any>, Error> {
    let mut raw: BTreeMap<&str, &Json> = BTreeMap::new();
    for (k, v) in members {
        raw.insert(k, v);
    }
    let mut extra = BTreeMap::new();
    for (k, v) in raw {
        if is_modeled_key(k, known) {
            continue;
        }
        extra.insert(k.to_owned(), go_json::to_any(v, true)?);
    }
    Ok(extra)
}

/// encoding/json's field-name match: `foldName(name) == foldName(key)` (decode.go:701,
/// fold.go:16-50). ASCII letters are upper-cased; every other scalar becomes the smallest of its
/// `unicode.SimpleFold` set, over Go 1.26.10's own tables. For an ASCII name only U+212A KELVIN
/// SIGN (K) and U+017F LONG S (S) match a letter that is not their own (a test walks every
/// scalar).
#[must_use]
pub fn equal_fold(name: &str, key: &str) -> bool {
    fold_name(name) == fold_name(key)
}

/// encoding/json's `appendFoldedName` (fold.go:22-39).
pub(crate) fn fold_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii() {
                c.to_ascii_uppercase()
            } else {
                crate::tokenizer::unicode::fold_rune(c)
            }
        })
        .collect()
}

/// Go's struct field match: an exact name first, else a case-insensitive one.
fn field_index(key: &str, names: &[&str]) -> Option<usize> {
    names
        .iter()
        .position(|n| *n == key)
        .or_else(|| names.iter().position(|n| equal_fold(n, key)))
}

fn json_kind(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "bool",
        Json::Number(_) => "number",
        Json::String(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    }
}

fn type_error(v: &Json, go_type: &str) -> Error {
    Error(format!(
        "json: cannot unmarshal {} into Go value of type {go_type}",
        json_kind(v)
    ))
}

/// A Go `string` field: `null` leaves it as it was.
fn set_string(slot: &mut String, v: &Json) -> Result<(), Error> {
    match v {
        Json::Null => Ok(()),
        Json::String(s) => {
            slot.clone_from(s);
            Ok(())
        }
        _ => Err(type_error(v, "string")),
    }
}

/// A Go `[]string` field: `null` makes it nil.
fn strings_from(v: &Json) -> Result<Vec<String>, Error> {
    match v {
        Json::Null => Ok(Vec::new()),
        Json::Array(items) => items
            .iter()
            .map(|i| match i {
                Json::String(s) => Ok(s.clone()),
                // A null element leaves the zero string.
                Json::Null => Ok(String::new()),
                _ => Err(type_error(i, "string")),
            })
            .collect(),
        _ => Err(type_error(v, "[]string")),
    }
}

/// `PropertyType.UnmarshalJSON`: a string (or `null`, which Go reads as the empty string) is one
/// type, an array of strings is many.
fn property_type_from(v: &Json) -> Result<PropertyType, Error> {
    match v {
        Json::String(s) => Ok(PropertyType(vec![s.clone()])),
        Json::Null => Ok(PropertyType(vec![String::new()])),
        Json::Array(_) => Ok(PropertyType(strings_from(v)?)),
        _ => Err(type_error(v, "[]string")),
    }
}

/// Go's `unicode.ToLower` over each scalar (`strings.ToLower`), from Go 1.26.10's own
/// `CaseRanges`: simple case mapping, so U+0130 becomes `i` and a final sigma stays `σ`.
#[must_use]
pub fn go_to_lower(s: &str) -> String {
    s.chars().map(crate::tokenizer::unicode::to_lower).collect()
}

/// `encoding/base64.StdEncoding.Decode` as Go's JSON decoder applies it to `[]byte` (padding
/// required, CR and LF skipped).
#[allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "quad counts and offsets below the input length; a sextet value is at most 63"
)]
fn base64_std(s: &str) -> Result<Vec<u8>, Error> {
    fn val(c: u8) -> Option<u8> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    let bytes: Vec<u8> = s.bytes().filter(|b| *b != b'\r' && *b != b'\n').collect();
    if !bytes.len().is_multiple_of(4) {
        return Err(Error("illegal base64 data at input byte".to_owned()));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (q, quad) in bytes.chunks(4).enumerate() {
        let last = q + 1 == bytes.len() / 4;
        let pad = quad.iter().rev().take_while(|b| **b == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err(Error("illegal base64 data at input byte".to_owned()));
        }
        let mut n = 0u32;
        for (i, &c) in quad.iter().enumerate() {
            let v = if i >= 4 - pad {
                0
            } else {
                val(c).ok_or_else(|| Error("illegal base64 data at input byte".to_owned()))?
            };
            n = n << 6 | u32::from(v);
        }
        let b = n.to_be_bytes();
        out.extend_from_slice(&b[1..4 - pad]);
    }
    Ok(out)
}

const MESSAGE_KEYS: &[&str] = &[
    "role",
    "content",
    "thinking",
    "images",
    "tool_calls",
    "tool_name",
    "tool_call_id",
];

impl Message {
    /// `Message.UnmarshalJSON`: Go's field rules, then the role lower-cased.
    ///
    /// # Errors
    /// As Go's decoder for this type.
    pub fn from_json(doc: &Json) -> Result<Self, Error> {
        let mut m = Self::default();
        let Json::Object(members) = doc else {
            if doc.is_null() {
                return Ok(m);
            }
            return Err(type_error(doc, "api.Alias"));
        };
        for (key, v) in members {
            match field_index(key, MESSAGE_KEYS) {
                Some(0) => set_string(&mut m.role, v)?,
                Some(1) => set_string(&mut m.content, v)?,
                Some(2) => set_string(&mut m.thinking, v)?,
                Some(3) => match v {
                    Json::Null => m.images = Vec::new(),
                    Json::Array(items) => {
                        m.images = items
                            .iter()
                            .map(|i| match i {
                                Json::String(s) => base64_std(s),
                                Json::Null => Ok(Vec::new()),
                                _ => Err(type_error(i, "api.ImageData")),
                            })
                            .collect::<Result<_, _>>()?;
                    }
                    _ => return Err(type_error(v, "[]api.ImageData")),
                },
                Some(4) => match v {
                    Json::Null => m.tool_calls = Vec::new(),
                    Json::Array(items) => {
                        m.tool_calls = items
                            .iter()
                            .map(ToolCall::from_json)
                            .collect::<Result<_, _>>()?;
                    }
                    _ => return Err(type_error(v, "[]api.ToolCall")),
                },
                Some(5) => set_string(&mut m.tool_name, v)?,
                Some(6) => set_string(&mut m.tool_call_id, v)?,
                _ => {}
            }
        }
        m.role = go_to_lower(&m.role);
        Ok(m)
    }
}

impl ToolCall {
    /// Go's decoder for `api.ToolCall`.
    ///
    /// # Errors
    /// As Go's decoder for this type.
    pub fn from_json(doc: &Json) -> Result<Self, Error> {
        let mut c = Self::default();
        let Json::Object(members) = doc else {
            if doc.is_null() {
                return Ok(c);
            }
            return Err(type_error(doc, "api.ToolCall"));
        };
        for (key, v) in members {
            match field_index(key, &["id", "function"]) {
                Some(0) => set_string(&mut c.id, v)?,
                Some(1) => c.function = ToolCallFunction::from_json(v, c.function)?,
                _ => {}
            }
        }
        Ok(c)
    }
}

impl ToolCallFunction {
    fn from_json(doc: &Json, mut f: Self) -> Result<Self, Error> {
        let Json::Object(members) = doc else {
            if doc.is_null() {
                return Ok(f);
            }
            return Err(type_error(doc, "api.ToolCallFunction"));
        };
        for (key, v) in members {
            match field_index(key, &["index", "name", "arguments"]) {
                Some(0) => match v {
                    Json::Null => {}
                    Json::Number(n) => {
                        f.index = n.parse().map_err(|_| type_error(v, "int"))?;
                    }
                    _ => return Err(type_error(v, "int")),
                },
                Some(1) => set_string(&mut f.name, v)?,
                Some(2) => f.arguments = ToolCallFunctionArguments::from_parsed(v)?,
                _ => {}
            }
        }
        Ok(f)
    }
}

impl Tool {
    /// Go's decoder for `api.Tool`.
    ///
    /// # Errors
    /// As Go's decoder for this type.
    pub fn from_json(doc: &Json) -> Result<Self, Error> {
        let mut t = Self::default();
        let Json::Object(members) = doc else {
            if doc.is_null() {
                return Ok(t);
            }
            return Err(type_error(doc, "api.Tool"));
        };
        for (key, v) in members {
            match field_index(key, &["type", "items", "function"]) {
                Some(0) => set_string(&mut t.type_, v)?,
                Some(1) => t.items = go_json::to_any(v, false)?,
                Some(2) => t.function = ToolFunction::from_json(v, t.function)?,
                _ => {}
            }
        }
        Ok(t)
    }

    /// Go's decoder for `[]api.Tool`.
    ///
    /// # Errors
    /// Invalid JSON, or as Go's decoder for each tool.
    pub fn list_from_json(text: &str) -> Result<Vec<Self>, Error> {
        match &go_json::parse(text)? {
            Json::Null => Ok(Vec::new()),
            Json::Array(items) => items.iter().map(Self::from_json).collect(),
            v => Err(type_error(v, "[]api.Tool")),
        }
    }
}

impl ToolFunction {
    fn from_json(doc: &Json, mut f: Self) -> Result<Self, Error> {
        let Json::Object(members) = doc else {
            if doc.is_null() {
                return Ok(f);
            }
            return Err(type_error(doc, "api.ToolFunction"));
        };
        for (key, v) in members {
            match field_index(key, &["name", "description", "parameters"]) {
                Some(0) => set_string(&mut f.name, v)?,
                Some(1) => set_string(&mut f.description, v)?,
                Some(2) => f.parameters = ToolFunctionParameters::from_parsed(v)?,
                _ => {}
            }
        }
        Ok(f)
    }
}

/// `ThinkValue.Value`: a boolean or a named level.
#[derive(Clone, PartialEq, Eq)]
pub enum ThinkSetting {
    /// `true` or `false`.
    Bool(bool),
    /// A named level, as sent.
    String(String),
}

/// `api.ThinkValue` (`types/model.ThinkValue`): `value` is `None` for Go's nil.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ThinkValue {
    /// `Value`.
    pub value: Option<ThinkSetting>,
}

impl ThinkValue {
    /// A boolean setting.
    #[must_use]
    pub fn bool(b: bool) -> Self {
        Self {
            value: Some(ThinkSetting::Bool(b)),
        }
    }
    /// A named level.
    #[must_use]
    pub fn named(s: &str) -> Self {
        Self {
            value: Some(ThinkSetting::String(s.to_owned())),
        }
    }
    /// `UnmarshalJSON`: `null`, a boolean or a string.
    ///
    /// # Errors
    /// Any other JSON value: "think must be a boolean or string".
    pub fn from_json(doc: &Json) -> Result<Self, Error> {
        match doc {
            Json::Null => Ok(Self { value: None }),
            Json::Bool(b) => Ok(Self::bool(*b)),
            Json::String(s) => Ok(Self::named(s)),
            _ => Err(Error("think must be a boolean or string".to_owned())),
        }
    }
}

/// `model.Thinking`: the thinking controls a model advertises and its default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thinking {
    /// `Values`.
    pub values: Vec<ThinkSetting>,
    /// `Default`.
    pub default: ThinkSetting,
}

/// `model.ThinkBudgetFrame`: how a model opens and closes a thinking block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ThinkBudgetFrame {
    /// `StartsInThinking`.
    pub starts_in_thinking: bool,
    /// `Open`.
    pub open: String,
    /// `NaturalClose`.
    pub natural_close: Vec<String>,
    /// `ForceClose`.
    pub force_close: String,
}

/// `model.StructuredOutputToolCall`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct StructuredOutputToolCall {
    /// `Open`.
    pub open: String,
    /// `Schema`.
    pub schema: String,
    /// `Close`.
    pub close: String,
}

/// `model.StructuredOutputFrames`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct StructuredOutputFrames {
    /// `ThinkingOpen`.
    pub thinking_open: String,
    /// `ThinkingClose`.
    pub thinking_close: String,
    /// `ThinkingExcludes`.
    pub thinking_excludes: Vec<String>,
    /// `ContentOpen`.
    pub content_open: String,
    /// `ContentClose`.
    pub content_close: String,
    /// `ContentExcludes`.
    pub content_excludes: Vec<String>,
    /// `ToolCalls`.
    pub tool_calls: Vec<StructuredOutputToolCall>,
    /// `SingleToolCall`.
    pub single_tool_call: bool,
}

// ---- Debug: kinds and counts only ----
//
// No `Debug` of the crate prints request text (a prompt, a message, a tool's text, argument
// values) or token IDs: each type that holds them prints only its kind and counts.

impl fmt::Debug for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Message")
            .field("role", &ByteCount(self.role.len()))
            .field("content", &ByteCount(self.content.len()))
            .field("thinking", &ByteCount(self.thinking.len()))
            .field("images", &self.images.len())
            .field("tool_calls", &self.tool_calls.len())
            .field("tool_name", &ByteCount(self.tool_name.len()))
            .field("tool_call_id", &ByteCount(self.tool_call_id.len()))
            .finish()
    }
}

impl fmt::Debug for ToolCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCall")
            .field("id", &ByteCount(self.id.len()))
            .field("function", &self.function)
            .finish()
    }
}

impl fmt::Debug for ToolCallFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolCallFunction")
            .field("index", &self.index)
            .field("name", &ByteCount(self.name.len()))
            .field("arguments", &self.arguments)
            .finish()
    }
}

impl<V> fmt::Debug for OrderedMap<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.om {
            None => f.write_str("OrderedMap(nil)"),
            Some(om) => write!(f, "OrderedMap({} entries)", om.len()),
        }
    }
}

impl fmt::Debug for ToolCallFunctionArguments {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.om.as_ref().and_then(|m| m.om.as_ref()) {
            None => f.write_str("ToolCallFunctionArguments(nil)"),
            Some(om) => write!(f, "ToolCallFunctionArguments({} arguments)", om.len()),
        }
    }
}

impl fmt::Debug for Tool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tool")
            .field("type", &ByteCount(self.type_.len()))
            .field("items", &self.items)
            .field("function", &self.function)
            .finish()
    }
}

impl fmt::Debug for ToolFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolFunction")
            .field("name", &ByteCount(self.name.len()))
            .field("description", &ByteCount(self.description.len()))
            .field("parameters", &self.parameters)
            .finish()
    }
}

impl fmt::Debug for PropertyType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PropertyType({} types)", self.0.len())
    }
}

impl fmt::Debug for ToolFunctionParameters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolFunctionParameters")
            .field("type", &ByteCount(self.type_.len()))
            .field("defs", &self.defs)
            .field("items", &self.items)
            .field("required", &self.required.len())
            .field("properties", &self.properties)
            .field("extra", &self.extra.len())
            .finish()
    }
}

impl fmt::Debug for ThinkSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(_) => f.write_str("ThinkSetting::Bool"),
            Self::String(s) => write!(f, "ThinkSetting::String({} bytes)", s.len()),
        }
    }
}

impl fmt::Debug for StructuredOutputToolCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredOutputToolCall")
            .field("open", &ByteCount(self.open.len()))
            .field("schema", &ByteCount(self.schema.len()))
            .field("close", &ByteCount(self.close.len()))
            .finish()
    }
}

impl fmt::Debug for StructuredOutputFrames {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredOutputFrames")
            .field("thinking_open", &ByteCount(self.thinking_open.len()))
            .field("thinking_close", &ByteCount(self.thinking_close.len()))
            .field("thinking_excludes", &self.thinking_excludes.len())
            .field("content_open", &ByteCount(self.content_open.len()))
            .field("content_close", &ByteCount(self.content_close.len()))
            .field("content_excludes", &self.content_excludes.len())
            .field("tool_calls", &self.tool_calls.len())
            .field("single_tool_call", &self.single_tool_call)
            .finish()
    }
}

#[cfg(test)]
mod tests;
