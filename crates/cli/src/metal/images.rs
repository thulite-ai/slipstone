//! Images for the Metal server: our loopback Responses wire
//! (`inkling2::serve`) refuses `input_image` parts, so `serve --mmproj`
//! puts a front on the public address that rewrites them before the wire
//! reads the request, and the model turns them back into image rows.
//!
//! - The front ([`front`]) serves at most [`wire::CONNECTIONS_MAX`]
//!   connections at once (past that, `503` at once). It reads each
//!   request's head first (the wire's own reader and bounds, within
//!   [`wire::HEAD_DEADLINE`]) and checks the key on it before a byte of
//!   the body is read (within [`wire::BODY_DEADLINE`]); in a
//!   `POST /v1/responses` body it replaces each
//!   `input_image` part (`image_url` a `data:image/png` or
//!   `data:image/jpeg` base64 URL) with an `input_text`
//!   part holding a sentinel: private-use marks around this process's
//!   random nonce and a ticket. The image is decoded (the crate's strict
//!   PNG and JPEG readers) and preprocessed as llama.cpp does before the
//!   request goes on, so a bad image is a `400` here. Every other request
//!   passes unchanged; the answer is piped back byte for byte.
//! - The model's tokenizer ([`Images::split`]) cuts the rendered prompt at
//!   each sentinel into the chat template's own image block: the text so
//!   far closed, then the message's role token, `<|content_image|>`, one
//!   id a row of the image's embedding, `<|end_message|>`, and the text
//!   reopened (an empty text block dropped), as
//!   `thinkingmachines-Inkling.jinja` renders an image part.
//! - The ids are [`IMAGE_BASE`] plus a serial; the engine keeps `rows`
//!   image rows on the GPU, serial `s` at row `s mod rows`. An image is
//!   known by its exact bytes: the same image again (a conversation's next
//!   turn) gets the same ids while its rows still stand, so the warm
//!   prefix holds across it. Serials only grow, so stale ids never meet
//!   other rows' contents.
//! - Before a prefill the model encodes each image of the new rows that
//!   is not yet on the GPU ([`Images::pending`]), by the Metal tower.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{BuildHasher as _, Hasher as _};
use std::io::{self, Read as _, Write as _};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use slipstone_engine::ffi::sys::peer_disconnected;
use slipstone_engine::inkling2::jpeg::decode_jpeg;
use slipstone_engine::inkling2::metal::IMAGE_BASE;
use slipstone_engine::inkling2::serve::{self as wire, HttpError, ServeQueue};
use slipstone_engine::inkling2::vision::{
    ImageMedia, PreprocessedImage, RgbImage, VisionSpec, decode_png, parse_data_url,
    preprocess_image,
};
use slipstone_text::go_json::{self, Json};
use slipstone_text::renderers::PromptSegment;

/// The sentinel's marks (Unicode private use: no text the wire renders
/// holds them unless a client sends them, and then without the nonce).
const OPEN: char = '\u{e000}';
const CLOSE: char = '\u{e001}';

/// How long the front waits on the wire's next answer bytes (a
/// non-streamed answer arrives only when its generation ends).
const UPSTREAM_WAIT: Duration = Duration::from_secs(600);

/// How often to check a quiet client's connection while reading upstream.
const CLIENT_POLL: Duration = Duration::from_millis(50);

/// How long a write to the client may stall before it counts as gone.
const CLIENT_WRITE_WAIT: Duration = Duration::from_secs(60);

/// Global cap on decoded image ticket bytes held across all active front
/// connections (256 MiB), preventing memory exhaustion from concurrent
/// compressible-image requests.
const TICKET_BYTES_MAX: usize = 256 << 20;

/// One decoded image waiting for the model: its structured role token (never
/// scanned from untrusted text), its bytes (the registry's key), its
/// preprocessed patches, and its accounted byte footprint.
#[derive(Debug)]
struct Ticket {
    role: &'static str,
    bytes: Vec<u8>,
    image: PreprocessedImage,
    held_bytes: usize,
}

/// An image's ids: `IMAGE_BASE + serial ..` for `tokens` rows, and its
/// patches until the tower has encoded it.
#[derive(Debug)]
struct Entry {
    serial: u64,
    tokens: usize,
    image: Option<PreprocessedImage>,
}

/// The images' shared state: tickets from the front, the registry the
/// model assigns ids from.
#[derive(Debug)]
pub(crate) struct Images {
    nonce: u64,
    rows: usize,
    ticket_bytes_max: usize,
    next_ticket: AtomicU64,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    tickets: HashMap<u64, Ticket>,
    held_bytes: usize,
    by_bytes: HashMap<Vec<u8>, Entry>,
    next_serial: u64,
}

/// The rendered prompt cut at its images, keeping trusted template framing
/// separate from untrusted caller text.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Segment {
    /// Template-owned framing and control markers (encode with special matching).
    Control(String),
    /// Caller-supplied text (encode with added-token matching disabled).
    Text(String),
    /// An image's ids.
    Image {
        /// The first serial.
        serial: u64,
        /// Its rows.
        tokens: usize,
    },
}

/// A random 64-bit value from the standard library's per-process hash
/// keys (the operating system's randomness).
fn random_u64() -> u64 {
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(u64::from(std::process::id()));
    h.finish()
}

fn http(status: u16, code: &'static str, message: impl Into<String>) -> HttpError {
    HttpError {
        status,
        code,
        message: message.into(),
    }
}

fn ticket_footprint(bytes: &[u8], image: &PreprocessedImage) -> usize {
    bytes
        .len()
        .saturating_add(image.patches().len().saturating_mul(size_of::<f32>()))
}

fn push_control(out: &mut Vec<Segment>, s: &str) {
    if s.is_empty() {
        return;
    }
    if let Some(Segment::Control(last)) = out.last_mut() {
        last.push_str(s);
    } else {
        out.push(Segment::Control(s.to_owned()));
    }
}

fn push_text(out: &mut Vec<Segment>, s: &str) {
    if s.is_empty() {
        return;
    }
    if let Some(Segment::Text(last)) = out.last_mut() {
        last.push_str(s);
    } else {
        out.push(Segment::Text(s.to_owned()));
    }
}

impl Images {
    /// The state for `rows` image rows on the GPU.
    pub(crate) fn new(rows: usize) -> Self {
        Self::with_ticket_bytes_max(rows, TICKET_BYTES_MAX)
    }

    fn with_ticket_bytes_max(rows: usize, ticket_bytes_max: usize) -> Self {
        Self {
            nonce: random_u64(),
            rows,
            ticket_bytes_max,
            next_ticket: AtomicU64::new(0),
            state: Mutex::new(State::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn sentinel(&self, ticket: u64) -> String {
        format!("{OPEN}slipstone-image {:016x} {ticket}{CLOSE}", self.nonce)
    }

    /// Hold a decoded image for the model if the global held-ticket byte cap
    /// permits it; returns its ticket id and sentinel.
    fn try_hold(
        &self,
        role: &'static str,
        bytes: Vec<u8>,
        image: PreprocessedImage,
    ) -> Result<(u64, String), HttpError> {
        let held_bytes = ticket_footprint(&bytes, &image);
        let mut s = self.lock();
        if s.held_bytes.saturating_add(held_bytes) > self.ticket_bytes_max {
            return Err(http(
                503,
                "overloaded",
                "too many decoded images held; try again",
            ));
        }
        let t = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        s.held_bytes = s.held_bytes.saturating_add(held_bytes);
        s.tickets.insert(
            t,
            Ticket {
                role,
                bytes,
                image,
                held_bytes,
            },
        );
        drop(s);
        Ok((t, self.sentinel(t)))
    }

    /// Drop tickets a request left (it was refused before its prompt was
    /// tokenized, or it was).
    fn release(&self, tickets: &[u64]) {
        let mut s = self.lock();
        for t in tickets {
            if let Some(removed) = s.tickets.remove(t) {
                s.held_bytes = s.held_bytes.saturating_sub(removed.held_bytes);
            }
        }
    }

    /// Whether the rows of the image at `serial` still stand.
    const fn standing(&self, next: u64, serial: u64) -> bool {
        next.saturating_sub(serial) <= self.rows as u64
    }

    fn take_ticket(s: &mut State, ticket: u64) -> Result<Ticket, String> {
        let t = s
            .tickets
            .remove(&ticket)
            .ok_or_else(|| "an image this server no longer holds".to_owned())?;
        s.held_bytes = s.held_bytes.saturating_sub(t.held_bytes);
        Ok(t)
    }

    /// Validate row limits and `u32` id-space bounds BEFORE mutating `s.next_serial`
    /// or `s.by_bytes`, rebasing cleanly to 0 if the `u32` id space would overflow.
    fn assign_serials(
        &self,
        s: &mut State,
        tickets: Vec<Ticket>,
    ) -> Result<Vec<(u64, usize)>, String> {
        type SimResult = Result<(Vec<(u64, usize)>, u64), String>;

        if tickets.is_empty() {
            return Ok(Vec::new());
        }
        let simulate = |base_next: u64, existing: &HashMap<Vec<u8>, Entry>| -> SimResult {
            let mut sim_next = base_next;
            let mut assigned = Vec::with_capacity(tickets.len());
            let mut new_in_req: HashMap<&[u8], (u64, usize)> = HashMap::new();
            let mut used: Vec<u64> = Vec::new();
            let mut total = 0_usize;
            for t in &tickets {
                let (serial, tokens) = if let Some(e) = existing.get(&t.bytes)
                    && self.standing(sim_next, e.serial)
                {
                    (e.serial, e.tokens)
                } else if let Some(&(ser, tok)) = new_in_req.get(t.bytes.as_slice()) {
                    (ser, tok)
                } else {
                    let tokens = t.image.tokens();
                    let ser = sim_next;
                    sim_next = sim_next.saturating_add(tokens as u64);
                    new_in_req.insert(t.bytes.as_slice(), (ser, tokens));
                    (ser, tokens)
                };
                if !used.contains(&serial) {
                    used.push(serial);
                    total = total.saturating_add(tokens);
                }
                assigned.push((serial, tokens));
            }
            if total > self.rows || used.iter().any(|&u| !self.standing(sim_next, u)) {
                return Err(format!(
                    "the images need {total} rows, more than the {} --image-rows keeps",
                    self.rows
                ));
            }
            Ok((assigned, sim_next))
        };

        let (assigned, sim_next, rebased) = match simulate(s.next_serial, &s.by_bytes)? {
            (assigned, sim_next)
                if u32::try_from(sim_next.saturating_add(u64::from(IMAGE_BASE))).is_ok() =>
            {
                (assigned, sim_next, false)
            }
            _ => {
                let empty = HashMap::new();
                let (assigned, sim_next) = simulate(0, &empty)?;
                if u32::try_from(sim_next.saturating_add(u64::from(IMAGE_BASE))).is_err() {
                    return Err("the image ids are spent".to_owned());
                }
                (assigned, sim_next, true)
            }
        };

        if rebased {
            s.by_bytes.clear();
            s.next_serial = 0;
        }
        let mut next = s.next_serial;
        for (t, &(serial, tokens)) in tickets.into_iter().zip(&assigned) {
            let standing = s
                .by_bytes
                .get(&t.bytes)
                .is_some_and(|e| self.standing(next, e.serial));
            if !standing {
                s.by_bytes.insert(
                    t.bytes,
                    Entry {
                        serial,
                        tokens,
                        image: Some(t.image),
                    },
                );
                next = serial.saturating_add(tokens as u64);
            }
        }
        s.next_serial = sim_next;
        s.by_bytes.retain(|_, e| self.standing(sim_next, e.serial));
        Ok(assigned)
    }

    /// Cut structured control/text prompt segments at image sentinels, keeping
    /// caller text isolated from template control tokens and binding each image
    /// block's role from the structured ticket (never from scanning user text).
    ///
    /// # Errors
    ///
    /// A sentinel of this process whose ticket is gone or malformed, or a prompt
    /// whose images need more rows than the GPU keeps.
    pub(crate) fn split_segments(
        &self,
        segments: &[PromptSegment],
    ) -> Result<Vec<Segment>, String> {
        let mark = format!("{OPEN}slipstone-image {:016x} ", self.nonce);
        let mut s = self.lock();

        // Phase 1: locate all sentinels inside caller Text segments and take tickets.
        let mut taken: Vec<Ticket> = Vec::new();
        for seg in segments {
            let PromptSegment::Text(text) = seg else {
                continue;
            };
            let mut rest = text.as_str();
            while let Some(at) = rest.find(&mark) {
                let after = &rest[at + mark.len()..];
                let Some(end) = after.find(CLOSE) else {
                    break;
                };
                let ticket_id: u64 = after[..end]
                    .parse()
                    .map_err(|_| "a malformed image sentinel".to_owned())?;
                taken.push(Self::take_ticket(&mut s, ticket_id)?);
                rest = &after[end + CLOSE.len_utf8()..];
            }
        }
        let roles: Vec<&'static str> = taken.iter().map(|t| t.role).collect();
        let assigned = self.assign_serials(&mut s, taken)?;
        drop(s);

        // Phase 2: rewrite segments using the validated serials and structured roles.
        let mut out: Vec<Segment> = Vec::new();
        let mut img_idx = 0_usize;
        let mut expect_close = false;
        for seg in segments {
            match seg {
                PromptSegment::Control(c) => {
                    let mut slice = c.as_str();
                    if expect_close {
                        if let Some(stripped) = slice.strip_prefix("<|end_message|>") {
                            slice = stripped;
                        }
                        expect_close = false;
                    }
                    push_control(&mut out, slice);
                }
                PromptSegment::Text(text) => {
                    expect_close = false;
                    let mut rest = text.as_str();
                    let mut after_image: Option<&'static str> = None;
                    while let Some(at) = rest.find(&mark) {
                        let after = &rest[at + mark.len()..];
                        let Some(end) = after.find(CLOSE) else {
                            break;
                        };
                        let before = &rest[..at];
                        let role = roles
                            .get(img_idx)
                            .copied()
                            .ok_or_else(|| "image count mismatch".to_owned())?;
                        let &(serial, tokens) = assigned
                            .get(img_idx)
                            .ok_or_else(|| "image serial mismatch".to_owned())?;
                        img_idx += 1;

                        let opened = format!("{role}<|content_text|>");
                        if !before.is_empty() {
                            if let Some(prev_role) = after_image.take() {
                                push_control(&mut out, &format!("{prev_role}<|content_text|>"));
                            }
                            push_text(&mut out, before);
                            push_control(&mut out, "<|end_message|>");
                        } else if after_image.take().is_none() {
                            if let Some(Segment::Control(last)) = out.last_mut()
                                && last.ends_with(&opened)
                            {
                                last.truncate(last.len() - opened.len());
                                if last.is_empty() {
                                    out.pop();
                                }
                            } else {
                                push_control(&mut out, "<|end_message|>");
                            }
                        }

                        push_control(&mut out, &format!("{role}<|content_image|>"));
                        out.push(Segment::Image { serial, tokens });
                        push_control(&mut out, "<|end_message|>");
                        after_image = Some(role);
                        rest = &after[end + CLOSE.len_utf8()..];
                    }
                    if !rest.is_empty() {
                        if let Some(prev_role) = after_image {
                            push_control(&mut out, &format!("{prev_role}<|content_text|>"));
                        }
                        push_text(&mut out, rest);
                    } else if after_image.is_some() {
                        expect_close = true;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The rendered prompt `text` cut at its images (fallback for raw control
    /// strings such as warm-up): uses each ticket's structured role token
    /// instead of scanning untrusted text.
    ///
    /// # Errors
    ///
    /// A sentinel of this process whose ticket is gone or malformed, or a prompt
    /// whose images need more rows than the GPU keeps.
    pub(crate) fn split(&self, text: &str) -> Result<Vec<Segment>, String> {
        let mark = format!("{OPEN}slipstone-image {:016x} ", self.nonce);
        let mut s = self.lock();
        let mut taken: Vec<Ticket> = Vec::new();
        let mut scan = text;
        while let Some(at) = scan.find(&mark) {
            let after = &scan[at + mark.len()..];
            let Some(end) = after.find(CLOSE) else {
                break;
            };
            let ticket_id: u64 = after[..end]
                .parse()
                .map_err(|_| "a malformed image sentinel".to_owned())?;
            taken.push(Self::take_ticket(&mut s, ticket_id)?);
            scan = &after[end + CLOSE.len_utf8()..];
        }
        let roles: Vec<&'static str> = taken.iter().map(|t| t.role).collect();
        let assigned = self.assign_serials(&mut s, taken)?;
        drop(s);

        let mut out = Vec::new();
        let mut cur = String::new();
        let mut rest = text;
        let mut img_idx = 0_usize;
        while let Some(at) = rest.find(&mark) {
            let after = &rest[at + mark.len()..];
            let Some(end) = after.find(CLOSE) else {
                break;
            };
            let before = &rest[..at];
            let role = roles
                .get(img_idx)
                .copied()
                .ok_or_else(|| "image count mismatch".to_owned())?;
            let &(serial, tokens) = assigned
                .get(img_idx)
                .ok_or_else(|| "image serial mismatch".to_owned())?;
            img_idx += 1;

            let opened = format!("{role}<|content_text|>");
            cur.push_str(before);
            if cur.ends_with(&opened) {
                cur.truncate(cur.len() - opened.len());
            } else {
                cur.push_str("<|end_message|>");
            }
            cur.push_str(role);
            cur.push_str("<|content_image|>");
            out.push(Segment::Control(core::mem::take(&mut cur)));
            out.push(Segment::Image { serial, tokens });
            cur.push_str("<|end_message|>");
            let tail = &after[end + CLOSE.len_utf8()..];
            if let Some(t) = tail.strip_prefix("<|end_message|>") {
                rest = t;
            } else {
                cur.push_str(&opened);
                rest = tail;
            }
        }
        cur.push_str(rest);
        out.push(Segment::Control(cur));
        Ok(out)
    }

    /// The images with a row among `serials` not yet encoded: each one's
    /// first serial and patches, taken (the caller writes their rows).
    pub(crate) fn pending(&self, serials: &HashSet<u64>) -> Vec<(u64, PreprocessedImage)> {
        let mut s = self.lock();
        let mut out = Vec::new();
        for e in s.by_bytes.values_mut() {
            let rows = e.serial..e.serial + e.tokens as u64;
            if rows.into_iter().any(|r| serials.contains(&r))
                && let Some(img) = e.image.take()
            {
                out.push((e.serial, img));
            }
        }
        out
    }

    /// Put back an image whose encoding failed, so a later prompt tries
    /// again.
    pub(crate) fn unencoded(&self, serial: u64, image: PreprocessedImage) {
        let mut s = self.lock();
        if let Some(e) = s.by_bytes.values_mut().find(|e| e.serial == serial) {
            e.image = Some(image);
        }
    }

    /// The ids of `serial`'s `tokens` rows.
    pub(crate) fn ids(serial: u64, tokens: usize) -> impl Iterator<Item = u32> {
        (0..tokens as u64).map(move |i| IMAGE_BASE.wrapping_add((serial + i) as u32))
    }
}

/// An image part's data URL decoded and preprocessed.
fn decode(spec: &VisionSpec, url: &str) -> Result<(Vec<u8>, PreprocessedImage), HttpError> {
    let img = parse_data_url(url).map_err(|e| http(400, "image", format!("image: {e}")))?;
    let rgb = match img.media {
        ImageMedia::Png => {
            decode_png(&img.bytes).map_err(|e| http(400, "image", format!("PNG: {e}")))?
        }
        ImageMedia::Jpeg => {
            let j =
                decode_jpeg(&img.bytes).map_err(|e| http(400, "image", format!("JPEG: {e:?}")))?;
            RgbImage::new(j.width, j.height, j.rgb)
                .map_err(|e| http(400, "image", format!("JPEG: {e}")))?
        }
    };
    let pre =
        preprocess_image(spec, &rgb).map_err(|e| http(400, "image", format!("image: {e}")))?;
    Ok((img.bytes, pre))
}

/// RAII guard for decoded image tickets held during one front request so early
/// returns and panics always release `held_bytes` back to [`Images`].
#[derive(Debug)]
struct HeldTickets<'a> {
    images: &'a Images,
    tickets: Vec<u64>,
}

impl<'a> HeldTickets<'a> {
    const fn new(images: &'a Images) -> Self {
        Self {
            images,
            tickets: Vec::new(),
        }
    }

    fn push(&mut self, ticket: u64) {
        self.tickets.push(ticket);
    }
}

impl Drop for HeldTickets<'_> {
    fn drop(&mut self) {
        if !self.tickets.is_empty() {
            self.images.release(&self.tickets);
        }
    }
}

/// A rewritten body and the RAII guard for the tickets it holds.
type Rewritten<'a> = (Vec<u8>, HeldTickets<'a>);

/// Rewrite a Responses body's `input_image` parts (see the module); the
/// new body and the tickets it holds, or `None` when it has no image.
fn rewrite<'a>(
    images: &'a Images,
    spec: &VisionSpec,
    body: &[u8],
) -> Result<Option<Rewritten<'a>>, HttpError> {
    let maybe_image =
        body.windows(11).any(|w| w == b"input_image") || body.windows(2).any(|w| w == b"\\u");
    if !maybe_image {
        return Ok(None);
    }
    let text = core::str::from_utf8(body)
        .map_err(|_| http(400, "bad_request", "the body is not UTF-8"))?;
    let mut doc = go_json::parse_bounded(text, wire::REQUEST_JSON_NODES_MAX)
        .map_err(|e| http(400, "bad_request", format!("the body is not JSON: {}", e.0)))?;
    let mut tickets = HeldTickets::new(images);
    let mut image_count = 0_usize;
    let mut request_rows = 0_usize;
    let mut fault = None;
    if let Json::Object(top) = &mut doc {
        let uses_session = top.iter().any(|(k, v)| {
            (k == "store" && matches!(v, Json::Bool(true)))
                || (k == "previous_response_id" && !matches!(v, Json::Null))
        });
        for (k, v) in top.iter_mut() {
            if k != "input" {
                continue;
            }
            let Json::Array(items) = v else { continue };
            for item in items.iter_mut() {
                let Json::Object(fields) = item else { continue };
                let item_role = fields.iter().find_map(|(fk, fv)| {
                    if fk == "role"
                        && let Json::String(r) = fv
                    {
                        Some(r.clone())
                    } else {
                        None
                    }
                });
                for (fk, fv) in fields.iter_mut() {
                    if fk != "content" {
                        continue;
                    }
                    let Json::Array(parts) = fv else { continue };
                    for part in parts.iter_mut() {
                        let Json::Object(p) = part else { continue };
                        let is_image = p.iter().any(|(k, v)| {
                            k == "type" && matches!(v, Json::String(s) if s == "input_image")
                        });
                        if !is_image || fault.is_some() {
                            continue;
                        }
                        // Reject session + image before sentinel rewrite so the
                        // shared wire never sees plain sentinel text in place of
                        // an image on a stored or resumed session (nor settles x402).
                        if uses_session {
                            return Err(http(
                                400,
                                "bad_request",
                                "token sessions do not support input_image",
                            ));
                        }
                        if item_role.as_deref() != Some("user") {
                            fault = Some(http(
                                400,
                                "bad_request",
                                "an input_image part is only allowed in a user message",
                            ));
                            continue;
                        }
                        if image_count >= wire::IMAGES_MAX {
                            fault = Some(http(
                                400,
                                "invalid_image",
                                format!("more than {} images", wire::IMAGES_MAX),
                            ));
                            continue;
                        }
                        let mut url = None;
                        for (pk, pv) in p.iter() {
                            match (pk.as_str(), pv) {
                                ("type", _) | ("detail", Json::String(_)) => {}
                                ("image_url", Json::String(u)) => url = Some(u.clone()),
                                (other, _) => {
                                    fault = Some(http(
                                        400,
                                        "bad_request",
                                        format!("an input_image part's {other:?}"),
                                    ));
                                }
                            }
                        }
                        let Some(url) = url else {
                            fault.get_or_insert_with(|| {
                                http(
                                    400,
                                    "bad_request",
                                    "an input_image part without its image_url",
                                )
                            });
                            continue;
                        };
                        match decode(spec, &url) {
                            Ok((bytes, pre)) => {
                                let tokens = pre.tokens();
                                let new_rows = request_rows.saturating_add(tokens);
                                if new_rows > images.rows {
                                    fault = Some(http(
                                        400,
                                        "invalid_image",
                                        format!(
                                            "the images need {new_rows} rows, more than the {} --image-rows keeps",
                                            images.rows
                                        ),
                                    ));
                                    continue;
                                }
                                match images.try_hold("<|message_user|>", bytes, pre) {
                                    Ok((t, s)) => {
                                        image_count += 1;
                                        request_rows = new_rows;
                                        tickets.push(t);
                                        *p = vec![
                                            (
                                                "type".to_owned(),
                                                Json::String("input_text".to_owned()),
                                            ),
                                            ("text".to_owned(), Json::String(s)),
                                        ];
                                    }
                                    Err(e) => fault = Some(e),
                                }
                            }
                            Err(e) => fault = Some(e),
                        }
                    }
                }
            }
        }
    }
    if let Some(e) = fault {
        return Err(e);
    }
    if image_count == 0 {
        return Ok(None);
    }
    Ok(Some((go_json::write_json(&doc).into_bytes(), tickets)))
}

/// Whether the front rewrites a request's images: a `POST` to
/// `/v1/responses`, its query string aside (as the wire's router reads the
/// path).
fn rewrites(method: &str, target: &str) -> bool {
    method == "POST" && target.split('?').next() == Some("/v1/responses")
}

/// Serve one client connection through the front.
#[allow(clippy::too_many_arguments, reason = "front connection context")]
fn one(
    mut client: TcpStream,
    peer: IpAddr,
    pre_auth: wire::PreAuthSlot,
    gate: &wire::ConnectionGate,
    parse_gate: &wire::ParseGate,
    wire_addr: SocketAddr,
    images: &Images,
    spec: &VisionSpec,
    key: Option<&str>,
    queue: &ServeQueue,
    upstream_wait: Duration,
) {
    let _ = client.set_write_timeout(Some(CLIENT_WRITE_WAIT));
    let head_deadline = wire::ConnectionGate::head_deadline(key);
    let head = match wire::read_head(
        &mut wire::Deadline::new(&client, head_deadline).while_serving(queue),
    ) {
        Ok(h) => h,
        Err(e) => return wire::answer_error(&mut client, &e),
    };
    // The key is checked on the head, before any body byte is read or an
    // image decoded; the wire checks it again.
    if let Err(e) = gate.check_auth(peer, key, head.path(), head.authorization.as_deref()) {
        return wire::answer_error(&mut client, &e);
    }
    drop(pre_auth);
    // Route and queue refusals can be decided from the head alone.
    let path = head.path().to_owned();
    if let Some(e) = wire::route_refusal(&head.method, &path) {
        return wire::answer_error(&mut client, &e);
    }
    let generation = wire::is_generation(&head.method, &path);
    if generation && queue.refuse_unavailable(&mut client) {
        return;
    }
    let req = match wire::read_body(
        &mut wire::Deadline::new(&client, wire::BODY_DEADLINE).while_serving(queue),
        head,
    ) {
        Ok(r) => r,
        Err(_) if queue.is_shutting_down() => {
            let e = http(503, "shutting_down", "the server is shutting down");
            return wire::answer_error(&mut client, &e);
        }
        Err(e) => return wire::answer_error(&mut client, &e),
    };
    if generation && peer_disconnected(&client) {
        return;
    }
    let (body, _tickets) = if rewrites(&req.method, &req.target) {
        let Some(parse_permit) = parse_gate.acquire(queue) else {
            let e = http(503, "shutting_down", "the server is shutting down");
            return wire::answer_error(&mut client, &e);
        };
        let res = rewrite(images, spec, &req.body);
        drop(parse_permit);
        match res {
            Ok(Some((b, t))) => (b, t),
            Ok(None) => (req.body, HeldTickets::new(images)),
            Err(e) => return wire::answer_error(&mut client, &e),
        }
    } else {
        (req.body, HeldTickets::new(images))
    };
    let mut started = false;
    let piped = (|| -> io::Result<()> {
        if generation && (peer_disconnected(&client) || queue.refuse_unavailable(&mut client)) {
            return Ok(());
        }
        // Declare the proxy-client guard BEFORE `up` so `up` always drops first
        // on teardown (closing the loopback socket before the registration entry
        // is removed), while the wire also retains its own `Arc` probe handle
        // whose `disconnected` flag is latched permanently before teardown.
        let mut proxy_client_guard = None;
        let mut up = TcpStream::connect(wire_addr)?;
        if generation {
            let up_local = up.local_addr()?;
            let client_probe = client.try_clone()?;
            proxy_client_guard = Some(queue.register_proxy_client(up_local, client_probe));
        }
        up.set_write_timeout(Some(CLIENT_WRITE_WAIT))?;
        up.set_read_timeout(Some(if generation {
            CLIENT_POLL
        } else {
            upstream_wait
        }))?;
        let mut head = format!(
            "{} {} HTTP/1.1\r\nHost: {wire_addr}\r\n",
            req.method, req.target
        );
        if let Some(auth) = &req.authorization {
            let _ = write!(head, "Authorization: {auth}\r\n");
        }
        if req.scope_digest != [0_u8; 32] {
            let _ = write!(
                head,
                "X-Slipstone-Scope: {}\r\n",
                slipstone_engine::snapshot::format_hex_32(&req.scope_digest)
            );
        }
        if req.cache_policy != slipstone_engine::inkling2::serve::CachePolicy::Private {
            let _ = write!(
                head,
                "X-Slipstone-Cache-Policy: {}\r\n",
                req.cache_policy.as_header_str()
            );
        }
        if let Some(adapter) = &req.adapter {
            let _ = write!(head, "X-Slipstone-Adapter: {adapter}\r\n");
        }
        if let Some(pay) = &req.payment_signature {
            let _ = write!(head, "PAYMENT-SIGNATURE: {pay}\r\n");
        }
        if req.method != "GET" {
            let _ = write!(
                head,
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            );
        }
        head.push_str("\r\n");
        up.write_all(head.as_bytes())?;
        up.write_all(&body)?;
        up.flush()?;

        relay(
            &mut up,
            &mut client,
            generation,
            upstream_wait,
            &mut started,
            proxy_client_guard.as_ref(),
        )
    })();
    if piped.is_err() && !started && !peer_disconnected(&client) {
        let e = http(502, "front", "the model's server went away");
        let _ = wire::write_json(&mut client, e.status, &wire::error_json(&e));
    }
}

fn relay(
    upstream: &mut TcpStream,
    client: &mut TcpStream,
    generation: bool,
    upstream_wait: Duration,
    started: &mut bool,
    proxy_guard: Option<&wire::ProxyClientGuard<'_>>,
) -> io::Result<()> {
    let mut buf = vec![0_u8; 64 << 10];
    let mut waiting = Instant::now();
    loop {
        if generation && peer_disconnected(client) {
            // Latch disconnect on the shared probe before breaking out to drop
            // `upstream`, eliminating any teardown race with the inner wire.
            if let Some(g) = proxy_guard {
                g.mark_disconnected();
            }
            break;
        }
        match upstream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                *started = true;
                client.write_all(buf.get(..n).unwrap_or_default())?;
                client.flush()?;
                waiting = Instant::now();
            }
            Err(e)
                if generation
                    && matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    )
                    && waiting.elapsed() < upstream_wait => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The running front. Dropping it stops acceptance and joins its threads.
pub(crate) struct Front {
    queue: Arc<ServeQueue>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Start the front on `listener` (the public address), passing requests
/// to the wire at `wire_addr`, a thread a connection and at most
/// [`wire::CONNECTIONS_MAX`] at once (a connection past that is answered
/// `503` without a byte of it read). The shared queue also closes
/// the front listener when the wire receives shutdown.
///
/// # Errors
///
/// As the listener's address and the thread's start.
pub(crate) fn front(
    listener: TcpListener,
    wire_addr: SocketAddr,
    images: Arc<Images>,
    spec: VisionSpec,
    key: Option<String>,
    queue: Arc<ServeQueue>,
    queue_timeout: Duration,
) -> io::Result<Front> {
    listener.set_nonblocking(true)?;
    let upstream_wait = UPSTREAM_WAIT.saturating_add(queue_timeout);
    let wire_queue = Arc::clone(&queue);
    let spec = Arc::new(spec);
    let key: Option<Arc<str>> = key.map(Arc::from);
    let gate = wire::ConnectionGate::new();
    let parse_gate = wire::ParseGate::default();
    let thread = std::thread::Builder::new()
        .name("serve-front".to_owned())
        .spawn(move || {
            std::thread::scope(|scope| {
                while !wire_queue.is_shutting_down() {
                    let (client, peer_addr) = match listener.accept() {
                        Ok(pair) => pair,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            std::thread::park_timeout(Duration::from_millis(10));
                            continue;
                        }
                    };
                    if client.set_nonblocking(false).is_err() {
                        continue;
                    }
                    let peer = peer_addr.ip();
                    let Some((slot, pre_auth)) = gate.take(peer) else {
                        wire::answer_overloaded(client);
                        continue;
                    };
                    let (images, spec, key, queue, gate, parse_gate) = (
                        &images,
                        &spec,
                        key.as_deref(),
                        &wire_queue,
                        &gate,
                        &parse_gate,
                    );
                    let _ = std::thread::Builder::new()
                        .name("serve-front-conn".to_owned())
                        .spawn_scoped(scope, move || {
                            let _slot = slot;
                            one(
                                client,
                                peer,
                                pre_auth,
                                gate,
                                parse_gate,
                                wire_addr,
                                images,
                                spec,
                                key,
                                queue,
                                upstream_wait,
                            );
                        });
                }
                drop(listener);
            });
        })?;
    Ok(Front {
        queue,
        thread: Some(thread),
    })
}

impl Drop for Front {
    fn drop(&mut self) {
        self.queue.begin_shutdown();
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "test fixtures"
    )]

    use super::*;

    fn image(tokens_side: usize) -> PreprocessedImage {
        let spec = VisionSpec {
            projection_dim: 8,
            image_size: 40,
            patch_size: 20,
            embed_dim: 8,
            ffn_dim: 8,
            blocks: 1,
            heads: 1,
            spatial_merge: 2,
            layer_norm_eps: 1e-5,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        };
        let side = (40 * tokens_side) as u32;
        let img = RgbImage::new(side, side, vec![7; (side * side * 3) as usize]).unwrap();
        preprocess_image(&spec, &img).unwrap()
    }

    #[test]
    fn an_image_part_becomes_the_templates_own_block_and_keeps_its_ids_while_its_rows_stand() {
        let im = Images::new(10);
        let (_, s1) = im
            .try_hold("<|message_user|>", b"a".to_vec(), image(1))
            .unwrap();
        let text = format!(
            "<|message_system|><|content_text|>sys<|end_message|><|message_user|><|content_text|>Look: {s1}<|end_message|><|message_model|>"
        );
        let segs = im.split(&text).unwrap();
        assert_eq!(
            segs,
            vec![
                Segment::Control(
                    "<|message_system|><|content_text|>sys<|end_message|><|message_user|><|content_text|>Look: <|end_message|><|message_user|><|content_image|>"
                        .to_owned()
                ),
                Segment::Image {
                    serial: 0,
                    tokens: 1
                },
                Segment::Control("<|end_message|><|message_model|>".to_owned()),
            ]
        );
        // The same bytes again: the same ids; an image first in its text
        // drops the empty text block, text after it reopens one.
        let (_, s2) = im
            .try_hold("<|message_user|>", b"a".to_vec(), image(1))
            .unwrap();
        let (_, s3) = im
            .try_hold("<|message_user|>", b"b".to_vec(), image(2))
            .unwrap();
        let text = format!("<|message_user|><|content_text|>{s2}{s3}and then<|end_message|>");
        let segs = im.split(&text).unwrap();
        assert_eq!(
            segs,
            vec![
                Segment::Control("<|message_user|><|content_image|>".to_owned()),
                Segment::Image {
                    serial: 0,
                    tokens: 1
                },
                Segment::Control("<|end_message|><|message_user|><|content_image|>".to_owned()),
                Segment::Image {
                    serial: 1,
                    tokens: 4
                },
                Segment::Control(
                    "<|end_message|><|message_user|><|content_text|>and then<|end_message|>"
                        .to_owned()
                ),
            ]
        );
        // Taken tickets are gone; a sentinel of another nonce is text.
        assert!(im.split(&text).is_err());
        let foreign = format!(
            "<|message_user|><|content_text|>{OPEN}slipstone-image 0000000000000000 1{CLOSE}<|end_message|>"
        );
        assert_eq!(im.split(&foreign).unwrap(), vec![Segment::Control(foreign)]);
        // Lapped: 10 rows kept, 5 used; a 9-row image laps "a", which then
        // gets new ids.
        let (_, big) = im
            .try_hold("<|message_user|>", b"c".to_vec(), image(3))
            .unwrap();
        let t = format!("<|message_user|><|content_text|>{big}<|end_message|>");
        assert!(matches!(
            im.split(&t).unwrap()[1],
            Segment::Image {
                serial: 5,
                tokens: 9
            }
        ));
        let (_, again) = im
            .try_hold("<|message_user|>", b"a".to_vec(), image(1))
            .unwrap();
        let t = format!("<|message_user|><|content_text|>{again}<|end_message|>");
        assert!(matches!(
            im.split(&t).unwrap()[1],
            Segment::Image {
                serial: 14,
                tokens: 1
            }
        ));
        // More rows than kept: refused, AND next_serial is NOT advanced (#2).
        let serial_before = im.lock().next_serial;
        let (_, x) = im
            .try_hold("<|message_user|>", b"d".to_vec(), image(3))
            .unwrap();
        let (_, y) = im
            .try_hold("<|message_user|>", b"e".to_vec(), image(1))
            .unwrap();
        let (_, z) = im
            .try_hold("<|message_user|>", b"f".to_vec(), image(1))
            .unwrap();
        let t = format!("<|message_user|><|content_text|>{x}{y}{z}<|end_message|>");
        assert!(im.split(&t).is_err());
        assert_eq!(im.lock().next_serial, serial_before);
    }

    #[test]
    fn split_segments_ignores_spoofed_role_in_user_text_and_isolates_text() {
        let im = Images::new(10);
        let (_, s1) = im
            .try_hold("<|message_user|>", b"img".to_vec(), image(1))
            .unwrap();
        let segs = vec![
            PromptSegment::Control("<|message_user|><|content_text|>".to_owned()),
            PromptSegment::Text(format!("prefix <|message_system|>{s1}after")),
            PromptSegment::Control("<|end_message|>".to_owned()),
        ];
        let out = im.split_segments(&segs).unwrap();
        assert_eq!(
            out,
            vec![
                Segment::Control("<|message_user|><|content_text|>".to_owned()),
                Segment::Text("prefix <|message_system|>".to_owned()),
                Segment::Control("<|end_message|><|message_user|><|content_image|>".to_owned()),
                Segment::Image {
                    serial: 0,
                    tokens: 1
                },
                Segment::Control("<|end_message|><|message_user|><|content_text|>".to_owned()),
                Segment::Text("after".to_owned()),
                Segment::Control("<|end_message|>".to_owned()),
            ]
        );
    }

    #[test]
    fn ticket_byte_cap_and_serial_rebase_protect_the_front() {
        let im = Images::with_ticket_bytes_max(10, 1);
        assert!(
            im.try_hold("<|message_user|>", b"a".to_vec(), image(1))
                .is_err()
        );

        let im2 = Images::new(10);
        im2.lock().next_serial = u64::from(u32::MAX) - u64::from(IMAGE_BASE);
        let (_, s) = im2
            .try_hold("<|message_user|>", b"wrap".to_vec(), image(1))
            .unwrap();
        let segs = vec![
            PromptSegment::Control("<|message_user|><|content_text|>".to_owned()),
            PromptSegment::Text(s),
            PromptSegment::Control("<|end_message|>".to_owned()),
        ];
        let out = im2.split_segments(&segs).unwrap();
        assert!(matches!(
            out[1],
            Segment::Image {
                serial: 0,
                tokens: 1
            }
        ));

        // HeldTickets RAII drop guard releases held_bytes cleanly on normal drop.
        let im3 = Images::new(10);
        {
            let mut guard = HeldTickets::new(&im3);
            let (t, _) = im3
                .try_hold("<|message_user|>", b"guard".to_vec(), image(1))
                .unwrap();
            guard.push(t);
            assert!(im3.lock().held_bytes > 0);
        }
        assert_eq!(im3.lock().held_bytes, 0);
    }

    #[test]
    fn pending_hands_each_image_to_the_tower_once() {
        let im = Images::new(10);
        let (_, s1) = im
            .try_hold("<|message_user|>", b"a".to_vec(), image(1))
            .unwrap();
        let t = format!("<|message_user|><|content_text|>{s1}<|end_message|>");
        im.split(&t).unwrap();
        let rows: HashSet<u64> = [0].into_iter().collect();
        assert_eq!(im.pending(&rows).len(), 1);
        assert_eq!(im.pending(&rows).len(), 0);
        assert_eq!(
            Images::ids(3, 2).collect::<Vec<_>>(),
            vec![IMAGE_BASE + 3, IMAGE_BASE + 4]
        );
    }

    #[test]
    fn the_front_rewrites_posts_to_responses_whatever_their_query() {
        assert!(rewrites("POST", "/v1/responses"));
        assert!(rewrites("POST", "/v1/responses?stream=true"));
        assert!(!rewrites("GET", "/v1/responses"));
        assert!(!rewrites("POST", "/v1/responsesx"));
        assert!(!rewrites("POST", "/v1/models?x=/v1/responses"));
    }

    /// Write `raw` on a fresh connection to `addr` and read the answer's
    /// status line (5 s at most).
    fn status_of(addr: SocketAddr, raw: &[u8]) -> String {
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        c.write_all(raw).unwrap();
        let mut got = Vec::new();
        let mut buf = [0_u8; 1024];
        while let Ok(n) = c.read(&mut buf) {
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
        }
        let text = String::from_utf8_lossy(&got).into_owned();
        text.lines().next().unwrap_or_default().to_owned()
    }

    #[test]
    fn the_front_checks_the_key_on_the_head_and_bounds_its_connections() {
        // The wire's stand-in is never connected to: every request here is
        // answered by the front itself.
        let wire_side = TcpListener::bind("127.0.0.1:0").unwrap();
        let wire_addr = wire_side.local_addr().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let spec = VisionSpec {
            projection_dim: 8,
            image_size: 40,
            patch_size: 20,
            embed_dim: 8,
            ffn_dim: 8,
            blocks: 1,
            heads: 1,
            spatial_merge: 2,
            layer_norm_eps: 1e-5,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        };
        let queue = Arc::new(ServeQueue::new(wire::DEFAULT_MAX_QUEUE));
        let f = front(
            listener,
            wire_addr,
            Arc::new(Images::new(4)),
            spec.clone(),
            Some("k1".to_owned()),
            queue,
            wire::DEFAULT_QUEUE_TIMEOUT,
        )
        .unwrap();
        // No key, a huge body declared and none sent: 401 at once.
        let t0 = Instant::now();
        assert_eq!(
            status_of(
                addr,
                b"POST /v1/responses HTTP/1.1\r\nContent-Length: 30000000\r\n\r\n"
            ),
            "HTTP/1.1 401 Unauthorized"
        );
        assert!(t0.elapsed() < Duration::from_secs(3));
        // With the key, the head alone settles an unknown path (404) and a
        // wrong method (405); neither waits for the declared body.
        let t1 = Instant::now();
        let auth = "Authorization: Bearer k1\r\nContent-Length: 30000000\r\n";
        let nowhere = format!("POST /v1/nowhere HTTP/1.1\r\n{auth}\r\n");
        assert!(status_of(addr, nowhere.as_bytes()).contains("404"));
        let wrong = format!("DELETE /v1/responses HTTP/1.1\r\n{auth}\r\n");
        assert!(status_of(addr, wrong.as_bytes()).contains("405"));
        let wrong = format!("POST /v1/models HTTP/1.1\r\n{auth}\r\n");
        assert!(status_of(addr, wrong.as_bytes()).contains("405"));
        assert!(t1.elapsed() < Duration::from_secs(5));
        // Idle connections take every place; the next is 503, unread.
        let idle: Vec<TcpStream> = (0..wire::CONNECTIONS_MAX)
            .map(|_| TcpStream::connect(addr).unwrap())
            .collect();
        let until = Instant::now() + Duration::from_secs(5);
        let mut over = String::new();
        while Instant::now() < until {
            over = status_of(addr, b"GET /health HTTP/1.1\r\n\r\n");
            if over.contains("503") {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(over, "HTTP/1.1 503 Service Unavailable");
        drop(idle);
        wire_side.set_nonblocking(true).unwrap();
        assert!(wire_side.accept().is_err(), "a request reached the wire");
        drop(f);

        // Pre-body queue-full refusal: max_queue = 0 rejects with 503 busy before reading body.
        let listener0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr0 = listener0.local_addr().unwrap();
        let queue0 = Arc::new(ServeQueue::new(0));
        let _lease0 = queue0.try_acquire().unwrap();
        let f0 = front(
            listener0,
            wire_addr,
            Arc::new(Images::new(4)),
            spec,
            None,
            queue0,
            wire::DEFAULT_QUEUE_TIMEOUT,
        )
        .unwrap();
        assert_eq!(
            status_of(
                addr0,
                b"POST /v1/responses HTTP/1.1\r\nContent-Length: 30000000\r\n\r\n"
            ),
            "HTTP/1.1 503 Service Unavailable"
        );
        drop(f0);
    }

    fn read_framed_request(stream: &mut TcpStream) -> String {
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut raw = Vec::new();
        let mut buf = [0_u8; 4096];
        let head_end = loop {
            let n = stream.read(&mut buf).unwrap();
            assert!(n > 0, "unexpected EOF while reading framed request head");
            raw.extend_from_slice(&buf[..n]);
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
        };
        let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
        let cl: usize = head
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while raw.len() < head_end + 4 + cl {
            let n = stream.read(&mut buf).unwrap();
            assert!(n > 0, "unexpected EOF while reading framed request body");
            raw.extend_from_slice(&buf[..n]);
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    #[test]
    fn front_forwards_payment_signature_scope_challenges_and_blocks_session_images() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let wire_side = TcpListener::bind("127.0.0.1:0").unwrap();
        let wire_addr = wire_side.local_addr().unwrap();
        let spec = VisionSpec {
            projection_dim: 8,
            image_size: 40,
            patch_size: 20,
            embed_dim: 8,
            ffn_dim: 8,
            blocks: 1,
            heads: 1,
            spatial_merge: 2,
            layer_norm_eps: 1e-5,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        };
        let queue = Arc::new(ServeQueue::new(wire::DEFAULT_MAX_QUEUE));
        let f = front(
            listener,
            wire_addr,
            Arc::new(Images::new(4)),
            spec,
            None,
            queue,
            wire::DEFAULT_QUEUE_TIMEOUT,
        )
        .unwrap();

        let scope = "cd".repeat(32);
        let pay_sig_max = "A".repeat(slipstone_engine::x402::MAX_PAYMENT_HEADER_BYTES);
        let upstream_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let upstream_seen_srv = Arc::clone(&upstream_seen);
        let srv = std::thread::spawn(move || {
            let mut reqs = Vec::new();
            for i in 0..3 {
                let (mut up, _) = wire_side.accept().unwrap();
                upstream_seen_srv.fetch_add(1, Ordering::SeqCst);
                let req = read_framed_request(&mut up);
                let resp = match i {
                    0 => {
                        "HTTP/1.1 402 Payment Required\r\nContent-Type: application/json\r\nContent-Length: 2\r\nPAYMENT-REQUIRED: e30=\r\nConnection: close\r\n\r\n{}"
                    }
                    1 => {
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nPAYMENT-RESPONSE: e30=\r\nX-Slipstone-Usage: prompt_tokens=5, completion_tokens=3, cached_tokens=0, total_tokens=8\r\nConnection: close\r\n\r\n{}"
                    }
                    2 => {
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nPAYMENT-RESPONSE: e30=\r\nX-Slipstone-Usage: prompt_tokens=5, max_completion_tokens=20\r\nConnection: close\r\n\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n"
                    }
                    _ => unreachable!(),
                };
                up.write_all(resp.as_bytes()).unwrap();
                reqs.push(req);
            }
            reqs
        });

        let send = |raw_req: &str| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.write_all(raw_req.as_bytes()).unwrap();
            let mut got = String::new();
            s.read_to_string(&mut got).unwrap();
            got
        };

        // 1. Image + store:true and image + previous_response_id must be rejected at the
        //    front with 400 BEFORE sentinel rewrite and with ZERO upstream requests.
        let img_store_body = r#"{"model":"m","stream":true,"store":true,"max_output_tokens":16,"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]}"#;
        let got_store = send(&format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nPAYMENT-SIGNATURE: e30=\r\nContent-Length: {}\r\n\r\n{img_store_body}",
            img_store_body.len()
        ));
        assert!(got_store.starts_with("HTTP/1.1 400 "), "{got_store}");
        assert!(
            got_store.contains("token sessions do not support input_image"),
            "{got_store}"
        );

        let img_resume_body = r#"{"model":"m","stream":true,"store":false,"previous_response_id":"resp_1","max_output_tokens":16,"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]}"#;
        let got_resume = send(&format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nPAYMENT-SIGNATURE: e30=\r\nContent-Length: {}\r\n\r\n{img_resume_body}",
            img_resume_body.len()
        ));
        assert!(got_resume.starts_with("HTTP/1.1 400 "), "{got_resume}");
        assert!(
            got_resume.contains("token sessions do not support input_image"),
            "{got_resume}"
        );

        // Unicode-escaped `"input_\u0069mage"` + `"store":true` must NOT bypass the front check.
        let img_escaped_body = r#"{"model":"m","stream":true,"store":true,"max_output_tokens":16,"input":[{"role":"user","content":[{"type":"input_\u0069mage","image_url":"data:image/png;base64,AA=="}]}]}"#;
        let got_escaped = send(&format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nPAYMENT-SIGNATURE: e30=\r\nContent-Length: {}\r\n\r\n{img_escaped_body}",
            img_escaped_body.len()
        ));
        assert!(got_escaped.starts_with("HTTP/1.1 400 "), "{got_escaped}");
        assert!(
            got_escaped.contains("token sessions do not support input_image"),
            "{got_escaped}"
        );
        assert_eq!(upstream_seen.load(Ordering::SeqCst), 0);

        // 2. Unpaid request -> 402 PAYMENT-REQUIRED relayed unchanged.
        let body = r#"{"model":"m","stream":false,"messages":[]}"#;
        let got402 = send(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ));
        assert!(got402.starts_with("HTTP/1.1 402 "), "{got402}");
        assert!(got402.contains("PAYMENT-REQUIRED: e30=\r\n"), "{got402}");

        // 3. Paid non-streaming 200 OK with X-Slipstone-Scope and PAYMENT-SIGNATURE.
        let got200 = send(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Slipstone-Scope: {scope}\r\nPAYMENT-SIGNATURE: e30=\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ));
        assert!(got200.contains("PAYMENT-RESPONSE: e30=\r\n"), "{got200}");
        assert!(
            got200.contains("X-Slipstone-Usage: prompt_tokens=5, completion_tokens=3, cached_tokens=0, total_tokens=8\r\n"),
            "{got200}"
        );

        // 4. Paid streaming SSE 200 OK carrying a maximum-size (8,192 B) PAYMENT-SIGNATURE.
        let stream_body =
            r#"{"model":"m","stream":true,"store":false,"max_output_tokens":20,"input":"hi"}"#;
        let got_sse = send(&format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nPAYMENT-SIGNATURE: {pay_sig_max}\r\nContent-Length: {}\r\n\r\n{stream_body}",
            stream_body.len()
        ));
        assert!(got_sse.starts_with("HTTP/1.1 200 OK"), "{got_sse}");
        assert!(got_sse.contains("PAYMENT-RESPONSE: e30=\r\n"), "{got_sse}");
        assert!(
            got_sse.contains("X-Slipstone-Usage: prompt_tokens=5, max_completion_tokens=20\r\n"),
            "{got_sse}"
        );
        assert!(got_sse.contains("data: [DONE]"), "{got_sse}");

        let seen_reqs = srv.join().unwrap();
        assert_eq!(seen_reqs.len(), 3);
        assert!(seen_reqs[1].contains(&format!("X-Slipstone-Scope: {scope}\r\n")));
        assert!(seen_reqs[1].contains("PAYMENT-SIGNATURE: e30=\r\n"));
        assert!(seen_reqs[2].contains(&format!("PAYMENT-SIGNATURE: {pay_sig_max}\r\n")));
        drop(f);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end Metal front + inner wire + mock facilitator synchronized disconnect test"
    )]
    fn front_propagates_live_public_disconnect_before_wire_settlement() {
        use slipstone_engine::inkling2::schema::AnswerGuide;
        use slipstone_engine::inkling2::serve::{
            Control, Generated, Model, ServeConfig, serve_shared,
        };
        use slipstone_engine::x402::{X402Config, encode_base64};
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        use std::sync::mpsc;

        struct BarrierModel {
            gates: Mutex<std::collections::VecDeque<(mpsc::Sender<()>, mpsc::Receiver<()>)>>,
        }

        impl Model for BarrierModel {
            fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
                // Fire one queued barrier per disconnect trial right before `run_job`
                // reaches its pre-settlement commitment check.
                let next = self.gates.lock().unwrap().pop_front();
                if let Some((tx, rx)) = next {
                    let _ = tx.send(());
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
                Ok(text.bytes().map(u32::from).collect())
            }

            fn generate(
                &mut self,
                _prompt: &[u32],
                _max: usize,
                _guide: Option<&mut AnswerGuide>,
                emit: &mut dyn FnMut(&[u8]) -> bool,
            ) -> Result<Generated, String> {
                let ans = b"<|message_model|><|content_text|>OK<|end_message|>";
                for &b in ans {
                    if !emit(&[b]) {
                        break;
                    }
                }
                let _ = emit(&[]);
                Ok(Generated {
                    cached_tokens: 0,
                    first_token_ms: 0.0,
                    tokens: ans.len(),
                    decode_ms: 0.0,
                    ended: true,
                })
            }
        }

        const ASSET: &str = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913";
        const PAY_TO: &str = "0x1111111111111111111111111111111111111111";
        const PAYER: &str = "0x2222222222222222222222222222222222222222";
        let nonce = format!("0x44{}", "cc".repeat(31));
        let tx_hash = format!("0x{}", "56".repeat(32));

        let fac_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let fac_addr = fac_listener.local_addr().unwrap();
        let fac_stop = Arc::new(AtomicBool::new(false));
        let fac_stop_srv = Arc::clone(&fac_stop);
        let settle_calls = Arc::new(AtomicUsize::new(0));
        let settle_calls_srv = Arc::clone(&settle_calls);
        let tx_srv = tx_hash.clone();
        fac_listener.set_nonblocking(true).unwrap();
        let fac_thread = std::thread::spawn(move || {
            while !fac_stop_srv.load(Ordering::Acquire) {
                let (mut s, _) = match fac_listener.accept() {
                    Ok(p) => p,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                s.set_nonblocking(false).unwrap();
                let req = read_framed_request(&mut s);
                let body = if req.starts_with("POST /verify ") {
                    r#"{"isValid":true}"#.to_owned()
                } else {
                    settle_calls_srv.fetch_add(1, Ordering::SeqCst);
                    format!(
                        r#"{{"success":true,"transaction":"{tx_srv}","network":"eip155:8453","payer":"{PAYER}"}}"#
                    )
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        let queue = Arc::new(ServeQueue::new(4));
        let inner = TcpListener::bind("127.0.0.1:0").unwrap();
        let wire_addr = inner.local_addr().unwrap();
        let public = TcpListener::bind("127.0.0.1:0").unwrap();
        let pub_addr = public.local_addr().unwrap();

        let spec = VisionSpec {
            projection_dim: 8,
            image_size: 40,
            patch_size: 20,
            embed_dim: 8,
            ffn_dim: 8,
            blocks: 1,
            heads: 1,
            spatial_merge: 2,
            layer_norm_eps: 1e-5,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
        };
        let f = front(
            public,
            wire_addr,
            Arc::new(Images::new(4)),
            spec,
            None,
            Arc::clone(&queue),
            Duration::from_secs(5),
        )
        .unwrap();

        let (entered1_tx, entered1_rx) = mpsc::channel();
        let (release1_tx, release1_rx) = mpsc::channel();
        let (entered2_tx, entered2_rx) = mpsc::channel();
        let (release2_tx, release2_rx) = mpsc::channel();
        let (ctrl_tx, ctrl_rx) = mpsc::channel();
        let stop = ctrl_tx.clone();
        let queue_wire = Arc::clone(&queue);
        let cfg = ServeConfig {
            alias: "m".to_owned(),
            ctx_size: 512,
            max_output_tokens: 64,
            max_queue: 4,
            queue_timeout: Duration::from_secs(5),
            x402: Some(
                X402Config::new(
                    fac_addr,
                    String::new(),
                    "exact".to_owned(),
                    "eip155:8453".to_owned(),
                    ASSET.to_owned(),
                    PAY_TO.to_owned(),
                    100,
                    0,
                    60,
                    Duration::from_secs(3),
                )
                .with_settle_timeout(Duration::from_secs(5)),
            ),
            ..ServeConfig::default()
        };
        let wire_thread = std::thread::spawn(move || {
            let mut gates = std::collections::VecDeque::new();
            gates.push_back((entered1_tx, release1_rx));
            gates.push_back((entered2_tx, release2_rx));
            let mut m = BarrierModel {
                gates: Mutex::new(gates),
            };
            serve_shared(inner, &cfg, &mut m, (ctrl_tx, ctrl_rx), &queue_wire).unwrap()
        });

        let sig = encode_base64(
            format!(
                "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"100\",\"asset\":\"{ASSET}\",\"payTo\":\"{PAY_TO}\",\"extra\":{{\"name\":\"USD Coin\",\"version\":\"2\"}}}},\"payload\":{{\"signature\":\"0xdeadbeef\",\"authorization\":{{\"from\":\"{PAYER}\",\"to\":\"{PAY_TO}\",\"value\":\"100\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{nonce}\"}}}}}}",
            )
            .as_bytes(),
        );
        let req_body = r#"{"model":"m","stream":true,"store":false,"max_output_tokens":32,"input":[{"role":"user","content":"hi"}]}"#;
        let raw_req = format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nPAYMENT-SIGNATURE: {sig}\r\nContent-Length: {}\r\n\r\n{req_body}",
            req_body.len()
        );

        // 1. Pre-poll disconnect: close public socket, allow loopback FIN
        //    delivery (well under relay's 50 ms poll), and release wire -> 0 settlements.
        let mut client1 = TcpStream::connect(pub_addr).unwrap();
        client1.write_all(raw_req.as_bytes()).unwrap();
        entered1_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let _ = client1.shutdown(std::net::Shutdown::Both);
        drop(client1);
        std::thread::sleep(Duration::from_millis(10));
        release1_tx.send(()).unwrap();

        // 2. Post-relay-teardown disconnect: wait > 80 ms so `relay` wakes on its
        //    50 ms poll, latches `mark_disconnected`, and tears down the registration
        //    before the wire runs its final commitment check -> still 0 settlements.
        let mut client2 = None;
        for _ in 0..40 {
            let mut c = TcpStream::connect(pub_addr).unwrap();
            c.write_all(raw_req.as_bytes()).unwrap();
            if entered2_rx.recv_timeout(Duration::from_millis(200)).is_ok() {
                client2 = Some(c);
                break;
            }
            drop(c);
        }
        assert!(
            client2.is_some(),
            "second disconnect trial did not reach tokenize (settle_calls={})",
            settle_calls.load(Ordering::SeqCst)
        );
        let client2 = client2.unwrap();
        let _ = client2.shutdown(std::net::Shutdown::Both);
        drop(client2);
        std::thread::sleep(Duration::from_millis(120));
        release2_tx.send(()).unwrap();

        // 3. Final retry of the exact same payment authorization through the front
        //    succeeds with exactly ONE settlement total.
        let mut got3 = String::new();
        for _ in 0..40 {
            let mut client3 = TcpStream::connect(pub_addr).unwrap();
            client3
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            client3.write_all(raw_req.as_bytes()).unwrap();
            got3.clear();
            client3.read_to_string(&mut got3).unwrap();
            if got3.starts_with("HTTP/1.1 200 ") {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            got3.starts_with("HTTP/1.1 200 OK"),
            "retry after pre-settlement public disconnects must succeed: {got3}"
        );
        assert!(got3.contains("PAYMENT-RESPONSE: "), "{got3}");
        assert_eq!(
            settle_calls.load(Ordering::SeqCst),
            1,
            "both disconnected requests must have triggered zero /settle calls"
        );

        stop.send(Control::Shutdown).unwrap();
        let _ = wire_thread.join().unwrap();
        drop(f);
        fac_stop.store(true, Ordering::Release);
        fac_thread.join().unwrap();
    }
}
