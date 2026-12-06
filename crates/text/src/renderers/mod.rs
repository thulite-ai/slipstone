// What the Inkling 2 renderer needs of Ollama's model/renderers/renderer.go
// (`RenderWithRenderer`, `LeadingBOSForRenderer`, `rendererForName`).
// Ported from Ollama (MIT licence), see LICENSE-ollama.
//
// Go's package-level `RenderImgTags` flag (set by Ollama's server at start) is the
// `render_img_tags` argument here: the crate holds no process state. Only the "inkling2" name is
// ported; every other renderer is another model's code.

/// The Inkling 2 renderer (inkling2.go).
pub mod inkling2;

pub use inkling2::{
    Inkling2Renderer, PromptSegment, inkling2_shared_prefix_end, render_inkling2_with_images,
};

use crate::api::{Message, ThinkValue, Tool};
use crate::go_json::Error;

/// `rendererForName` for the one renderer ported: `None` for any other name.
#[must_use]
pub fn renderer_for_name(name: &str, render_img_tags: bool) -> Option<Inkling2Renderer> {
    match name {
        "inkling2" => Some(Inkling2Renderer::new(render_img_tags)),
        _ => None,
    }
}

/// `RenderWithRenderer`.
///
/// # Errors
/// "unknown renderer" for a name not ported, else the renderer's own refusal.
pub fn render_with_renderer(
    name: &str,
    msgs: &[Message],
    tools: &[Tool],
    think: Option<&ThinkValue>,
    render_img_tags: bool,
) -> Result<String, Error> {
    let Some(mut renderer) = renderer_for_name(name, render_img_tags) else {
        return Err(Error(format!(
            "unknown renderer {}",
            crate::go_json::quote(name, false)
        )));
    };
    renderer.render(msgs, tools, think)
}

/// `LeadingBOSForRenderer`.
#[must_use]
pub fn leading_bos_for_renderer(name: &str) -> &'static str {
    renderer_for_name(name, false).map_or("", |r| r.leading_bos())
}
