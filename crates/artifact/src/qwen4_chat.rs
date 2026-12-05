//! Qwen4-35B-A3B's chat format (GitHub #802): a conversation as the token ids the model's own
//! encoder (`encoding_qwen4.py` in its repository) writes.
//!
//! The prompt is written a **segment** at a time and each segment is tokenized on its own. A
//! control segment is ignis's own text and its control tokens are read as such; a data segment is
//! the client's and never is, so a `<|im_end|>` quoted in a message stays text. That is why the
//! published `chat_template.jinja` is not used: a template gives one string, and one string cannot
//! say which of its `<|im_end|>` are quoted.

use crate::frontend::{
    call_parameters, reference_json, ChatMessage, ChatRenderOptions, ContentPart, MessageContent, ReasoningEffort, Role,
    ThinkingCapabilities, Tokenizer, ToolCall,
};
use crate::{fail, Result};

/// The efforts the model was trained on, beside `off`.
const EFFORTS: [ReasoningEffort; 3] = [ReasoningEffort::Low, ReasoningEffort::High, ReasoningEffort::Xhigh];

/// The thinking controls the format has. The reasoning of earlier turns is kept unless a request
/// says otherwise.
pub fn thinking_capabilities() -> ThinkingCapabilities {
    ThinkingCapabilities { can_disable: true, supported_efforts: EFFORTS.into(), preserve_thinking: true }
}

/// An encoded conversation, ready for the model to answer.
#[derive(Debug, Clone, Default)]
pub struct Encoded {
    /// What the tokens spell.
    pub text: String,
    pub tokens: Vec<u32>,
    /// Each token's byte range in `text`.
    pub offsets: Vec<(usize, usize)>,
    /// How many tokens stand before each message's block, then before the assistant's opener.
    pub starts: Vec<usize>,
    /// How many tokens end each content part of the last message.
    pub part_ends: Vec<usize>,
    /// How many tokens end at the assistant's opener, before its `<think>`.
    pub opener: usize,
}

/// Encode `messages` and open the assistant's turn. `tools` are the functions the model may call,
/// each the JSON text of its definition, its keys in the client's order.
pub fn encode(tokenizer: &Tokenizer, messages: &[ChatMessage], tools: &[&str], options: &ChatRenderOptions) -> Result<Encoded> {
    let effort = match options.reasoning_effort {
        _ if !options.enable_thinking => "off",
        None => ReasoningEffort::High.as_str(),
        Some(effort) if EFFORTS.contains(&effort) => effort.as_str(),
        Some(effort) => return Err(fail(format!("Qwen4-35B-A3B has no reasoning effort `{}`", effort.as_str()))),
    };
    let mut prompt = Writer { tokenizer, out: Encoded::default() };
    prompt.control("<|im_start|>system\n")?;
    prompt.data(&format!("Reasoning effort is set to {effort}."))?;
    if !tools.is_empty() {
        prompt.tools(tools)?;
    }
    prompt.control("<|im_end|>\n")?;
    // A tool result or a system message begins no new task of the user's.
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    for (index, message) in messages.iter().enumerate() {
        prompt.out.starts.push(prompt.out.tokens.len());
        prompt.out.part_ends.clear();
        let mut content = parts(&message.content)?;
        prompt.control(&format!("<|im_start|>{}\n", message.role.name()))?;
        if message.role == Role::Assistant {
            let kept = options.preserve_thinking || last_user.is_none_or(|user| index > user);
            let reasoning = message.reasoning_content.as_deref().filter(|_| kept).unwrap_or_default();
            prompt.control("<think>")?;
            prompt.data(reasoning.trim_matches(is_space))?;
            prompt.control("</think>")?;
            trim_ends(&mut content);
        }
        for part in content {
            match part {
                Part::Text(text) => prompt.data(text)?,
                Part::Image => prompt.control(IMAGE)?,
            }
            let end = prompt.out.tokens.len();
            prompt.out.part_ends.push(end);
        }
        for call in &message.tool_calls {
            prompt.tool_call(call)?;
        }
        prompt.control(if message.role == Role::Tool { "\n<|im_end|>\n" } else { "<|im_end|>\n" })?;
    }
    prompt.out.starts.push(prompt.out.tokens.len());
    prompt.control("<|im_start|>assistant\n")?;
    prompt.out.opener = prompt.out.tokens.len();
    prompt.control(if options.enable_thinking { "<think>" } else { "<think></think>" })?;
    Ok(prompt.out)
}

/// What an image is written as: one placeholder, which the vision processor expands to its tokens
/// ([`crate::vision::VisionProcessor::place_media`]).
const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// A part of a message's content, each a segment of its own with nothing between them.
enum Part<'a> {
    Text(&'a str),
    Image,
}

fn parts(content: &MessageContent) -> Result<Vec<Part<'_>>> {
    match content {
        MessageContent::Text(text) => Ok(vec![Part::Text(text)]),
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => Ok(Part::Text(text)),
                ContentPart::Image { .. } => Ok(Part::Image),
                ContentPart::Video { .. } => Err(fail("Qwen4-35B-A3B's prompt takes no videos")),
            })
            .collect(),
    }
}

/// Trim an answer's outer whitespace, through the parts it empties and up to an image.
fn trim_ends(parts: &mut [Part]) {
    for part in parts.iter_mut() {
        let Part::Text(text) = part else { break };
        *text = text.trim_start_matches(is_space);
        if !text.is_empty() {
            break;
        }
    }
    for part in parts.iter_mut().rev() {
        let Part::Text(text) = part else { break };
        *text = text.trim_end_matches(is_space);
        if !text.is_empty() {
            break;
        }
    }
}

/// Whitespace as the reference's `strip` reads it: Unicode's, and the four separators U+001C to U+001F.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

struct Writer<'a> {
    tokenizer: &'a Tokenizer,
    out: Encoded,
}

impl Writer<'_> {
    /// The functions the model may call, and the format of a call.
    fn tools(&mut self, tools: &[&str]) -> Result<()> {
        self.control("\n\n")?;
        self.control(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        )?;
        for tool in tools {
            self.data(&reference_json(tool)?)?;
            self.control("\n")?;
        }
        self.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
        self.control("<tool_call>\n")?;
        self.data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
        self.control("</tool_call>")
    }

    /// A call of an earlier turn. Its body is one segment, as the model wrote it.
    fn tool_call(&mut self, call: &ToolCall) -> Result<()> {
        let mut body = format!("<function={}>\n", call.name);
        for (name, value) in call_parameters(&call.arguments)? {
            body += &format!("<parameter={name}>\n{value}\n</parameter>\n");
        }
        self.control("<tool_call>\n")?;
        self.data(&(body + "</function>\n"))?;
        self.control("</tool_call>")
    }

    /// A segment of ignis's own, whose control tokens are read as such.
    fn control(&mut self, text: &str) -> Result<()> {
        let encoded = self.tokenizer.encode_with_offsets(text)?;
        self.push(text, encoded);
        Ok(())
    }

    /// A segment of the client's, which is text whatever it spells.
    fn data(&mut self, text: &str) -> Result<()> {
        let encoded = self.tokenizer.encode_as_text(text)?;
        self.push(text, encoded);
        Ok(())
    }

    fn push(&mut self, text: &str, (tokens, offsets): (Vec<u32>, Vec<(usize, usize)>)) {
        let at = self.out.text.len();
        self.out.text.push_str(text);
        self.out.tokens.extend(tokens);
        self.out.offsets.extend(offsets.into_iter().map(|(start, end)| (at + start, at + end)));
    }
}
