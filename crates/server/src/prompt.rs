use crate::Error;

const GEMMA_TURN_START: &str = "<|turn>";
const GEMMA_TURN_END: &str = "<turn|>\n";
const GEMMA_GENERATION_PROMPT: &str = "<|turn>model\n";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Message {
    pub role: String,
    pub content: String,
}

pub(crate) fn apply_chat_template(family: &str, messages: Vec<Message>) -> Result<String, Error> {
    render_chat_template(family, messages, true)
}

pub(crate) fn render_chat_template(
    family: &str,
    messages: Vec<Message>,
    starts_history: bool,
) -> Result<String, Error> {
    match family {
        "gemma4" => gemma4(messages, starts_history),
        "qwen35moe" => qwen35moe(messages),
        _ => Err(unsupported_template(family)),
    }
}
pub(crate) fn append_rendered(
    family: &str,
    prompt: &mut String,
    continuation: &str,
    previous_was_assistant: bool,
) -> Result<(), Error> {
    if prompt.is_empty() {
        prompt.push_str(continuation);
        return Ok(());
    }
    match family {
        "gemma4" => {
            let mut generation_suffix = GEMMA_GENERATION_PROMPT;
            let mut continuation = continuation;
            if previous_was_assistant
                && let Some(content) = continuation.strip_prefix(GEMMA_GENERATION_PROMPT)
            {
                // Reopen the final model turn: the prefix was rendered before
                // its next assistant message was known.
                generation_suffix = concat!("<turn|>\n", "<|turn>model\n");
                continuation = content;
            }
            remove_generation_prompt(prompt, generation_suffix, "Gemma")?;
            prompt.push_str(continuation);
            Ok(())
        }
        "qwen35moe" => {
            const GENERATION_PROMPT: &str = "<|im_start|>assistant\n";
            remove_generation_prompt(prompt, GENERATION_PROMPT, "Qwen")?;
            prompt.push_str(continuation);
            Ok(())
        }
        _ => Err(unsupported_template(family)),
    }
}
#[cfg(test)]
pub(crate) fn append_assistant_content(
    family: &str,
    prompt: &mut String,
    content: &str,
    previous_was_assistant: bool,
) -> Result<(), Error> {
    let assistant = render_chat_template(
        family,
        vec![Message {
            role: "assistant".into(),
            content: content.into(),
        }],
        false,
    )?;
    append_rendered(family, prompt, &assistant, previous_was_assistant)
}

pub(crate) fn insert_generation_instructions(
    family: &str,
    prompt: &mut String,
    instructions: &str,
) -> Result<(), Error> {
    let position = match family {
        "gemma4" => prompt
            .strip_suffix(GEMMA_GENERATION_PROMPT)
            .and_then(|history| history.strip_suffix(GEMMA_TURN_END))
            .map(str::len),
        "qwen35moe" => prompt.rfind("<|im_end|>\n<|im_start|>assistant\n"),
        _ => return Err(unsupported_template(family)),
    };
    let Some(position) = position else {
        return Err(Error::State(format!(
            "rendered conversation for model family {family} lacks its generation suffix"
        )));
    };
    prompt.insert_str(position, instructions);
    Ok(())
}
pub(crate) fn terminal_markers(family: &str) -> &'static [&'static str] {
    match family {
        "gemma4" => &["<turn|>", "<eos>", "<|tool_response>"],
        "qwen35moe" => &["<|im_end|>", "<|endoftext|>"],
        _ => &[],
    }
}

fn unsupported_template(family: &str) -> Error {
    Error::BadRequest(format!(
        "unsupported_capability: model family {family} has no chat template"
    ))
}

fn require_generation_prompt(
    prompt: &str,
    generation_prompt: &str,
    family: &str,
) -> Result<(), Error> {
    if prompt.ends_with(generation_prompt) {
        Ok(())
    } else {
        Err(Error::State(format!(
            "rendered {family} conversation lacks its generation prompt"
        )))
    }
}

fn remove_generation_prompt(
    prompt: &mut String,
    generation_prompt: &str,
    family: &str,
) -> Result<(), Error> {
    require_generation_prompt(prompt, generation_prompt, family)?;
    prompt.truncate(prompt.len() - generation_prompt.len());
    Ok(())
}

fn gemma4(messages: Vec<Message>, starts_history: bool) -> Result<String, Error> {
    if messages.is_empty() {
        return Err(Error::BadRequest("messages must not be empty".into()));
    }

    // GGUF's Jinja emits bos_token, but the native tokenizer already adds it.
    let mut prompt = String::new();
    let mut previous_was_assistant = false;
    let mut messages = messages.into_iter().enumerate().peekable();
    while let Some((index, message)) = messages.next() {
        let assistant = message.role == "assistant";
        let role = match message.role.as_str() {
            "assistant" => "model",
            "system" | "user" => message.role.as_str(),
            "developer" if starts_history && index == 0 => "system",
            "developer" => "developer",
            _ => {
                return Err(Error::BadRequest(format!(
                    "unsupported Gemma chat message role {}",
                    message.role
                )));
            }
        };
        if !(assistant && previous_was_assistant) {
            prompt.push_str(GEMMA_TURN_START);
            prompt.push_str(role);
            prompt.push('\n');
        }
        if assistant {
            push_gemma_assistant_content(&mut prompt, &message.content);
        } else {
            prompt.push_str(message.content.trim());
        }
        // The GGUF looks ahead to the next non-tool message. Here every
        // supported message is non-tool, so that is the immediate successor.
        if !assistant
            || !messages
                .peek()
                .is_some_and(|(_, next)| next.role == "assistant")
        {
            prompt.push_str(GEMMA_TURN_END);
        }
        previous_was_assistant = assistant;
    }
    prompt.push_str(GEMMA_GENERATION_PROMPT);
    Ok(prompt)
}

fn push_gemma_assistant_content(prompt: &mut String, content: &str) {
    let start = prompt.len();
    // Match the fixture's strip_thinking: for each part delimited by a
    // channel close, keep only what precedes the first channel opening.
    for part in content.split("<channel|>") {
        let visible = part
            .split_once("<|channel>")
            .map_or(part, |(visible, _)| visible);
        prompt.push_str(if prompt.len() == start {
            visible.trim_start()
        } else {
            visible
        });
    }
    prompt.truncate(start + prompt[start..].trim_end().len());
}

fn qwen35moe(messages: Vec<Message>) -> Result<String, Error> {
    if messages.is_empty() {
        return Err(Error::BadRequest("messages must not be empty".into()));
    }
    if messages
        .iter()
        .any(|message| !matches!(message.role.as_str(), "system" | "user" | "assistant"))
    {
        return Err(Error::BadRequest(
            "Qwen chat supports only system, user, and assistant messages".into(),
        ));
    }

    let mut prompt = String::new();
    for message in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&message.role);
        prompt.push('\n');
        prompt.push_str(&message.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    Ok(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_gemma_template_once_and_maps_roles() {
        let prompt = apply_chat_template(
            "gemma4",
            vec![
                Message {
                    role: "system".into(),
                    content: "\n Be concise. \t".into(),
                },
                Message {
                    role: "user".into(),
                    content: " Hello \n".into(),
                },
                Message {
                    role: "assistant".into(),
                    content: " <|channel>thought\nhidden<channel|>\n Hi  ".into(),
                },
                Message {
                    role: "user".into(),
                    content: "Again".into(),
                },
            ],
        )
        .unwrap();
        assert_eq!(
            prompt,
            "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHello<turn|>\n<|turn>model\nHi<turn|>\n<|turn>user\nAgain<turn|>\n<|turn>model\n"
        );
        assert!(!prompt.contains("<bos>"));
    }

    #[test]
    fn gemma_continuations_match_the_text_template() {
        let message = |role: &str, content: &str| Message {
            role: role.into(),
            content: content.into(),
        };
        let user = message("user", "Hello");
        let first = message(
            "assistant",
            " before <|channel>thought\nhidden<channel|> between <|channel>thought\nalso hidden<channel|> after ",
        );
        let second = message("assistant", " next<|channel>thought\nunfinished ");
        let follow_up = message("user", "Again");
        let third = message("assistant", " <|channel>thought\nhidden<channel|> ");
        let messages = [
            user,
            first,
            second,
            third,
            message("user", "One more."),
            message("developer", "Be brief."),
            follow_up,
        ];
        let expected = "<|turn>user\nHello<turn|>\n<|turn>model\nbefore  between  afternext<turn|>\n<|turn>user\nOne more.<turn|>\n<|turn>developer\nBe brief.<turn|>\n<|turn>user\nAgain<turn|>\n<|turn>model\n";
        assert_eq!(
            apply_chat_template("gemma4", messages.to_vec()).unwrap(),
            expected
        );

        for split in 1..messages.len() {
            let mut prompt = apply_chat_template("gemma4", messages[..split].to_vec()).unwrap();
            let continuation =
                render_chat_template("gemma4", messages[split..].to_vec(), false).unwrap();
            append_rendered(
                "gemma4",
                &mut prompt,
                &continuation,
                messages[split - 1].role == "assistant",
            )
            .unwrap();
            assert_eq!(prompt, expected, "split at {split}");
        }

        let mut prompt = apply_chat_template("gemma4", messages[..1].to_vec()).unwrap();
        for (index, assistant) in messages.iter().enumerate().skip(1).take(3) {
            append_assistant_content("gemma4", &mut prompt, &assistant.content, index > 1).unwrap();
            assert_eq!(
                prompt,
                apply_chat_template("gemma4", messages[..=index].to_vec()).unwrap()
            );
        }
        let continuation = render_chat_template("gemma4", messages[4..].to_vec(), false).unwrap();
        append_rendered("gemma4", &mut prompt, &continuation, true).unwrap();
        assert_eq!(prompt, expected);
        insert_generation_instructions("gemma4", &mut prompt, "\nUse tools.").unwrap();
        assert!(prompt.ends_with("<|turn>user\nAgain\nUse tools.<turn|>\n<|turn>model\n"));
        assert_eq!(
            terminal_markers("gemma4"),
            ["<turn|>", "<eos>", "<|tool_response>"]
        );
    }

    #[test]
    fn gemma_first_developer_message_renders_as_system() {
        let prompt = apply_chat_template(
            "gemma4",
            vec![Message {
                role: "developer".into(),
                content: " Explain briefly. ".into(),
            }],
        )
        .unwrap();
        assert_eq!(
            prompt,
            "<|turn>system\nExplain briefly.<turn|>\n<|turn>model\n"
        );
    }

    #[test]
    fn applies_qwen_template_and_supports_response_continuation() {
        let mut prompt = apply_chat_template(
            "qwen35moe",
            vec![
                Message {
                    role: "system".into(),
                    content: "Be concise.".into(),
                },
                Message {
                    role: "user".into(),
                    content: "Hello".into(),
                },
            ],
        )
        .unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );

        append_assistant_content("qwen35moe", &mut prompt, "Hi", false).unwrap();
        assert!(prompt.ends_with("<|im_start|>assistant\nHi<|im_end|>\n<|im_start|>assistant\n"));
        insert_generation_instructions("qwen35moe", &mut prompt, "\nUse tools.").unwrap();
        assert!(prompt.contains("Hi\nUse tools.<|im_end|>"));
        append_rendered(
            "qwen35moe",
            &mut prompt,
            "<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n",
            true,
        )
        .unwrap();
        assert!(prompt.ends_with("<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n"));
        assert_eq!(
            terminal_markers("qwen35moe"),
            ["<|im_end|>", "<|endoftext|>"]
        );
    }

    #[test]
    fn rejects_unsupported_tool_messages() {
        let error = apply_chat_template(
            "gemma4",
            vec![Message {
                role: "tool".into(),
                content: "result".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(error, Error::BadRequest(_)));
    }
}
