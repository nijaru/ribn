use std::io;

use ribn_text::{GenerationOptions, LocalModelLoad, Message, ProcessorLimits, TextInput};

use crate::output::{display, ready, stream};

pub(crate) fn run(arguments: &[String], usage: &str) -> Result<(), String> {
    let mut options = crate::cli::parse(arguments, usage)?;
    let mut message = Message::user("");
    let role_bytes = if options.raw { 0 } else { message.role.len() };
    let max_text_bytes = ProcessorLimits::default()
        .max_input_bytes
        .checked_sub(role_bytes)
        .ok_or_else(|| "input byte limit cannot hold the chat role".to_owned())?;
    let input_text = crate::input::read(&mut options, max_text_bytes)?;
    let input = if options.raw {
        TextInput::prompt(input_text)
    } else {
        message.content = input_text;
        TextInput::chat(vec![message])
    };

    eprintln!("preparing model (experimental Ribn runtime)");
    let load = LocalModelLoad::resolve(options.model, options.load).map_err(display)?;
    let (mut owner, report) = load.load().map_err(display)?;
    ready(owner.model(), report);

    let generation = GenerationOptions {
        max_output_tokens: options.max_tokens,
        ..GenerationOptions::default()
    };
    let result = stream(owner.model(), input, generation, &mut io::stdout().lock());
    let shutdown = owner.shutdown().map_err(display);
    match (result, shutdown) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Err(error), Err(cleanup)) => Err(format!("{error}; shutdown also failed: {cleanup}")),
    }
}
