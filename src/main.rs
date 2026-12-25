//! Command line interface.

use std::{
    io::{self, BufRead, IsTerminal, Read, Write},
    net::{IpAddr, SocketAddr},
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use nt2::{
    chat::{ChatTokenizer, Effort},
    container::Container,
    cpu::CpuEngine,
    draft::DraftWeights,
    metal::{FEW, MetalEngine},
    output::{Event, OutputParser},
    server,
    session::{Finish, Request, Session, Stats},
};
use serde_json::{Value, json};

const WEIGHTS: &str = "neutrino-2-mac.weights";
const DRAFT: &str = "neutrino-2-draft-mac-v4.weights";

/// Runs Neutrino-2 natively on Apple silicon. Powered by Neutrino, Fermion Research.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// Directory with the weights, tokenizer.json and chat_template.jinja
    /// [default: ~/models/neutrino-2].
    #[arg(long, short, env = "NT2_MODEL", global = true)]
    model: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Interactive conversation.
    Chat {
        #[command(flatten)]
        options: GenerationArgs,
        /// System prompt.
        #[arg(long)]
        system: Option<String>,
    },
    /// Answers one prompt and prints statistics to stderr.
    Generate {
        #[command(flatten)]
        options: GenerationArgs,
        #[arg(long)]
        system: Option<String>,
        /// The prompt; read from stdin if missing.
        prompt: Option<String>,
    },
    /// OpenAI-compatible HTTP server.
    Serve {
        #[command(flatten)]
        options: GenerationArgs,
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,
        #[arg(long, default_value_t = 9931)]
        port: u16,
        /// Requires clients to send this key as a bearer token.
        #[arg(long, env = "NT2_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
    },
    /// Checks the model files and the GPU.
    Info,
    /// Prompt and decode speed on synthetic tokens.
    Bench {
        #[arg(long, default_value_t = 1024)]
        prompt: usize,
        #[arg(long, default_value_t = 64)]
        decode: usize,
        /// Tokens evaluated per decoding step, as in the verification of drafted tokens.
        #[arg(long, default_value_t = 1)]
        rows: usize,
        /// Also reports GPU time per stage, from a separate slower run.
        #[arg(long)]
        profile: bool,
    },
    /// Greedy continuation of raw token ids, for parity checks.
    Ids {
        /// Uses the slow CPU reference engine instead of Metal.
        #[arg(long)]
        cpu: bool,
        #[arg(long, value_parser = parse_context, default_value = "4k")]
        ctx: usize,
        /// Evaluates the prompt in pieces of this many tokens.
        #[arg(long, default_value_t = usize::MAX)]
        chunk: usize,
        /// Comma-separated prompt token ids.
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(long, default_value_t = 8)]
        max_new: usize,
        /// Writes the logits after the prompt as raw little-endian f32.
        #[arg(long)]
        dump_logits: Option<PathBuf>,
    },
    /// Prompt token ids for a JSON request with `messages` and optional `tools`, from stdin.
    Encode {
        #[arg(long, value_enum, default_value_t)]
        effort: Effort,
    },
}

#[derive(Args, Clone)]
struct GenerationArgs {
    /// How much the model thinks before it answers.
    #[arg(long, value_enum, default_value_t)]
    effort: Effort,
    /// Most tokens per answer, including thinking.
    #[arg(long, default_value_t = 16384)]
    max_new: usize,
    /// Context size in tokens, such as 32k or 131k. Uses about 32 MB per 1k.
    #[arg(long, value_parser = parse_context, default_value = "128k")]
    ctx: usize,
    /// 0 always picks the most likely token.
    #[arg(long, default_value_t = 0.6)]
    temperature: f32,
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// Draft head for speculative decoding, which makes answers faster but does not change them
    /// [default: neutrino-2-draft-mac-v4.weights in the model directory or in
    /// ../neutrino-2-draft, if there is one].
    #[arg(long, env = "NT2_DRAFT")]
    draft: Option<PathBuf>,
    /// Decodes without the draft head.
    #[arg(long)]
    no_draft: bool,
    /// Makes sampling repeatable.
    #[arg(long)]
    seed: Option<u64>,
}

/// Parses a token count with an optional `k` suffix.
fn parse_context(text: &str) -> Result<usize, String> {
    let (digits, unit) = match text.strip_suffix(['k', 'K']) {
        Some(digits) => (digits, 1024),
        None => (text, 1),
    };
    let tokens = digits.parse::<usize>().ok().and_then(|n| n.checked_mul(unit));
    // The model was built for at most 1M positions.
    tokens.filter(|n| (1..=1 << 20).contains(n)).ok_or_else(|| "expected 1 to 1024k".to_owned())
}

impl GenerationArgs {
    fn open_draft(&self, model: &Path) -> Result<Option<DraftWeights>> {
        if self.no_draft {
            return Ok(None);
        }
        let places = [model.join(DRAFT), model.join("../neutrino-2-draft").join(DRAFT)];
        let found = || places.into_iter().find(|path| path.exists());
        self.draft.clone().or_else(found).map(|path| DraftWeights::open(&path)).transpose()
    }

    fn engine<'a>(
        &self,
        container: &'a Container,
        draft: Option<&'a DraftWeights>,
    ) -> Result<MetalEngine<'a>> {
        let mut engine = MetalEngine::new(container, self.ctx)?;
        if let Some(draft) = draft {
            engine.attach_draft(draft)?;
        }
        Ok(engine)
    }

    fn request(&self, tokenizer: &ChatTokenizer, messages: &[Value]) -> Result<Request> {
        Ok(Request {
            prompt: tokenizer.encode_chat(messages, &[], self.effort)?,
            max_new: self.max_new,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            thinking_budget: self.effort.thinking_budget(self.max_new),
            has_tools: false,
        })
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let model = match cli.model {
        Some(path) => path,
        None => std::env::home_dir()
            .context("no home directory; use --model")?
            .join("models/neutrino-2"),
    };
    let open = || Container::open(&model.join(WEIGHTS));
    match cli.command {
        Command::Chat { options, system } => {
            let (container, tokenizer) = (open()?, ChatTokenizer::load(&model)?);
            let draft = options.open_draft(&model)?;
            let engine = options.engine(&container, draft.as_ref())?;
            let mut session = Session::new(engine, &tokenizer)?;
            chat(&mut session, &tokenizer, options, system)
        }
        Command::Generate { options, system, prompt } => {
            let prompt = match prompt {
                Some(prompt) => prompt,
                None => io::read_to_string(io::stdin().lock())?,
            };
            let (container, tokenizer) = (open()?, ChatTokenizer::load(&model)?);
            let draft = options.open_draft(&model)?;
            let engine = options.engine(&container, draft.as_ref())?;
            let mut session = Session::new(engine, &tokenizer)?;
            let mut messages = system_message(system);
            messages.push(json!({"role": "user", "content": prompt}));
            let request = options.request(&tokenizer, &messages)?;
            let (_, stats) = answer(&mut session, &tokenizer, &request)?;
            eprintln!("{}", describe(&stats));
            Ok(())
        }
        Command::Serve { options, host, port, api_key } => {
            if !host.is_loopback() && api_key.is_none() {
                bail!("set --api-key to listen on {host}, which other machines can reach");
            }
            let (container, tokenizer) = (open()?, Arc::new(ChatTokenizer::load(&model)?));
            let draft = options.open_draft(&model)?;
            let engine = options.engine(&container, draft.as_ref())?;
            let mut session = Session::new(engine, &tokenizer)?;
            let defaults = server::Defaults {
                max_new: options.max_new,
                temperature: options.temperature,
                top_p: options.top_p,
                effort: options.effort,
            };
            println!("{} Neutrino-2, powered by Neutrino, Fermion Research", server::timestamp());
            server::serve(&mut session, tokenizer, SocketAddr::new(host, port), defaults, api_key)
        }
        Command::Info => info(&model),
        Command::Bench { prompt, decode, rows, profile } => {
            bench(&open()?, prompt, decode, rows.max(1), profile)
        }
        Command::Ids { cpu, ctx, chunk, ids, max_new, dump_logits } => {
            let container = open()?;
            let step: Step = if cpu {
                let mut engine = CpuEngine::new(&container)?;
                Box::new(move |ids| {
                    let mut hidden = None;
                    for &id in ids {
                        hidden = Some(engine.step(id));
                    }
                    Ok(engine.logits(&hidden.context("no tokens")?))
                })
            } else {
                let mut engine = MetalEngine::new(&container, ctx)?;
                Box::new(move |ids| Ok(engine.forward(ids)?.to_vec()))
            };
            continue_ids(step, &ids, chunk, max_new, dump_logits.as_deref())
        }
        Command::Encode { effort } => {
            let mut text = String::new();
            io::stdin().lock().read_to_string(&mut text)?;
            let body: Value = serde_json::from_str(&text).context("stdin is not JSON")?;
            let list = |name: &str| body[name].as_array().cloned().unwrap_or_default();
            let tokenizer = ChatTokenizer::load(&model)?;
            let ids = tokenizer.encode_chat(&list("messages"), &list("tools"), effort)?;
            println!("{}", serde_json::to_string(&ids)?);
            Ok(())
        }
    }
}

fn system_message(system: Option<String>) -> Vec<Value> {
    system.map(|text| json!({"role": "system", "content": text})).into_iter().collect()
}

fn describe(stats: &Stats) -> String {
    let fresh = stats.prompt_tokens - stats.cached_tokens;
    let rate = |tokens: usize, seconds: f64| tokens as f64 / seconds.max(1e-9);
    let limit = if stats.finish == Finish::Length { ", stopped at the token limit" } else { "" };
    let guesses = match stats.guessed_tokens {
        0 => String::new(),
        n => format!(", {} of {n} guesses right", stats.accepted_tokens),
    };
    format!(
        "[prompt {} tokens ({} cached) at {:.0} tok/s; answer {} tokens at {:.1} tok/s{guesses}{limit}]",
        stats.prompt_tokens,
        stats.cached_tokens,
        rate(fresh, stats.prompt_seconds),
        stats.new_tokens,
        rate(stats.new_tokens, stats.decode_seconds),
    )
}

/// Generates and prints an answer: thinking goes to stderr, dimmed. Returns the answer as an
/// assistant message.
fn answer(
    session: &mut Session,
    tokenizer: &ChatTokenizer,
    request: &Request,
) -> Result<(Value, Stats)> {
    let mut parser = OutputParser::new(tokenizer, &request.prompt, Vec::new());
    let dim = io::stderr().is_terminal();
    let (mut thinking, mut text) = (String::new(), String::new());
    let mut print = |events: Vec<Event>| -> Result<()> {
        for event in events {
            match event {
                Event::Thinking(part) => {
                    if dim {
                        eprint!("\x1b[2m{part}\x1b[0m");
                    }
                    thinking.push_str(&part);
                }
                Event::Text(part) => {
                    if text.is_empty() && !thinking.is_empty() && dim {
                        eprintln!("\n");
                    }
                    print!("{part}");
                    io::stdout().flush()?;
                    text.push_str(&part);
                }
                // Not reachable without tools in the prompt, but the model may still try.
                Event::ToolCall { name, arguments } => println!("[tool call: {name} {arguments}]"),
            }
        }
        Ok(())
    };
    let mut failure = None;
    let stats = session.generate(request, |token, visible| {
        let shown = if visible { parser.push(token).and_then(&mut print) } else { Ok(()) };
        match shown {
            Ok(()) => ControlFlow::Continue(()),
            Err(error) => {
                failure = Some(error);
                ControlFlow::Break(())
            }
        }
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    print(parser.finish()?)?;
    println!();
    let mut message = json!({"role": "assistant", "content": text});
    if !thinking.is_empty() {
        message["reasoning_content"] = thinking.into();
    }
    Ok((message, stats))
}

fn chat(
    session: &mut Session,
    tokenizer: &ChatTokenizer,
    mut options: GenerationArgs,
    system: Option<String>,
) -> Result<()> {
    println!("Neutrino-2, powered by Neutrino, Fermion Research");
    println!("Commands: /reset, /effort LEVEL, /exit");
    let fresh = system_message(system);
    let mut messages = fresh.clone();
    let mut lines = io::stdin().lock().lines();
    loop {
        print!("\n> ");
        io::stdout().flush()?;
        let Some(line) = lines.next().transpose()? else { return Ok(()) };
        let line = line.trim();
        match line.split_once(' ').unwrap_or((line, "")) {
            ("", _) => continue,
            ("/exit" | "/quit", _) => return Ok(()),
            ("/reset", _) => {
                messages.clone_from(&fresh);
                println!("Started a new conversation.");
                continue;
            }
            ("/effort", level) => {
                match Effort::parse(level.trim()) {
                    Some(effort) => options.effort = effort,
                    None => println!("Levels: none, minimal, low, medium, high, max"),
                }
                continue;
            }
            (command, _) if command.starts_with('/') && !command[1..].contains('/') => {
                println!("Unknown command {command}");
                continue;
            }
            _ => {}
        }
        messages.push(json!({"role": "user", "content": line}));
        let result = options
            .request(tokenizer, &messages)
            .and_then(|request| answer(session, tokenizer, &request));
        match result {
            Ok((message, stats)) => {
                eprintln!("{}", describe(&stats));
                messages.push(message);
            }
            Err(error) => {
                messages.pop();
                eprintln!("error: {error:#}");
            }
        }
    }
}

fn info(model: &Path) -> Result<()> {
    let container = Container::open(&model.join(WEIGHTS))?;
    let config = &container.config;
    let gigabytes = |bytes: usize| bytes as f64 / 1e9;
    println!("model      {}", model.display());
    println!(
        "weights    {:.2} GB, {} tensors",
        gigabytes(container.bytes().len()),
        container.entries().count()
    );
    println!(
        "layers     {} ({} passes per token), hidden size {}, {} experts",
        config.num_hidden_layers,
        config.passes().len(),
        config.hidden_size,
        config.n_routed_experts
    );
    let tokenizer = ChatTokenizer::load(model)?;
    let prompt =
        tokenizer.encode_chat(&[json!({"role": "user", "content": "Hi"})], &[], Effort::None)?;
    println!("tokenizer  ok");
    let mut engine = MetalEngine::new(&container, 1024)?;
    let logits = engine.forward(&prompt)?;
    if !logits.iter().all(|x| x.is_finite()) {
        bail!("the GPU produced invalid numbers");
    }
    println!("GPU        {}, ok", engine.device_name());
    println!(
        "licence    Fermion Community License 1.1 (weights); powered by Neutrino, Fermion Research"
    );
    Ok(())
}

fn bench(
    container: &Container,
    prompt: usize,
    decode: usize,
    rows: usize,
    profile: bool,
) -> Result<()> {
    let mut engine = MetalEngine::new(container, prompt + decode * rows)?;
    let tokens: Vec<u32> = (0..prompt as u32).map(|i| 1000 + i * 7919 % 50_000).collect();
    let phases = |engine: &mut MetalEngine,
                  report: &mut dyn FnMut(&mut MetalEngine, &str, usize, f64)| {
        engine.reset();
        let start = Instant::now();
        engine.forward(&tokens)?;
        report(engine, "prompt", prompt, start.elapsed().as_secs_f64());
        let start = Instant::now();
        for i in 0..decode as u32 {
            let step: Vec<u32> = (0..rows as u32).map(|r| 2000 + i * 13 + r * 997).collect();
            if rows <= FEW {
                engine.verify(&step)?;
            } else {
                engine.forward(&step)?;
            }
        }
        report(engine, "decode", decode, start.elapsed().as_secs_f64());
        anyhow::Ok(())
    };
    let mut gpu_before = 0.0;
    phases(&mut engine, &mut |engine, name, tokens, seconds| {
        let gpu = engine.gpu_seconds() - gpu_before;
        gpu_before = engine.gpu_seconds();
        let rate = tokens as f64 / seconds;
        println!(
            "{name}: {tokens} steps, {rate:.1}/s, {:.2} ms each, GPU busy {:.0}%",
            1e3 / rate,
            100.0 * gpu / seconds
        );
    })?;
    if profile {
        engine.restart_profile();
        phases(&mut engine, &mut |engine, name, tokens, _| {
            println!("{name}, GPU ms per step:");
            let mut stages: Vec<_> = engine.restart_profile().into_iter().flatten().collect();
            stages.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (stage, seconds) in stages {
                println!("  {stage:<14}{:.3}", seconds * 1e3 / tokens as f64);
            }
        })?;
    }
    Ok(())
}

/// Evaluates tokens and returns the logits after the last one.
type Step<'a> = Box<dyn FnMut(&[u32]) -> Result<Vec<f32>> + 'a>;

fn continue_ids(
    mut step: Step,
    ids: &[u32],
    chunk: usize,
    max_new: usize,
    dump: Option<&Path>,
) -> Result<()> {
    let start = Instant::now();
    let mut logits = Vec::new();
    for piece in ids.chunks(chunk.max(1)) {
        logits = step(piece)?;
    }
    eprintln!("prompt: {} tokens in {:.2?}", ids.len(), start.elapsed());
    if let Some(path) = dump {
        let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
    }
    let start = Instant::now();
    for _ in 0..max_new {
        let best = (0u32..).zip(&logits).max_by(|a, b| a.1.total_cmp(b.1));
        let (id, value) = best.context("empty logits")?;
        println!("{id} {value}");
        logits = step(&[id])?;
    }
    if max_new > 0 {
        let rate = max_new as f64 / start.elapsed().as_secs_f64();
        eprintln!("decode: {max_new} tokens at {rate:.1} tok/s");
    }
    Ok(())
}
