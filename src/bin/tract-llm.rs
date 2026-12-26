use std::io::{BufRead, Write, stdin, stdout};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use tract_llm::server::Server;
use tract_llm::{ChatTemplate, Engine, Message, Model, Options, Request, Sampling};

/// Large language models on tract.
#[derive(Parser)]
struct Command {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Chat in the terminal. `/reset` forgets the conversation, an empty line does nothing.
    Chat {
        #[command(flatten)]
        files: Files,
        /// Let the model reason before it answers.
        #[arg(long)]
        think: bool,
    },
    /// Answer once, and tell how fast.
    Ask {
        #[command(flatten)]
        files: Files,
        prompt: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Tokens guessed ahead at most. 0 writes them one by one.
        #[arg(long, default_value_t = 31)]
        guesses: usize,
    },
    /// Serve a page to chat and the API of OpenAI.
    Serve {
        #[command(flatten)]
        files: Files,
        #[arg(long, default_value = "127.0.0.1:8080")]
        listen: String,
    },
    /// Measure how fast a prompt is read and an answer written.
    Bench {
        #[command(flatten)]
        files: Files,
        /// Tokens to read.
        #[arg(long, default_value_t = 512)]
        read: usize,
        /// Tokens to write.
        #[arg(long, default_value_t = 64)]
        write: usize,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// Tell where the time goes, operator by operator, instead.
        #[arg(long)]
        profile: bool,
    },
}

#[derive(Args)]
struct Files {
    /// The model, in the NNEF of tract.
    model: PathBuf,
    /// Its `tokenizer.json`. A `tokenizer_config.json` next to it gives the chat template.
    tokenizer: PathBuf,
    /// All the cores by default.
    #[arg(long)]
    threads: Option<usize>,
    /// Multiply 4-bit weights as floats: slower, and slightly more precise.
    #[arg(long)]
    no_int8: bool,
    /// Memory for the keys and values of past prompts, in MiB.
    #[arg(long, default_value_t = 512)]
    prefix_cache: usize,
}

impl Files {
    fn engine(&self) -> Result<Engine> {
        let start = Instant::now();
        let mut options = Options { int8: !self.no_int8, ..Default::default() };
        options.threads = self.threads.unwrap_or(options.threads);
        let model = Model::load(&self.model, &self.tokenizer, &options)?;
        eprintln!(
            "[loaded in {:.1} s, {} threads]",
            start.elapsed().as_secs_f64(),
            options.threads
        );
        Ok(Engine::with_prefix_cache(model, self.prefix_cache << 20))
    }

    fn template(&self, model: &Model) -> Result<ChatTemplate> {
        let config = self.tokenizer.with_file_name("tokenizer_config.json");
        if config.exists() { ChatTemplate::from_config(config) } else { ChatTemplate::guess(model) }
    }
}

fn chat(files: &Files, think: bool) -> Result<()> {
    let engine = files.engine()?;
    let template = files.template(engine.model())?;
    let mut messages = vec![];
    loop {
        print!("\n> ");
        stdout().flush()?;
        let mut line = String::new();
        if stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            "/reset" => messages.clear(),
            text => {
                messages.push(Message::new("user", text));
                let request = Request::new(template.prompt(&messages, Some(think))?);
                let answer = engine.generate(&request, |text| {
                    print!("{text}");
                    match stdout().flush() {
                        Ok(()) => ControlFlow::Continue(()),
                        Err(_) => ControlFlow::Break(()),
                    }
                })?;
                println!();
                let stats = &answer.stats;
                let read = stats.prompt - stats.reused;
                eprintln!(
                    "[{read} tokens read of {} in {:.2} s, {:.0}/s; {} written, {:.1}/s]",
                    stats.prompt,
                    stats.reading.as_secs_f64(),
                    read as f64 / stats.reading.as_secs_f64(),
                    answer.tokens.len(),
                    answer.tokens.len() as f64 / stats.writing.as_secs_f64(),
                );
                messages.push(Message::new("assistant", answer.text));
            }
        }
    }
}

fn ask(files: &Files, prompt: &str, max_tokens: usize, guesses: usize) -> Result<()> {
    let engine = files.engine()?;
    let template = files.template(engine.model())?;
    let prompt = template.prompt(&[Message::new("user", prompt)], Some(false))?;
    let request = Request { max_tokens, guesses, ..Request::new(prompt) };
    let answer = engine.generate(&request, |text| {
        print!("{text}");
        ControlFlow::Continue(())
    })?;
    println!();
    let (stats, written) = (&answer.stats, answer.tokens.len());
    eprintln!(
        "[{} tokens read, {:.0}/s; {written} written, {:.1}/s; {} guessed, {} right]",
        stats.prompt,
        stats.prompt as f64 / stats.reading.as_secs_f64(),
        written as f64 / stats.writing.as_secs_f64(),
        stats.guessed,
        stats.right,
    );
    Ok(())
}

fn bench(files: &Files, read: usize, write: usize, runs: usize) -> Result<()> {
    let engine = files.engine()?;
    let model = engine.model();
    for run in 0..runs {
        let mut session = tract_llm::Session::new(model)?;
        let prompt: Vec<u32> =
            (0..read).map(|i| (1000 + 7 * i + 131 * run) as u32 % 50000).collect();
        let start = Instant::now();
        let mut scores = session.feed(&prompt)?;
        let reading = start.elapsed().as_secs_f64();
        let mut sampler = tract_llm::sampler::Sampler::new(&Sampling::default());
        let start = Instant::now();
        for _ in 0..write {
            let token = sampler.sample(&mut scores, &[]).unwrap_or(0);
            scores = session.feed(&[token])?;
        }
        let writing = start.elapsed().as_secs_f64();
        println!(
            "read {read}: {:.1} tokens/s, write {write}: {:.1} tokens/s",
            read as f64 / reading,
            write as f64 / writing
        );
    }
    Ok(())
}

fn profile(files: &Files, read: usize, write: usize) -> Result<()> {
    let engine = files.engine()?;
    let mut session = tract_llm::Session::new(engine.model())?;
    let prompt: Vec<u32> = (0..read as u32).map(|i| 1000 + 7 * i).collect();
    session.profile(&prompt)?;
    session.truncate(0);
    let reading = session.profile(&prompt)?;
    let mut writing: Vec<(String, std::time::Duration, usize)> = vec![];
    for token in 0..write as u32 {
        for (op, time, n) in session.profile(&[1000 + token])? {
            match writing.iter_mut().find(|w| w.0 == op) {
                Some(w) => (w.1, w.2) = (w.1 + time / write as u32, n),
                None => writing.push((op, time / write as u32, n)),
            }
        }
    }
    writing.sort_by_key(|w| std::cmp::Reverse(w.1));
    for (what, times) in [("reading", reading), ("writing one token", writing)] {
        let total: f64 = times.iter().map(|t| t.1.as_secs_f64()).sum();
        println!("{what}: {:.1} ms", total * 1e3);
        for (op, time, n) in times.iter().take(16) {
            let time = time.as_secs_f64();
            println!("{:9.2} ms {:4.1} % {n:5} x {op}", time * 1e3, time / total * 100.);
        }
    }
    Ok(())
}

fn serve(files: &Files, listen: &str) -> Result<()> {
    let engine = files.engine()?;
    let template = files.template(engine.model())?;
    let name = files.model.file_name().unwrap_or_default().to_string_lossy();
    let name = name.split(".nnef").next().unwrap_or_default().to_string();
    let router = Server::new(engine, template, name).router();
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(listen).await?;
        eprintln!("[http://{}]", listener.local_addr()?);
        Ok(axum::serve(listener, router).await?)
    })
}

fn main() -> Result<()> {
    match Command::parse().action {
        Action::Chat { files, think } => chat(&files, think),
        Action::Ask { files, prompt, max_tokens, guesses } => {
            ask(&files, &prompt, max_tokens, guesses)
        }
        Action::Serve { files, listen } => serve(&files, &listen),
        Action::Bench { files, read, write, profile: true, .. } => profile(&files, read, write),
        Action::Bench { files, read, write, runs, .. } => bench(&files, read, write, runs),
    }
}
