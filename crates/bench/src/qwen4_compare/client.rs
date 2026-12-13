//! What a load is measured with: the client that sends a start's requests and reads its figures.

use super::*;

/// What a load is measured with.
pub(super) struct Client {
    api: HttpEndpoint,
    metrics: HttpEndpoint,
    template: ServerTemplate,
    /// Where the server writes its clock's marks, and how far it was read.
    clock: PathBuf,
    read: u64,
}

impl Client {
    pub(super) fn new(launched: &Launched, dir: &Path) -> Self {
        Self {
            api: HttpEndpoint::with_timeout(&launched.base, Some(Duration::from_secs(1800))).as_recorded(true),
            metrics: HttpEndpoint::with_timeout(&launched.metrics, Some(Duration::from_secs(30))),
            template: ServerTemplate::new(&launched.base),
            clock: dir.join("server.log.err"),
            read: 0,
        }
    }

    /// The server's metrics now; empty when the read fails.
    fn counters(&self) -> Metrics {
        self.metrics.get_text("/metrics").map(|text| Metrics::parse(&text)).unwrap_or_default()
    }

    /// GitHub #829: what `phase` drafted since `before`, kept on the start.
    fn count_drafts(&self, start: &mut Start, what: &str, before: &Metrics) {
        if start.drafting == Drafting::Off {
            return;
        }
        start.drafted.extend(Drafted::between(what, before, &self.counters()));
    }

    /// What the server wrote on its standard error since the last call.
    fn written_since(&mut self) -> String {
        let (text, read) = crate::round_arms::read_from(&self.clock, self.read);
        self.read = read;
        text
    }

    /// One request with nothing beside it, as its client timed it, what the
    /// server wrote of it, and the sha256 of its answer ([`answer_sha256`]).
    fn alone(&mut self, request: &Request, sampling: Option<Sampling>) -> Result<(Outcome, Timed, String, String), String> {
        self.written_since();
        let sent_us = unix_us();
        let mut calls = Vec::new();
        let outcome = self.api.clone().with_sampling(sampling).complete_seen(request, &mut |chunk, _| tool_calls_in(chunk, &mut calls))?;
        let sha256 = answer_sha256(&outcome, &calls);
        let at = |ms: f64| sent_us + (ms * 1000.0) as u64;
        let last = outcome.token_times_ms.last().copied().unwrap_or(outcome.ttft_ms);
        let timed = Timed { sent_us, first_us: at(outcome.ttft_ms), last_us: at(last), tokens: outcome.n_tokens };
        // The end of a request is marked after its last chunk left.
        let (mut log, asked) = (self.written_since(), std::time::Instant::now());
        while log.contains("ignis chain timing ") && !log.contains("\"done\"") && asked.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
            log.push_str(&self.written_since());
        }
        Ok((outcome, timed, log, sha256))
    }

    pub(super) fn measure(&mut self, opts: &Options, agent: &[Request], start: &mut Start, long: &mut LongPrompts) {
        // A cold server's first request pays one-off costs.
        let _ = self.api.complete(&chat("warm-up".to_string(), one_message("Say hello."), 16));
        self.write_alone(opts, start);
        self.write_together(opts, start);
        self.first_tokens(opts, start, long);
        self.agent(agent, start);
        // A load that takes a drafter and drafts nothing is not measuring it.
        if start.drafting != Drafting::Off {
            let drafted = self.metrics.get_text("/metrics").ok().and_then(|text| Metrics::parse(&text).speculative()).map_or(0.0, |s| s.drafted);
            if drafted <= 0.0 {
                start.errors.push(format!("the load drafted nothing with {}", start.drafting.name()));
            }
        }
    }

    fn write_alone(&mut self, opts: &Options, start: &mut Start) {
        for kind in WRITTEN {
            let mut outcomes = Vec::new();
            let before = self.counters();
            for variant in 0..opts.samples {
                match self.alone(&chat(format!("{kind}-{variant}"), written(kind, variant), opts.reply_tokens), None) {
                    Ok((outcome, timed, log, sha256)) => {
                        note(&mut start.writing, chain_budget::writing(&chain_budget::marks_in(&log), &timed), &mut start.no_budget);
                        start.answers.push(Answer { request: format!("{kind} {}", variant + 1), sha256, tokens: outcome.n_tokens });
                        outcomes.push(outcome);
                    }
                    Err(e) => start.errors.push(format!("writing {kind}: {}", status_of(&e))),
                }
            }
            self.count_drafts(start, kind, &before);
            push(start, format!("writing {kind}"), Unit::TokensPerSecond, speed(&outcomes));
        }
    }

    /// Each count of requests at once, at temperature 0 and 1: as many
    /// rounds of that many as make every kind of text a quarter of them (two
    /// rounds of 2, four of 3, one of 4 or 8), the tokens over the rounds'
    /// time, so that the counts write the same mix.
    fn write_together(&mut self, opts: &Options, start: &mut Start) {
        let warm = Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, base_seed: 817 };
        for &n in &opts.at_once {
            let rounds = WRITTEN.len() / gcd(n, WRITTEN.len());
            for (temperature, sampling) in [(0, None), (1, Some(warm))] {
                let (mut tokens, mut seconds) = (0.0, 0.0);
                let before = self.counters();
                for round in 0..rounds {
                    // Texts that no request alone was answered to.
                    let asked: Vec<Request> = (round * n..(round + 1) * n)
                        .map(|i| chat(format!("together-{i}"), written(WRITTEN[i % WRITTEN.len()], opts.samples + i), opts.reply_tokens))
                        .collect();
                    match self.together(&asked, sampling) {
                        Ok(outcomes) => {
                            let (t, s) = written_together(&outcomes);
                            (tokens, seconds) = (tokens + t, seconds + s);
                        }
                        Err(e) => start.errors.push(format!("writing, {n} at once: {}", status_of(&e))),
                    }
                }
                if temperature == 0 {
                    self.count_drafts(start, &format!("{n} requests at once"), &before);
                }
                let value = (tokens > 0.0 && seconds > 0.0).then(|| tokens / seconds);
                push(start, format!("writing, {n} requests at once, temperature {temperature}"), Unit::TokensPerSecond, value);
            }
        }
    }

    fn together(&self, asked: &[Request], sampling: Option<Sampling>) -> Result<Vec<Outcome>, String> {
        let api = self.api.clone().with_sampling(sampling);
        std::thread::scope(|scope| {
            let sent: Vec<_> = asked.iter().map(|request| scope.spawn(|| api.complete(request))).collect();
            sent.into_iter().map(|s| s.join().expect("a request's thread")).collect()
        })
    }

    fn first_tokens(&mut self, opts: &Options, start: &mut Start, long: &mut LongPrompts) {
        let mut short = Vec::new();
        for i in 0..opts.samples {
            match self.alone(&chat(format!("short-{i}"), one_message(&format!("Say hello to guest {i}.")), 8), None) {
                Ok((outcome, timed, log, sha256)) => {
                    note(&mut start.short, chain_budget::reading(&chain_budget::marks_in(&log), &timed), &mut start.no_budget);
                    start.answers.push(Answer { request: format!("short prompt {}", i + 1), sha256, tokens: outcome.n_tokens });
                    short.push(outcome.ttft_ms);
                }
                Err(e) => start.errors.push(format!("a short prompt: {}", status_of(&e))),
            }
        }
        push(start, "first token of a short prompt".to_string(), Unit::Seconds, median(&short).map(|ms| ms / 1000.0));

        let asked = served(opts);
        let Cut { served: sets, reading, .. } = match long.cut(opts, &self.template) {
            Ok(cut) => cut,
            Err(e) => return start.errors.push(format!("the long prompts could not be made to length: {e}")),
        };
        // GitHub #947: the expert bytes each length's prompts alone moved, and their tokens read;
        // GitHub #951: and how their chunks ran.
        let mut moved: Vec<(u32, u64, u64, Option<PromptGraphs>)> = Vec::new();
        for (&(at_once, tokens, _), set) in asked.iter().zip(sets) {
            let how = if at_once > 1 { format!("{at_once} requests at once") } else { "one request".to_string() };
            let set = match set {
                Ok(set) => set,
                Err(e) => {
                    start.errors.push(format!("first token of {tokens} tokens, {how}: no prompt could be made to length: {e}"));
                    continue;
                }
            };
            let requests: Vec<Request> = set.prompts.iter().enumerate().map(|(i, p)| chat(format!("long-{tokens}-{at_once}-{i}"), one_message(p), 8)).collect();
            let outcomes: Result<Vec<Outcome>, String> = if at_once > 1 {
                self.together(&requests, None)
            } else {
                requests.iter().enumerate().map(|(i, request)| {
                    let before = self.counters();
                    let (outcome, timed, log, sha256) = self.alone(request, None)?;
                    let after = self.counters();
                    if let Some(bytes) = prefill_bytes(&before, &after) {
                        let graphs = crate::small_card::graphs_between(Some(&before), Some(&after));
                        match moved.iter_mut().find(|m| m.0 == tokens) {
                            Some(m) => (m.1, m.2, m.3) = (m.1 + bytes, m.2 + read_tokens(&outcome), m.3.zip(graphs).map(|(a, b)| a.plus(b))),
                            None => moved.push((tokens, bytes, read_tokens(&outcome), graphs)),
                        }
                    }
                    if tokens == opts.long_tokens {
                        note(&mut start.reading, chain_budget::reading(&chain_budget::marks_in(&log), &timed), &mut start.no_budget);
                    }
                    start.answers.push(Answer { request: format!("{tokens}-token prompt {}", i + 1), sha256, tokens: outcome.n_tokens });
                    Ok(outcome)
                }).collect()
            };
            match outcomes {
                Ok(outcomes) if outcomes.iter().any(|o| o.cached_prompt_tokens.unwrap_or(0) > 0) => {
                    start.errors.push(format!("first token of {tokens} tokens, {how}: part of the prompt was not read again"));
                }
                Ok(outcomes) => {
                    let times: Vec<f64> = outcomes.iter().map(|o| o.ttft_ms / 1000.0).collect();
                    push(start, format!("first token of {tokens} tokens, {how}"), Unit::Seconds, median(&times));
                }
                Err(e) => start.errors.push(format!("first token of {tokens} tokens, {how}: {}", status_of(&e))),
            }
        }
        for (tokens, expert_bytes, read, graphs) in moved {
            start.moved.push(Moved { what: format!("{}-token prompts alone", super::tables::grouped(u64::from(tokens))), expert_bytes, tokens: read, graphs });
        }
        match reading {
            Some(Ok(set)) => self.while_reading(opts, start, &set.prompts[0]),
            Some(Err(e)) => start.errors.push(format!("while {} tokens are read: no prompt could be made to length: {e}", opts.longest_tokens)),
            None => {}
        }
    }

    /// GitHub #832: what another request waits while a lane reads a long
    /// prompt. `long` is sent alone, and a short request (a code answer of
    /// the run's length) [`Options::reading_head_start`] after it, while it
    /// is read; the short one's first token and the longest wait between its
    /// tokens are the figures. Nothing is timed when the long prompt's first
    /// token came before the short request was sent, or part of it was not
    /// read again.
    fn while_reading(&self, opts: &Options, start: &mut Start, long: &str) {
        let tokens = opts.longest_tokens;
        let what = format!("while {tokens} tokens are read");
        let long = chat(format!("reading-{tokens}"), one_message(long), 8);
        let short = chat("reading-short".to_string(), written("code", opts.samples + 100), opts.reply_tokens);
        let api = &self.api;
        let (long, short, head_ms) = std::thread::scope(|scope| {
            let sent = std::time::Instant::now();
            let reading = scope.spawn(|| api.complete(&long));
            std::thread::sleep(opts.reading_head_start);
            let head_ms = sent.elapsed().as_secs_f64() * 1000.0;
            let short = api.complete(&short);
            (reading.join().expect("the long prompt's thread"), short, head_ms)
        });
        let (long, short) = match (long, short) {
            (Ok(long), Ok(short)) => (long, short),
            (Err(e), _) | (_, Err(e)) => return start.errors.push(format!("{what}: {}", status_of(&e))),
        };
        if long.cached_prompt_tokens.unwrap_or(0) > 0 {
            return start.errors.push(format!("{what}: part of the {tokens}-token prompt was not read again"));
        }
        if long.ttft_ms <= head_ms {
            return start.errors.push(format!("{what}: the {tokens}-token prompt was read before the short request was sent"));
        }
        let gap = short.token_times_ms.windows(2).map(|w| w[1] - w[0]).reduce(f64::max);
        if gap.is_none() {
            start.errors.push(format!("{what}: the short request wrote one token"));
        }
        push(start, format!("first token of a short request {what}"), Unit::Seconds, Some(short.ttft_ms / 1000.0));
        push(start, format!("longest wait between a short request's tokens {what}"), Unit::Seconds, gap.map(|ms| ms / 1000.0));
    }

    /// The recorded agent requests, each alone, at temperature 0 then 1. An
    /// agent's answer is mostly a tool call, which the server sends whole at its
    /// end and the client times as no token, so the answers are written at the
    /// server's clock, from its first token to its end (GitHub #817); a build
    /// without the clock does not say how fast it writes them.
    fn agent(&mut self, requests: &[Request], start: &mut Start) {
        let warm = Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, base_seed: 811 };
        for (temperature, sampling) in [(0, None), (1, Some(warm))] {
            let mut outcomes: Vec<Outcome> = Vec::new();
            let (mut tokens, mut us, mut clocked) = (0.0, 0u64, true);
            let before = self.counters();
            for (i, request) in requests.iter().enumerate() {
                match self.alone(request, sampling) {
                    Ok((outcome, _, log, sha256)) => {
                        match chain_budget::writing_us(&chain_budget::marks_in(&log)) {
                            Ok(span) => (tokens, us) = (tokens + f64::from(outcome.n_tokens.saturating_sub(1)), us + span),
                            Err(_) => clocked = false,
                        }
                        if temperature == 0 {
                            start.answers.push(Answer { request: format!("agent request {}", i + 1), sha256, tokens: outcome.n_tokens });
                        }
                        outcomes.push(outcome);
                    }
                    Err(e) => start.errors.push(format!("agent request {}: {}", request.id, status_of(&e))),
                }
            }
            if temperature == 0 {
                self.count_drafts(start, "agent requests", &before);
                // GitHub #947: what the recorded requests' prompts moved, beside the long prompts'.
                let after = self.counters();
                if let Some(expert_bytes) = prefill_bytes(&before, &after).filter(|_| !outcomes.is_empty()) {
                    let tokens = outcomes.iter().map(read_tokens).sum();
                    let graphs = crate::small_card::graphs_between(Some(&before), Some(&after));
                    start.moved.push(Moved { what: "agent requests".to_string(), expert_bytes, tokens, graphs });
                }
            }
            let writing = (clocked && us > 0 && tokens > 0.0).then(|| tokens * 1e6 / us as f64);
            // A name of its own: a record saved before #817 holds the client's span under the old one.
            push(start, format!("writing, agent requests by the server's clock, temperature {temperature}"), Unit::TokensPerSecond, writing);
            let times: Vec<f64> = outcomes.iter().map(|o| o.ttft_ms / 1000.0).collect();
            // The second pass sends the prompts the first one left behind.
            let measure = match temperature {
                0 => "first token, agent requests".to_string(),
                _ => "first token, agent requests sent again, their prompts reused".to_string(),
            };
            push(start, measure, Unit::Seconds, median(&times));
        }
    }
}

/// GitHub #947: the expert bytes the server's prefill copied host to device
/// between two readings of its counters; `None` where they have none.
fn prefill_bytes(before: &Metrics, after: &Metrics) -> Option<u64> {
    crate::small_card::expert_between(Some(before), Some(after), crate::small_card::ExpertPhase::Prefill).map(|moved| moved.bytes_moved)
}

/// The prompt tokens a request's server read: its prompt less what it served
/// from prompts read before.
fn read_tokens(outcome: &Outcome) -> u64 {
    u64::from(outcome.prompt_tokens.unwrap_or(0).saturating_sub(outcome.cached_prompt_tokens.unwrap_or(0)))
}

/// The long prompts a start sends, (requests at once, the prompt's tokens,
/// how often): a prompt of `--long-tokens` alone `--samples` times and as
/// many at once as the most of `--at-once`, and one of `--longest-tokens`
/// alone where it names one.
fn served(opts: &Options) -> Vec<(usize, u32, usize)> {
    let mut asked = vec![(1, opts.long_tokens, opts.samples), (opts.most_at_once(), opts.long_tokens, 1)];
    if opts.longest_tokens > 0 {
        asked.push((1, opts.longest_tokens, 1));
    }
    asked
}

/// GitHub #947: a run's long prompts, cut once, by the first start's server
/// that asks, in one run of the cutter so that no two of them begin alike,
/// and sent by every start after it: each build reads the same text, and no
/// start pays the cut again.
#[derive(Debug, Default)]
pub(super) struct LongPrompts {
    cut: Option<Cut>,
}

/// A run's long prompts, set by set.
#[derive(Debug, Clone)]
pub(super) struct Cut {
    /// The starts' long prompts, in [`served`]'s order, and (GitHub #832)
    /// the one a lane reads while a short request waits beside it, one no
    /// other request sends.
    pub served: Vec<Result<PromptSet, String>>,
    pub reading: Option<Result<PromptSet, String>>,
    /// The start under the profiler's warm-up long prompt, from the bank (the
    /// filler's run writes its own), and its cold prompts read alone.
    pub warm_up: Option<Result<PromptSet, String>>,
    pub reads: Vec<Result<PromptSet, String>>,
    /// Each prompt as cut, never its text.
    named: Vec<LongPrompt>,
}

impl LongPrompts {
    /// The run's long prompts, cut by `template` where none was yet.
    pub(super) fn cut(&mut self, opts: &Options, template: &dyn PromptTemplate) -> Result<Cut, String> {
        if let Some(cut) = &self.cut {
            return Ok(cut.clone());
        }
        let asked = served(opts);
        let mut specs: Vec<PromptSetSpec<'static>> = asked
            .iter()
            .map(|&(at_once, tokens, times)| {
                let label = if at_once > 1 { "at once" } else { "alone" };
                PromptSetSpec { label, count: at_once * times, target_tokens: tokens as usize, suffix: "" }
            })
            .collect();
        let reading = opts.longest_tokens > 0;
        if reading {
            specs.push(PromptSetSpec { label: "read beside a short request", count: 1, target_tokens: opts.longest_tokens as usize, suffix: "" });
        }
        let profiled = opts.kernels;
        let warm_up = profiled && opts.prompts == Prompts::Bank;
        if warm_up {
            let ask = LONG_REPLIES[0].1.trim();
            specs.push(PromptSetSpec { label: "warm-up under the profiler", count: 1, target_tokens: opts.long_tokens as usize / 2, suffix: ask });
        }
        if profiled {
            specs.extend(opts.read_tokens.iter().map(|&tokens| PromptSetSpec { label: "read alone", count: 1, target_tokens: tokens as usize, suffix: "" }));
        }
        let sets = match opts.prompts {
            Prompts::Bank => crate::bank::prompt_sets(template, &specs)?,
            Prompts::Synthetic => generate_run_prompt_sets(template, None, &specs)?,
        };
        let named = specs
            .iter()
            .zip(&sets)
            .flat_map(|(spec, set)| {
                let texts = set.as_ref().map_or(&[][..], |set| &set.prompts[..]);
                texts.iter().enumerate().map(move |(i, text)| LongPrompt {
                    what: format!("{}, prompt {}", spec.label, i + 1),
                    tokens: spec.target_tokens as u32,
                    sha256: format!("{:x}", Sha256::digest(text.as_bytes())),
                })
            })
            .collect();
        let mut sets = sets.into_iter();
        let cut = Cut {
            served: sets.by_ref().take(asked.len()).collect(),
            reading: sets.by_ref().take(usize::from(reading)).next(),
            warm_up: sets.by_ref().take(usize::from(warm_up)).next(),
            reads: sets.collect(),
            named,
        };
        self.cut = Some(cut.clone());
        Ok(cut)
    }

    /// Each prompt as cut; none before the cut.
    pub(super) fn named(&self) -> Vec<LongPrompt> {
        self.cut.as_ref().map_or_else(Vec::new, |cut| cut.named.clone())
    }
}

fn push(start: &mut Start, measure: String, unit: Unit, value: Option<f64>) {
    start.figures.extend(value.map(|value| Figure { measure, unit, value }));
}

/// Keeps `spent`, or why there is none.
fn note(into: &mut Vec<Spent>, spent: Result<Spent, String>, no_budget: &mut Option<String>) {
    match spent {
        Ok(spent) => into.push(spent),
        Err(e) => *no_budget = Some(e),
    }
}

/// GitHub #929: a cold prompt the start under the profiler read alone, as the
/// bench asked it and the server answered.
pub(super) struct Asked {
    pub tokens: u32,
    pub prompt_tokens: Option<u32>,
    pub cached_tokens: Option<u32>,
    pub first_token_ms: f64,
    /// The expert bytes the server's counters say it copied host to device.
    pub expert_bytes: Option<u64>,
    /// GitHub #951: how the server ran its prompt chunks, by its counters.
    pub graphs: Option<PromptGraphs>,
}

/// What the profiler watches: a warm-up whose rounds end the load's own work,
/// then one long prompt and its answer; then (GitHub #929) each of `reads`'
/// cold prompts alone, its first token alone asked for, each after
/// [`Options::read_gap`], so that the trace's last bursts are theirs; and
/// the plan the load ran, by its metrics. With `card`, a load whose plan is
/// not that small card's budget is asked nothing: it is started again.
pub(super) fn profiled(opts: &Options, launched: &Launched, reads: &[u32], card: Option<SmallCard>, long: &mut LongPrompts) -> (Option<TracedPlan>, Result<Vec<Asked>, String>) {
    let metrics = HttpEndpoint::with_timeout(&launched.metrics, Some(Duration::from_secs(30)));
    let counters = || metrics.get_text("/metrics").ok().map(|text| Metrics::parse(&text));
    let plan = counters().as_ref().and_then(TracedPlan::of);
    if let Some(card) = card.filter(|&card| plan.is_some_and(|plan| !plan.is_of(card))) {
        return (plan, Err(format!("the load under the profiler did not plan a {} card's budget", card.name())));
    }
    (plan, read_alone(opts, launched, reads, &counters, long))
}

fn read_alone(opts: &Options, launched: &Launched, reads: &[u32], counters: &dyn Fn() -> Option<Metrics>, long: &mut LongPrompts) -> Result<Vec<Asked>, String> {
    let api = HttpEndpoint::with_timeout(&launched.base, Some(Duration::from_secs(600))).as_recorded(true);
    let _ = api.complete(&chat("warm-up".to_string(), one_message("Say hello."), 16));
    let cut = long.cut(opts, &ServerTemplate::new(&launched.base));
    // GitHub #947: the warm-up's long prompt is the bank's where the run's are.
    let ask = match &cut {
        Ok(Cut { warm_up: Some(Ok(set)), .. }) => set.prompts[0].clone(),
        _ => format!("{}\n\n{}", crate::round_arms::soup_text(811, opts.long_tokens as usize / 2, 0), LONG_REPLIES[0].1.trim()),
    };
    let _ = api.complete(&chat("traced".to_string(), one_message(&ask), opts.reply_tokens.min(256)));
    if reads.is_empty() {
        return Ok(Vec::new());
    }
    let sets = cut.map_err(|e| format!("the prompts read alone could not be made to length: {e}"))?.reads;
    let api = HttpEndpoint::with_timeout(&launched.base, Some(Duration::from_secs(1800))).as_recorded(true);
    let mut asked = Vec::new();
    for (&tokens, set) in reads.iter().zip(sets) {
        let set = set.map_err(|e| format!("no prompt of {tokens} tokens could be made to length: {e}"))?;
        std::thread::sleep(opts.read_gap);
        let before = counters();
        let outcome = api.complete(&chat(format!("read-alone-{tokens}"), one_message(&set.prompts[0]), 1)).map_err(|e| format!("the {tokens}-token prompt read alone: {}", status_of(&e)))?;
        let after = counters();
        let moved = crate::small_card::expert_between(before.as_ref(), after.as_ref(), crate::small_card::ExpertPhase::Prefill);
        asked.push(Asked {
            tokens,
            prompt_tokens: outcome.prompt_tokens,
            cached_tokens: outcome.cached_prompt_tokens,
            first_token_ms: outcome.ttft_ms,
            expert_bytes: moved.map(|moved| moved.bytes_moved),
            graphs: crate::small_card::graphs_between(before.as_ref(), after.as_ref()),
        });
    }
    Ok(asked)
}
