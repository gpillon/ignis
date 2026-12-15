//! The real [`Servers`]: ignis-server under the clock, and the profiler.

use super::*;

/// The builds' `ignis-server`s on one load, the real [`Servers`]: each start
/// with the server's clock on and no other `IGNIS_` variable but the build's
/// own (GitHub #854), the compilers
/// at work watched while it runs, and a start under Nsight Systems for the
/// kernels.
pub struct IgnisServers {
    /// One a build, in [`Options::builds`]' order.
    pub launchers: Vec<crate::expert_cache::ServerLauncher>,
    /// Nsight Systems' `nsys`; `None` where none was found.
    pub nsys: Option<PathBuf>,
    /// GitHub #854: each build's own `IGNIS_` variables ([`Self::with_env`]).
    env: Vec<Vec<(String, String)>>,
    /// GitHub #951: whether a start under the profiler keeps its capture.
    keep_captures: bool,
    running: Option<usize>,
    watch: Option<(std::sync::Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<Vec<String>>)>,
}

/// The switch the server's clock runs under (`ignis_core::chain_timing`).
const CLOCK: (&str, &str) = ("IGNIS_ROUND_TIMING", "1");

impl IgnisServers {
    pub fn new(launchers: Vec<crate::expert_cache::ServerLauncher>, nsys: Option<PathBuf>) -> Self {
        Self { launchers, nsys, env: Vec::new(), keep_captures: false, running: None, watch: None }
    }

    /// GitHub #951: each start under the profiler keeps its capture beside
    /// its log (`capture.nsys-rep`, its `.sqlite` and the kernels' CSV), for
    /// a reading the tables do not make, such as the host's calls in the
    /// card's idle time. A capture holds the profiled process's environment,
    /// which is [`PROFILED_ENV`] and the build's own `IGNIS_` variables.
    pub fn keeping_captures(mut self, keep: bool) -> Self {
        self.keep_captures = keep;
        self
    }

    /// GitHub #854: each build's own `IGNIS_` variables, in [`Self::launchers`]' order.
    pub fn with_env(mut self, env: Vec<Vec<(String, String)>>) -> Self {
        self.env = env;
        self
    }

    /// What `build`'s timed start runs under: the server's clock, then its own.
    pub fn timed_env(&self, build: usize) -> Vec<(String, String)> {
        std::iter::once((CLOCK.0.to_string(), CLOCK.1.to_string())).chain(self.profiled_env(build)).collect()
    }

    /// What `build`'s start under the profiler runs under: its own alone, the
    /// profiler splitting the kernels, not the clock's parts.
    pub fn profiled_env(&self, build: usize) -> Vec<(String, String)> {
        self.env.get(build).cloned().unwrap_or_default()
    }
}

/// The compilers at work now, seen every 15 s until `stop`.
fn watch_builds(stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> std::thread::JoinHandle<Vec<String>> {
    std::thread::spawn(move || {
        let mut seen = BTreeSet::new();
        let mut looked = std::time::Instant::now() - Duration::from_secs(15);
        while !stop.load(std::sync::atomic::Ordering::SeqCst) {
            if looked.elapsed() >= Duration::from_secs(15) {
                looked = std::time::Instant::now();
                seen.extend(crate::round_arms::build_processes(&crate::round_arms::tasklist()));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        seen.into_iter().collect()
    })
}

impl Servers for IgnisServers {
    fn start(&mut self, build: usize, args: &[String], dir: &Path) -> Result<Launched, String> {
        use crate::expert_cache::Launcher;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.watch = Some((std::sync::Arc::clone(&stop), watch_builds(stop)));
        self.running = Some(build);
        let env = self.timed_env(build);
        let launcher = &mut self.launchers[build];
        launcher.load_args = args.to_vec();
        launcher.env = env;
        launcher.start(0, dir)
    }

    fn stop(&mut self) -> Vec<String> {
        use crate::expert_cache::Launcher;
        if let Some(build) = self.running.take() {
            self.launchers[build].stop();
        }
        match self.watch.take() {
            Some((stop, seen)) => {
                stop.store(true, std::sync::atomic::Ordering::SeqCst);
                seen.join().unwrap_or_default()
            }
            None => Vec::new(),
        }
    }

    fn kernels(&mut self, build: usize, args: &[String], dir: &Path, drive: &mut dyn FnMut(&Launched) -> usize) -> Result<KernelShares, String> {
        let nsys = self.nsys.clone().ok_or("Nsight Systems was not found (--nsys names it)")?;
        let env = self.profiled_env(build);
        let launcher = &mut self.launchers[build];
        launcher.load_args = args.to_vec();
        launcher.env = env;
        traced(&nsys, launcher, dir, self.keep_captures, drive)
    }
}

/// Where Nsight Systems' `nsys` is: the newest under its default install on
/// Windows, else the one on the path.
pub fn find_nsys() -> Option<PathBuf> {
    let root = Path::new("C:/Program Files/NVIDIA Corporation");
    let mut found: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("Nsight Systems"))
        .map(|e| e.path().join("target-windows-x64").join("nsys.exe"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop().or_else(|| {
        let on_path = std::process::Command::new("nsys").arg("--version").output().is_ok_and(|o| o.status.success());
        on_path.then(|| PathBuf::from("nsys"))
    })
}

/// The variables a profiled server is given: a capture holds its whole
/// environment, so nothing else goes in (keys, tokens).
const PROFILED_ENV: [&str; 16] = [
    "SystemRoot", "windir", "SystemDrive", "PATH", "PATHEXT", "TEMP", "TMP", "ComSpec", "ProgramData", "ProgramFiles",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "CUDA_PATH",
];

/// A capture's files, gone however the run ends unless kept (GitHub #951),
/// the profiler's interim file always.
struct Capture(PathBuf, bool);

/// What a capture at `path` leaves.
const CAPTURE_FILES: [&str; 4] = [".nsys-rep", ".qdstrm", ".sqlite", "_cuda_gpu_trace.csv"];

impl Capture {
    /// A capture at `path`, the files a kept one of an earlier start there
    /// left removed first: the profiler's report would not overwrite them.
    fn at(path: PathBuf, keep: bool) -> Self {
        let capture = Self(path, keep);
        capture.remove(&CAPTURE_FILES);
        capture
    }

    fn remove(&self, ends: &[&str]) {
        for end in ends {
            let _ = std::fs::remove_file(format!("{}{end}", self.0.display()));
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.remove(if self.1 { &[".qdstrm"] } else { &CAPTURE_FILES });
    }
}

/// Runs `program` and waits for it at most `limit`, killing it past that.
fn run_within(mut command: std::process::Command, limit: Duration, what: &str) -> Result<(), String> {
    let mut child = command.stdin(std::process::Stdio::null()).spawn().map_err(|e| format!("{what}: {e}"))?;
    let began = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => return Err(format!("{what}: {status}")),
            Ok(None) if began.elapsed() > limit => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{what}: no end after {} s", limit.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(250)),
            Err(e) => return Err(format!("{what}: {e}")),
        }
    }
}

/// The process listening on `port` on the loopback, off `netstat -ano`.
pub fn listener_of(netstat: &str, port: u16) -> Option<u32> {
    let local = format!(":{port}");
    netstat
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|f| f.len() >= 5 && f[0] == "TCP" && f[1].ends_with(&local) && f[3] == "LISTENING")
        .and_then(|f| f[4].parse().ok())
}

/// `launcher`'s load under the profiler while `drive` asks: its CUDA trace,
/// flushed twice a second, so that the server can be stopped hard; the
/// kernels' shares read off it, and the capture deleted unless `keep`.
fn traced(nsys: &Path, launcher: &crate::expert_cache::ServerLauncher, dir: &Path, keep: bool, drive: &mut dyn FnMut(&Launched) -> usize) -> Result<KernelShares, String> {
    use std::process::{Command, Stdio};
    let others = crate::round_arms::gpu_processes(&crate::round_arms::tasklist());
    if !others.is_empty() {
        return Err(format!("another GPU process runs ({}): nothing started", others.join(", ")));
    }
    std::fs::write(&launcher.config, "").map_err(|e| format!("{}: {e}", launcher.config.display()))?;
    let capture = Capture::at(dir.join("capture"), keep);
    let mut command = Command::new(nsys);
    command
        .args(["profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none", "--cuda-flush-interval=500"])
        .arg("--force-overwrite=true")
        .arg("-o")
        .arg(&capture.0)
        .arg(&launcher.exe)
        .args(launcher.args())
        .current_dir(dir)
        .env_clear()
        .envs(PROFILED_ENV.iter().filter_map(|key| Some((key, std::env::var_os(key)?))))
        // GitHub #854: the build's own `IGNIS_` variables, nothing else.
        .envs(launcher.env.iter().map(|(key, value)| (key, value)));
    command.stdout(std::fs::File::create(dir.join("server.log")).map_err(|e| e.to_string())?);
    command.stderr(std::fs::File::create(dir.join("server.log.err")).map_err(|e| e.to_string())?);
    let mut profiler = command.stdin(Stdio::null()).spawn().map_err(|e| format!("{}: {e}", nsys.display()))?;
    let base = format!("http://127.0.0.1:{}", launcher.port);
    let probe = HttpEndpoint::with_timeout(&base, Some(Duration::from_secs(5)));
    let began = std::time::Instant::now();
    let served = loop {
        if probe.get_json("/v1/models").is_ok_and(|m| m["status"] == "serving") {
            break Ok(());
        }
        if let Ok(Some(status)) = profiler.try_wait() {
            break Err(format!("the profiled server exited ({status}) before it served"));
        }
        if began.elapsed() > launcher.ready_timeout {
            break Err(format!("the profiled server did not serve within {} s", launcher.ready_timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_secs(1));
    };
    let mut read_alone = 0;
    if served.is_ok() {
        read_alone = drive(&Launched { base, metrics: format!("http://127.0.0.1:{}", launcher.metrics_port) });
        // Two flushes of the trace.
        std::thread::sleep(Duration::from_millis(1500));
    }
    let netstat = crate::round_arms::system_tool("netstat").args(["-ano", "-p", "TCP"]).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    if let Some(pid) = netstat.ok().and_then(|n| listener_of(&n, launcher.port)) {
        let _ = crate::round_arms::system_tool("taskkill").args(["/PID", &pid.to_string(), "/F"]).output();
    }
    let began = std::time::Instant::now();
    let finished = loop {
        match profiler.try_wait() {
            Ok(Some(_)) => break true,
            _ if began.elapsed() > Duration::from_secs(300) => break false,
            _ => std::thread::sleep(Duration::from_millis(500)),
        }
    };
    if !finished {
        let _ = profiler.kill();
        let _ = profiler.wait();
        return Err("the profiler wrote no capture within 300 s".to_string());
    }
    served?;
    let mut stats = Command::new(nsys);
    stats.args(["stats", "-q", "-r", "cuda_gpu_trace", "-f", "csv", "--force-export=true", "-o"]).arg(&capture.0).arg(format!("{}.nsys-rep", capture.0.display()));
    stats.stdout(Stdio::null()).stderr(Stdio::null());
    run_within(stats, Duration::from_secs(900), "nsys stats")?;
    let csv = format!("{}_cuda_gpu_trace.csv", capture.0.display());
    let open = || std::fs::File::open(&csv).map(std::io::BufReader::new).map_err(|e| format!("{csv}: {e}"));
    // GitHub #929: every burst of kernels, the prompts the drive read alone last among them, which the run
    // names; the shares are of what ran before those.
    let reads = chain_budget::reads(open()?)?;
    let first_read = reads.len().checked_sub(read_alone).filter(|_| read_alone > 0).and_then(|i| reads.get(i)).map_or(u64::MAX, |r| r.start_ns);
    let mut shares = chain_budget::shares_before(open()?, first_read)?;
    shares.reads = reads;
    Ok(shares)
}


#[cfg(test)]
mod tests {
    use super::*;

    /// GitHub #951: a capture starts with none of an earlier start's files
    /// in its directory (a kept capture of a load the bench started again,
    /// which the profiler's report would not overwrite), and a kept one
    /// leaves all but the profiler's interim file.
    #[test]
    fn a_capture_clears_an_earlier_starts_files_and_a_kept_one_stays() {
        let dir = std::env::temp_dir().join(format!("ignis-capture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("capture");
        let file = |end: &str| PathBuf::from(format!("{}{end}", path.display()));
        let write_all = || CAPTURE_FILES.iter().for_each(|end| std::fs::write(file(end), b"earlier").unwrap());
        write_all();
        let capture = Capture::at(path.clone(), true);
        assert!(CAPTURE_FILES.iter().all(|end| !file(end).exists()), "an earlier start's files are gone");
        write_all();
        drop(capture);
        let kept: Vec<bool> = CAPTURE_FILES.iter().map(|end| file(end).exists()).collect();
        assert_eq!(kept, [true, false, true, true], "kept: all but the interim .qdstrm");
        drop(Capture::at(path.clone(), false));
        write_all();
        drop(Capture(path.clone(), false));
        assert!(CAPTURE_FILES.iter().all(|end| !file(end).exists()), "not kept: none");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
