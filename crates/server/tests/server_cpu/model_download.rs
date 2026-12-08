//! The model transfer (GitHub #234 and #313; spec model-download/01 AC3-AC5,
//! spec model-download/02 AC 4, 6-9 and 12), driven against local `axum`
//! servers: no network, no GPU, no 19 GB.
//!
//! What is pinned here is what protects the operator from a file that is not
//! the model: every file of an entry — sidecars included — is checked
//! against its byte count and digest before it is renamed into place, the
//! small files are fetched first, an interrupted transfer resumes from its
//! own `.part`, and the token goes to the endpoint and nowhere else. A
//! transfer in the background (GitHub #375) reads its bytes on disk while it
//! runs and stops on a cancel, keeping its `.part` for the next to resume.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::{Path as UrlPath, State};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;

use ignis_server::config::file::Files;
use ignis_server::config::{resolve_with, ApiKey, ConfigOutcome};
use ignis_server::download::command::run;
use ignis_server::download::{CatalogEntry, CatalogFile, CatalogLayer, Download, Downloader, Ended, ModelCommand, NotLocked, Report};

// ── the repo this test serves ───────────────────────────────────────────────

const ARTIFACT: &str = "test-model.ninfer";
const SIDECAR: &str = "test-model.ninfer.graft.json";
const COMPANION: &str = "test-model-mtp.ninfer";
/// A model kept as one `.ignis` file, with no sidecar (ADR 0109).
const IGNIS: &str = "test-model.ignis";
const REPO: &str = "ignis-test/model";
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const SIDECAR_BODY: &[u8] = br#"{"recipe_id":"test"}"#;

/// The bytes the fake repo serves as the artifact: long enough that a resume
/// has something to resume from.
fn artifact_bytes() -> Vec<u8> {
    (0..64 * 1024u32).map(|i| (i % 251) as u8).collect()
}

/// A companion container between the sidecar and the artifact in size.
fn companion_bytes() -> Vec<u8> {
    (0..8 * 1024u32).map(|i| (i % 13) as u8).collect()
}

/// The `.ignis` file the repo serves: its magic, then bytes.
fn ignis_bytes() -> Vec<u8> {
    b"IGNISMDL".iter().copied().chain((0..16 * 1024u32).map(|i| (i % 7) as u8)).collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn pinned(name: &str, body: &[u8]) -> CatalogFile {
    CatalogFile { name: name.to_owned(), bytes: body.len() as u64, sha256: sha256_hex(body) }
}

/// The catalog entry for the served repo: sidecar and artifact, pinned to
/// what the repo serves. A test tampers with a pin to make a check fail.
fn entry() -> CatalogEntry {
    CatalogEntry {
        id: "test-model".to_owned(),
        repo: REPO.to_owned(),
        revision: REVISION.to_owned(),
        artifact: ARTIFACT.to_owned(),
        card_class: Some(ignis_server::config::profile::CardClass::Gb32),
        generation: None,
        family: None,
        aliases: Vec::new(),
        license: None,
        kind: None,
        // Listed large first: the fetch order is the transfer's, not the list's.
        files: vec![pinned(ARTIFACT, &artifact_bytes()), pinned(SIDECAR, SIDECAR_BODY)],
        default: false,
        layer: CatalogLayer::Operator,
    }
}

/// [`entry`] with the companion container too: three files to order.
fn three_file_entry() -> CatalogEntry {
    let mut entry = entry();
    entry.files.insert(1, pinned(COMPANION, &companion_bytes()));
    entry
}

// ── the fake Hugging Face ───────────────────────────────────────────────────

/// One request the repo route was sent.
#[derive(Debug, Clone)]
struct Seen {
    file: String,
    range: Option<String>,
    authorization: Option<String>,
}

#[derive(Default)]
struct Served {
    /// Every request the repo route was sent, in order.
    seen: Mutex<Vec<Seen>>,
    /// The raw request path of each, as it arrived (still percent-encoded).
    raw_paths: Mutex<Vec<String>>,
    /// The revision each was for, decoded.
    revisions: Mutex<Vec<String>>,
    /// Body bytes actually written into responses, per file.
    bytes_sent: Mutex<BTreeMap<String, usize>>,
    /// Cut every artifact response off after this many bytes (0 = serve all).
    truncate_after: AtomicUsize,
    /// Ignore `Range` and always answer `200` with the whole body.
    ignore_range: AtomicUsize,
    /// Answer every ranged request `416`, as a source whose file is shorter
    /// than the range asked for does.
    range_not_satisfiable: AtomicUsize,
    /// Serve this many extra bytes past the artifact (0 = none).
    extra_bytes: AtomicUsize,
    /// Answer every repo request with a redirect to this base instead (the
    /// CDN Hugging Face sends a large file from).
    redirect_to: Mutex<Option<String>>,
    /// Hold every artifact response after this many body bytes, until
    /// [`Served::release`] lets the rest through (`None` = never hold): a
    /// download caught mid-transfer, without a timer.
    hold_after: Mutex<Option<usize>>,
    /// Notified once, it lets one held response send the rest of its body.
    release: tokio::sync::Notify,
}

impl Served {
    fn sent(&self, file: &str) -> usize {
        self.bytes_sent.lock().unwrap().get(file).copied().unwrap_or(0)
    }

    fn requested(&self) -> Vec<String> {
        self.seen.lock().unwrap().iter().map(|seen| seen.file.clone()).collect()
    }
}

/// What the repo holds at [`REVISION`].
fn body_of(file: &str) -> Option<Vec<u8>> {
    match file {
        ARTIFACT => Some(artifact_bytes()),
        SIDECAR => Some(SIDECAR_BODY.to_vec()),
        COMPANION => Some(companion_bytes()),
        IGNIS => Some(ignis_bytes()),
        _ => None,
    }
}

/// `GET [/prefix]/{owner}/{name}/resolve/{revision}/{file}` — the route
/// Hugging Face serves a repo file under, with `Range` support.
async fn resolve(
    State(state): State<Arc<Served>>,
    UrlPath((owner, name, revision, file)): UrlPath<(String, String, String, String)>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let header_text = |name| headers.get(name).and_then(|v: &header::HeaderValue| v.to_str().ok()).map(str::to_owned);
    let range = header_text(header::RANGE);
    state.seen.lock().unwrap().push(Seen { file: file.clone(), range: range.clone(), authorization: header_text(header::AUTHORIZATION) });
    state.raw_paths.lock().unwrap().push(uri.path().to_owned());
    state.revisions.lock().unwrap().push(revision.clone());
    if format!("{owner}/{name}") != REPO {
        return StatusCode::NOT_FOUND.into_response();
    }
    if let Some(base) = state.redirect_to.lock().unwrap().clone() {
        return (StatusCode::FOUND, [(header::LOCATION, format!("{base}/cdn/{file}"))]).into_response();
    }
    serve(&state, &file, range)
}

/// The CDN's route: the same bodies, no repo, no revision.
async fn cdn(State(state): State<Arc<Served>>, UrlPath(file): UrlPath<String>, headers: HeaderMap) -> Response {
    let header_text = |name| headers.get(name).and_then(|v: &header::HeaderValue| v.to_str().ok()).map(str::to_owned);
    let range = header_text(header::RANGE);
    state.seen.lock().unwrap().push(Seen { file: file.clone(), range: range.clone(), authorization: header_text(header::AUTHORIZATION) });
    serve(&state, &file, range)
}

fn serve(state: &Arc<Served>, file: &str, range: Option<String>) -> Response {
    let Some(mut body) = body_of(file) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let is_artifact = file == ARTIFACT;
    if range.is_some() && state.range_not_satisfiable.load(Ordering::SeqCst) == 1 {
        return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
    }
    if is_artifact {
        body.extend(std::iter::repeat_n(0xABu8, state.extra_bytes.load(Ordering::SeqCst)));
    }
    let ignore_range = state.ignore_range.load(Ordering::SeqCst) == 1;
    let start = match (&range, ignore_range) {
        (Some(raw), false) => raw
            .trim_start_matches("bytes=")
            .trim_end_matches('-')
            .parse::<usize>()
            .unwrap_or(0),
        _ => 0,
    };
    let mut served = body[start.min(body.len())..].to_vec();
    let truncate_after = state.truncate_after.load(Ordering::SeqCst);
    if is_artifact && truncate_after > 0 {
        served.truncate(truncate_after);
    }
    let status = if start > 0 && !ignore_range {
        StatusCode::PARTIAL_CONTENT
    } else {
        StatusCode::OK
    };
    let hold_after = if is_artifact { *state.hold_after.lock().unwrap() } else { None };
    if let Some(at) = hold_after.filter(|at| *at < served.len()) {
        // The first `at` bytes now, the rest only once released: each counted
        // as sent when it is, so a held body cut off by its client never is.
        let rest = served.split_off(at);
        *state.bytes_sent.lock().unwrap().entry(file.to_owned()).or_default() += served.len();
        let (state, file) = (Arc::clone(state), file.to_owned());
        let first = futures_util::stream::once(async move { Ok::<_, std::io::Error>(axum::body::Bytes::from(served)) });
        let then = futures_util::stream::once(async move {
            state.release.notified().await;
            *state.bytes_sent.lock().unwrap().entry(file).or_default() += rest.len();
            Ok(axum::body::Bytes::from(rest))
        });
        return (status, Body::from_stream(futures_util::StreamExt::chain(first, then))).into_response();
    }
    *state.bytes_sent.lock().unwrap().entry(file.to_owned()).or_default() += served.len();
    (status, Body::from(served)).into_response()
}

/// A fake repo on a loopback port, under `prefix` (`""` for Hugging Face's
/// own layout, `/mirror/hf` for a proxy's), and the state a test steers it
/// with.
async fn repo_server_at(prefix: &str) -> (SocketAddr, Arc<Served>) {
    let state = Arc::new(Served::default());
    let app = Router::new()
        .route(&format!("{prefix}/{{owner}}/{{name}}/resolve/{{revision}}/{{file}}"), get(resolve))
        .route("/cdn/{file}", get(cdn))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, state)
}

async fn repo_server() -> (SocketAddr, Arc<Served>) {
    repo_server_at("").await
}

fn downloader(addr: SocketAddr) -> Downloader {
    Downloader::new(&format!("http://{addr}"), None).expect("downloader")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ignis-download-{tag}-{}-{}", std::process::id(), rand_suffix()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A per-call suffix, so two tests in the same process never share a
/// directory (no `rand` dependency for a few digits).
fn rand_suffix() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).expect("clock").subsec_nanos() as u64;
    nanos * 1_000 + CALLS.fetch_add(1, Ordering::SeqCst) as u64
}

fn part(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.part"))
}

// ── the transfer ────────────────────────────────────────────────────────────

#[tokio::test]
async fn a_clean_transfer_writes_every_file_of_the_entry() {
    // 01 AC3/AC5: the sidecar lands next to the artifact under the name the
    // loader looks for, every file matches its pin, and no `.part` survives.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("clean");

    let path = downloader(addr).fetch(&entry(), &dir).await.expect("fetch");

    assert_eq!(path, dir.join(ARTIFACT));
    assert_eq!(std::fs::read(&path).expect("artifact"), artifact_bytes());
    assert_eq!(std::fs::read(dir.join(SIDECAR)).expect("sidecar"), SIDECAR_BODY);
    assert!(!part(&dir, ARTIFACT).exists() && !part(&dir, SIDECAR).exists(), "the part files are renamed, not left behind");
    assert_eq!(state.requested(), [SIDECAR, ARTIFACT], "the small file first");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_body_that_does_not_match_the_pinned_digest_is_refused() {
    // 01 AC3: the bytes arrived intact, but they are not the model this
    // catalog pins — nothing is renamed into place, and the error says so.
    let (addr, _state) = repo_server().await;
    let mut entry = entry();
    entry.files[0].sha256 = "0".repeat(64);
    let dir = temp_dir("tampered");

    let err = downloader(addr).fetch(&entry, &dir).await.expect_err("a wrong digest must refuse the transfer");

    assert!(err.to_string().contains("sha256") && err.to_string().contains(ARTIFACT), "{err}");
    assert!(!dir.join(ARTIFACT).exists(), "no artifact is left in place");
    assert!(!part(&dir, ARTIFACT).exists(), "the rejected part file is removed, so the next attempt does not resume it");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_sidecar_served_with_the_wrong_digest_is_discarded_and_the_fetch_fails() {
    // 02 AC 8: a sidecar is no longer fetched unverified — one that is not
    // the pinned record goes, the fetch fails, and the large file is never
    // asked for.
    let (addr, state) = repo_server().await;
    let mut entry = entry();
    entry.files[1].sha256 = "f".repeat(64);
    let dir = temp_dir("bad-sidecar");

    let err = downloader(addr).fetch(&entry, &dir).await.expect_err("an unverified sidecar must fail the fetch");

    assert!(err.to_string().contains(SIDECAR) && err.to_string().contains("sha256"), "{err}");
    assert!(!dir.join(SIDECAR).exists() && !part(&dir, SIDECAR).exists(), "nothing of it is kept");
    assert_eq!(state.requested(), [SIDECAR]);
    assert_eq!(state.sent(ARTIFACT), 0, "not one byte of the body is fetched");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_short_body_is_refused_before_the_digest_is_even_checked() {
    // 01 AC3: a connection that dies mid-transfer leaves fewer bytes than the
    // pin names. The `.part` stays, so the next attempt resumes it.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("short");
    state.truncate_after.store(4096, Ordering::SeqCst);

    let err = downloader(addr).fetch(&entry(), &dir).await.expect_err("a short body must refuse the transfer");

    assert!(err.to_string().contains("4096"), "{err}");
    assert!(!dir.join(ARTIFACT).exists());
    assert_eq!(std::fs::metadata(part(&dir, ARTIFACT)).expect("the part file survives an interrupted transfer").len(), 4096);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn an_interrupted_transfer_resumes_from_the_part_file() {
    // 01 AC4: the second run asks for the rest with `Range`, hashes the bytes
    // already on disk, and ends with the same verified file — without
    // fetching the first 4 KiB twice, nor the sidecar it already has.
    let (addr, state) = repo_server().await;
    let body = artifact_bytes();
    let dir = temp_dir("resume");
    let downloader = downloader(addr);

    state.truncate_after.store(4096, Ordering::SeqCst);
    downloader.fetch(&entry(), &dir).await.expect_err("the first attempt is cut short");
    state.truncate_after.store(0, Ordering::SeqCst);
    let path = downloader.fetch(&entry(), &dir).await.expect("resumed fetch");

    assert_eq!(std::fs::read(&path).expect("artifact"), body);
    let artifact_ranges: Vec<Option<String>> =
        state.seen.lock().unwrap().iter().filter(|seen| seen.file == ARTIFACT).map(|seen| seen.range.clone()).collect();
    assert_eq!(artifact_ranges, [None, Some("bytes=4096-".to_owned())], "the whole file, then only what is missing");
    assert_eq!(state.requested(), [SIDECAR, ARTIFACT, ARTIFACT], "the verified sidecar is not fetched again");
    assert_eq!(state.sent(ARTIFACT), body.len(), "the resumed bytes are transferred once each");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_server_that_ignores_the_range_restarts_the_transfer_cleanly() {
    // 01 AC4, the other branch: answering `200` to a `Range` request means
    // the body starts at zero. Appending it to the part file would corrupt
    // it, so the transfer starts over — and still verifies.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("norange");
    let downloader = downloader(addr);

    state.truncate_after.store(4096, Ordering::SeqCst);
    downloader.fetch(&entry(), &dir).await.expect_err("cut short");
    state.truncate_after.store(0, Ordering::SeqCst);
    state.ignore_range.store(1, Ordering::SeqCst);
    let path = downloader.fetch(&entry(), &dir).await.expect("restarted fetch");

    assert_eq!(std::fs::read(&path).expect("artifact"), artifact_bytes());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_source_longer_than_the_pin_is_discarded_mid_transfer() {
    // A body still arriving past the published size is a different file,
    // whatever its first bytes were: stop at the chunk that crosses the line
    // rather than write the rest, and leave nothing to resume.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("toolong");
    state.extra_bytes.store(8192, Ordering::SeqCst);

    let err = downloader(addr).fetch(&entry(), &dir).await.expect_err("a longer source must refuse the transfer");

    assert!(err.to_string().contains("longer"), "{err}");
    assert!(!dir.join(ARTIFACT).exists());
    assert!(!part(&dir, ARTIFACT).exists(), "nothing is left for the next attempt to resume");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_partial_the_source_cannot_satisfy_is_discarded_instead_of_retried_forever() {
    // The source's file ends before the `.part` does (it was republished
    // shorter): the ranged request comes back `416`. Keeping the partial file
    // would send the same unsatisfiable range on every attempt from now on.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("unsatisfiable");
    let downloader = downloader(addr);

    state.truncate_after.store(4096, Ordering::SeqCst);
    downloader.fetch(&entry(), &dir).await.expect_err("cut short");
    state.truncate_after.store(0, Ordering::SeqCst);
    state.range_not_satisfiable.store(1, Ordering::SeqCst);
    let err = downloader.fetch(&entry(), &dir).await.expect_err("416 must refuse the transfer");
    assert!(err.to_string().contains("4096"), "{err}");
    assert!(!part(&dir, ARTIFACT).exists(), "the unresumable part file is discarded");

    // And the attempt after that one fetches the artifact whole.
    state.range_not_satisfiable.store(0, Ordering::SeqCst);
    let path = downloader.fetch(&entry(), &dir).await.expect("clean fetch");
    assert_eq!(std::fs::read(&path).expect("artifact"), artifact_bytes());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_repo_without_the_sidecar_fails_before_the_artifact_is_fetched() {
    // 01 AC5: the sidecar is a second-long request and the loader refuses a
    // load without it — so it is fetched first, and its failure costs
    // nothing.
    let (addr, state) = repo_server().await;
    let mut entry = entry();
    entry.files[1].name = "test-model.ninfer.absent.json".to_owned();
    let dir = temp_dir("nosidecar");

    let err = downloader(addr).fetch(&entry, &dir).await.expect_err("a missing sidecar must fail the transfer");

    assert!(err.to_string().contains("404"), "{err}");
    assert_eq!(state.sent(ARTIFACT), 0, "not one byte of the 19 GB body is fetched");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_multi_file_entry_goes_small_first_each_file_resuming_from_its_own_part() {
    // 02 AC 9: whatever order the catalog lists them in, the files are
    // fetched in ascending byte order; a file with a `.part` of its own
    // resumes from it; one already complete at its final name is kept
    // without being fetched (or hashed).
    let (addr, state) = repo_server().await;
    let dir = temp_dir("multi");
    std::fs::create_dir_all(&dir).unwrap();
    let entry = three_file_entry();
    assert_eq!(entry.files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), [ARTIFACT, COMPANION, SIDECAR]);
    // The companion's first 1000 bytes, as an interrupted earlier fetch
    // left them.
    std::fs::write(part(&dir, COMPANION), &companion_bytes()[..1000]).unwrap();

    downloader(addr).fetch(&entry, &dir).await.expect("fetch");
    assert_eq!(state.requested(), [SIDECAR, COMPANION, ARTIFACT]);
    let companion_range = state.seen.lock().unwrap().iter().find(|seen| seen.file == COMPANION).and_then(|seen| seen.range.clone());
    assert_eq!(companion_range.as_deref(), Some("bytes=1000-"));
    assert_eq!(std::fs::read(dir.join(COMPANION)).unwrap(), companion_bytes());

    // Fetched again: every file is complete at its final name, so nothing is
    // requested. The size alone decides — the bytes are not hashed.
    std::fs::write(dir.join(SIDECAR), vec![b'x'; SIDECAR_BODY.len()]).unwrap();
    downloader(addr).fetch(&entry, &dir).await.expect("nothing to fetch");
    assert_eq!(state.requested().len(), 3, "no request for a complete file");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_file_at_its_final_name_with_another_size_is_refused_and_left_in_place() {
    // 02 AC 9: a final name holding another byte count is not this file and
    // not a resume point either: refused by name before any byte is
    // fetched, and left exactly as it was.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("wrong-size");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(ARTIFACT), b"someone else's file").unwrap();

    let err = downloader(addr).fetch(&entry(), &dir).await.expect_err("a wrong-size file must refuse the fetch");

    let message = err.to_string();
    assert!(message.contains(ARTIFACT) && message.contains("left alone"), "{message}");
    assert_eq!(std::fs::read(dir.join(ARTIFACT)).unwrap(), b"someone else's file");
    assert!(state.requested().is_empty(), "checked before anything is fetched: {:?}", state.requested());
    let _ = std::fs::remove_dir_all(&dir);
}

// ── in the background ───────────────────────────────────────────────────────

/// Every byte [`entry`] pins: the sidecar's and the artifact's.
fn entry_bytes() -> u64 {
    (SIDECAR_BODY.len() + artifact_bytes().len()) as u64
}

/// `download`'s bytes on disk, read until they are `want` (scheduling turns,
/// bounded): the endpoint has sent a held body's first bytes before the
/// download has written them.
async fn until_on_disk(download: &Download, want: u64) {
    for _ in 0..10_000 {
        if download.bytes_on_disk() == want {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    panic!("the bytes on disk never reached {want}: {}", download.bytes_on_disk());
}

/// The `Range` of each request for the artifact, in order.
fn artifact_ranges(state: &Served) -> Vec<Option<String>> {
    state.seen.lock().unwrap().iter().filter(|seen| seen.file == ARTIFACT).map(|seen| seen.range.clone()).collect()
}

#[tokio::test]
async fn a_download_in_the_background_reads_its_bytes_on_disk_while_it_runs() {
    // GitHub #375: started on a task of its own, the download goes on while
    // its caller does. Held mid-body, it is still running, and its reading
    // counts the sidecar it verified and the artifact's `.part` so far; let
    // through, it ends verified, every byte on disk.
    let (addr, state) = repo_server().await;
    *state.hold_after.lock().unwrap() = Some(4096);
    let dir = temp_dir("background");

    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");

    until_on_disk(&download, SIDECAR_BODY.len() as u64 + 4096).await;
    assert_eq!(download.ended(), None, "held mid-body, it is still running");
    assert!(dir.join(SIDECAR).exists() && part(&dir, ARTIFACT).exists() && !dir.join(ARTIFACT).exists());
    state.release.notify_one();
    assert_eq!(download.wait().await, Ended::Fetched(dir.join(ARTIFACT)));
    assert_eq!(download.ended(), Some(Ended::Fetched(dir.join(ARTIFACT))), "and stays ended");
    assert_eq!(download.bytes_on_disk(), entry_bytes());
    assert_eq!(std::fs::read(dir.join(ARTIFACT)).unwrap(), artifact_bytes());
    assert!(!part(&dir, ARTIFACT).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_cancelled_download_stops_keeps_its_part_and_the_next_one_resumes_from_it() {
    // GitHub #375: a cancel stops a download even while the body it waits
    // on is held, through any handle on it. What it fetched stays — the
    // verified sidecar and the artifact's `.part`, exactly the bytes that
    // arrived — and the next transfer of the entry asks only for the rest.
    let (addr, state) = repo_server().await;
    *state.hold_after.lock().unwrap() = Some(4096);
    let dir = temp_dir("cancel");
    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");
    until_on_disk(&download, SIDECAR_BODY.len() as u64 + 4096).await;

    download.clone().cancel();

    assert_eq!(download.wait().await, Ended::Cancelled);
    assert_eq!(std::fs::metadata(part(&dir, ARTIFACT)).expect("the partial file stays").len(), 4096);
    assert_eq!(std::fs::read(dir.join(SIDECAR)).unwrap(), SIDECAR_BODY);
    assert!(!dir.join(ARTIFACT).exists());
    assert_eq!(download.bytes_on_disk(), SIDECAR_BODY.len() as u64 + 4096, "a cancelled download reads as what it fetched");

    *state.hold_after.lock().unwrap() = None;
    let path = downloader(addr).fetch(&entry(), &dir).await.expect("resumed");
    assert_eq!(std::fs::read(&path).unwrap(), artifact_bytes());
    assert_eq!(artifact_ranges(&state), [None, Some("bytes=4096-".to_owned())]);
    assert_eq!(state.requested(), [SIDECAR, ARTIFACT, ARTIFACT], "the verified sidecar is not fetched again");
    assert_eq!(state.sent(ARTIFACT), artifact_bytes().len(), "each byte of the artifact is sent once");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_download_cancelled_before_it_began_fetches_nothing() {
    // GitHub #375: the cancel is honoured wherever the download is, its
    // first request included. This test's runtime runs one task at a time,
    // so the download has not begun when the cancel is raised.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("cancel-first");
    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");

    download.cancel();

    assert_eq!(download.wait().await, Ended::Cancelled);
    assert!(state.requested().is_empty(), "{:?}", state.requested());
    assert_eq!(download.bytes_on_disk(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_download_that_fails_in_the_background_ends_with_its_reason() {
    // GitHub #375: a failure ends the download with the reason a fetch in
    // the foreground gives, apart from a cancel.
    let (addr, state) = repo_server().await;
    state.extra_bytes.store(1, Ordering::SeqCst);
    let dir = temp_dir("background-fail");
    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");

    let Ended::Failed(err) = download.wait().await else { panic!("a longer source fails the download") };

    assert!(err.to_string().contains("longer") && err.to_string().contains(ARTIFACT), "{err}");
    assert!(!dir.join(ARTIFACT).exists() && !part(&dir, ARTIFACT).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

// ── the endpoint and the token ──────────────────────────────────────────────

#[tokio::test]
async fn a_files_url_carries_the_endpoint_the_repo_the_revision_and_the_name() {
    // 02 AC 4: `{endpoint}/{repo}/resolve/{revision}/{file}`, an endpoint
    // with a path of its own (a proxy's) kept, the revision percent-encoded.
    let (addr, state) = repo_server_at("/mirror/hf").await;
    let mut entry = entry();
    entry.revision = "refs/pr/7".to_owned();
    let dir = temp_dir("url");
    let downloader = Downloader::new(&format!("http://{addr}/mirror/hf/"), None).expect("downloader");

    assert_eq!(
        downloader.url(&entry, SIDECAR),
        format!("http://{addr}/mirror/hf/ignis-test/model/resolve/refs%2Fpr%2F7/{SIDECAR}")
    );
    downloader.fetch(&entry, &dir).await.expect("fetched through the mirror's prefix");
    assert_eq!(
        *state.raw_paths.lock().unwrap(),
        [format!("/mirror/hf/ignis-test/model/resolve/refs%2Fpr%2F7/{SIDECAR}"), format!("/mirror/hf/ignis-test/model/resolve/refs%2Fpr%2F7/{ARTIFACT}")]
    );
    assert_eq!(*state.revisions.lock().unwrap(), ["refs/pr/7", "refs/pr/7"], "one segment, decoded back to the branch");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_token_goes_to_the_endpoint_and_never_across_a_redirect_to_another_host() {
    // 02 AC 6: two listeners. The endpoint (`127.0.0.1`) answers every file
    // with a redirect to the other under another host name (`localhost`, as
    // Hugging Face sends a large body from its CDN): the endpoint sees the
    // token, the other never does — and a resume's `Range` still reaches it.
    let (endpoint, at_endpoint) = repo_server().await;
    let (cdn, at_cdn) = repo_server().await;
    *at_endpoint.redirect_to.lock().unwrap() = Some(format!("http://localhost:{}", cdn.port()));
    let dir = temp_dir("redirect");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(part(&dir, ARTIFACT), &artifact_bytes()[..512]).unwrap();
    let downloader = Downloader::new(&format!("http://{endpoint}"), Some(ApiKey::new("tok-secret"))).expect("downloader");

    let path = downloader.fetch(&entry(), &dir).await.expect("fetched through the redirect");

    assert_eq!(std::fs::read(path).unwrap(), artifact_bytes());
    let to_endpoint = at_endpoint.seen.lock().unwrap().clone();
    let to_cdn = at_cdn.seen.lock().unwrap().clone();
    assert_eq!(to_endpoint.len(), 2, "{to_endpoint:?}");
    assert!(to_endpoint.iter().all(|seen| seen.authorization.as_deref() == Some("Bearer tok-secret")), "{to_endpoint:?}");
    assert_eq!(to_cdn.iter().map(|seen| seen.file.as_str()).collect::<Vec<_>>(), [SIDECAR, ARTIFACT]);
    assert!(to_cdn.iter().all(|seen| seen.authorization.is_none()), "the token crossed a redirect: {to_cdn:?}");
    assert_eq!(to_cdn[1].range.as_deref(), Some("bytes=512-"), "the range survives the hop");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn no_token_is_sent_when_none_was_chosen() {
    let (addr, state) = repo_server().await;
    let dir = temp_dir("no-token");
    downloader(addr).fetch(&entry(), &dir).await.expect("fetch");
    assert!(state.seen.lock().unwrap().iter().all(|seen| seen.authorization.is_none()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_token_never_appears_in_a_progress_line() {
    // 02 AC 7: the plain lines `model download` prints on stderr name the
    // URL — resuming, fetching, verifying — and never the header that
    // carried the token. The structured log is held to the same in
    // `tests/model_download_log.rs`, a binary of its own.
    let (addr, state) = repo_server().await;
    state.truncate_after.store(4096, Ordering::SeqCst);
    let dir = temp_dir("token-lines");
    let _ = downloader(addr).fetch(&entry(), &dir).await;
    state.truncate_after.store(0, Ordering::SeqCst);
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let collected = Arc::clone(&lines);
    let plain = Downloader::new(&format!("http://{addr}"), Some(ApiKey::new("tok-secret")))
        .expect("downloader")
        .reporting(Report::Lines(Arc::new(move |line: &str| collected.lock().unwrap().push(line.to_owned()))));
    plain.fetch(&entry(), &dir).await.expect("resumed");

    let lines = lines.lock().unwrap().clone();
    assert!(lines.iter().any(|line| line.contains(SIDECAR) && line.contains("kept")), "{lines:?}");
    assert!(lines.iter().any(|line| line.contains("resuming") && line.contains(&format!("http://{addr}/"))), "{lines:?}");
    assert!(lines.iter().any(|line| line.contains(ARTIFACT) && line.contains("verified")), "{lines:?}");
    for line in &lines {
        assert!(!line.contains("tok-secret"), "the token leaked: {line}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ── `ignis-server model download` ───────────────────────────────────────────

/// The filesystem `resolve_with` reads the catalog through: one file.
struct OneFile(PathBuf, String);

impl Files for OneFile {
    fn read(&self, path: &Path) -> std::io::Result<String> {
        if path == self.0 {
            Ok(self.1.clone())
        } else {
            Err(std::io::Error::new(std::io::ErrorKind::NotFound, "not here"))
        }
    }

    fn write(&self, _: &Path, _: &str) -> std::io::Result<()> {
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "read-only"))
    }

    fn exists(&self, path: &Path) -> bool {
        path == self.0
    }
}

/// An operator catalog listing the served repo as `test-model`.
fn operator_catalog() -> OneFile {
    let file = |f: &CatalogFile| format!("      - {{ name: {}, bytes: {}, sha256: \"{}\" }}\n", f.name, f.bytes, f.sha256);
    let entry = entry();
    let text = format!(
        "models:\n  - id: test-model\n    repo: {REPO}\n    revision: \"{REVISION}\"\n    artifact: {ARTIFACT}\n    card_class: 32\n    files:\n{}{}",
        file(&entry.files[0]),
        file(&entry.files[1])
    );
    OneFile(PathBuf::from("ops.catalog.yaml"), text)
}

/// `ignis-server <argv>` resolved as `main` resolves it, with no
/// environment but `HF_TOKEN` when given.
fn command(argv: &[&str], files: &OneFile) -> ModelCommand {
    let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
    match resolve_with(&argv, |_| None, files).expect("resolves") {
        ConfigOutcome::Model(command) => command,
        other => panic!("expected a model command, got {other:?}"),
    }
}

/// Run `command` as `main` does: what it printed, what it reported, and its
/// exit code.
async fn ran(command: ModelCommand) -> (String, Vec<String>, i32) {
    let mut out = Vec::new();
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let collected = Arc::clone(&lines);
    let code = run(command, &mut out, Arc::new(move |line: &str| collected.lock().unwrap().push(line.to_owned()))).await;
    let lines = lines.lock().unwrap().clone();
    (String::from_utf8(out).unwrap(), lines, code)
}

#[tokio::test]
async fn model_download_fetches_an_entry_into_the_download_path_and_prints_its_artifact() {
    // 02 AC 12: through the same resolution a start takes (the catalog named
    // by a flag, the endpoint too); `download.enabled` off changes nothing,
    // nothing is asked, and this test binary has no `cuda`. The artifact's
    // path on stdout, progress as lines, exit 0.
    let (addr, _state) = repo_server().await;
    let dir = temp_dir("cli");
    let endpoint = format!("http://{addr}");
    let files = operator_catalog();
    let dir_text = dir.display().to_string();
    let argv = ["model", "download", "test-model", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", &dir_text, "--download-enabled", "false"];

    let (stdout, progress, code) = ran(command(&argv, &files)).await;

    assert_eq!(code, 0, "{progress:?}");
    assert_eq!(stdout.trim(), dir.join(ARTIFACT).display().to_string());
    assert_eq!(std::fs::read(dir.join(ARTIFACT)).unwrap(), artifact_bytes());
    assert!(progress.iter().any(|line| line.starts_with("test-model:") && line.contains(&endpoint)), "{progress:?}");
    assert!(progress.iter().any(|line| line.contains(SIDECAR) && line.contains("verified")), "{progress:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// An operator catalog listing the served repo's `.ignis` file alone as
/// `test-ignis`, pinned to `sha256`: an entry of one file and no sidecar, as
/// the built-in Qwen4-35B-A3B's is.
fn ignis_catalog(sha256: &str) -> OneFile {
    let bytes = ignis_bytes().len();
    let text = format!(
        "models:
  - id: test-ignis
    repo: {REPO}
    revision: \"{REVISION}\"
    artifact: {IGNIS}
    card_class: 32
    generation: blackwell
    files:
      - {{ name: {IGNIS}, bytes: {bytes}, sha256: \"{sha256}\" }}
"
    );
    OneFile(PathBuf::from("ops.catalog.yaml"), text)
}

#[tokio::test]
async fn model_download_fetches_an_entry_of_one_ignis_file_and_checks_it() {
    // GitHub #808: the one file is the whole entry. It alone is asked for, no
    // sidecar, checked against its pins and printed; pinned to other bytes,
    // the same body is refused, nonzero, and nothing lands at its name.
    let (addr, state) = repo_server().await;
    let endpoint = format!("http://{addr}");
    let pinned_ignis = pinned(IGNIS, &ignis_bytes());
    for (sha256, verifies) in [(pinned_ignis.sha256.clone(), true), (sha256_hex(b"another model"), false)] {
        let dir = temp_dir("cli-ignis");
        let dir_text = dir.display().to_string();
        let argv = ["model", "download", "test-ignis", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", &dir_text];

        let (stdout, progress, code) = ran(command(&argv, &ignis_catalog(&sha256))).await;

        if verifies {
            assert_eq!(code, 0, "{progress:?}");
            assert_eq!(stdout.trim(), dir.join(IGNIS).display().to_string());
            assert_eq!(state.requested(), [IGNIS], "{progress:?}");
            assert_eq!(std::fs::read(dir.join(IGNIS)).unwrap(), ignis_bytes());
            assert!(progress.iter().any(|line| line.contains(IGNIS) && line.contains("verified")), "{progress:?}");
        } else {
            assert_ne!(code, 0, "{progress:?}");
            assert!(stdout.is_empty(), "{stdout}");
            assert!(progress.iter().any(|line| line.starts_with("test-ignis: failed")), "{progress:?}");
            assert!(!dir.join(IGNIS).exists(), "nothing unverified at its name");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn model_download_beside_an_artifact_placed_by_hand_fetches_its_sidecar_alone() {
    // GitHub #497: the command a start refused for a missing sidecar names.
    // The artifact is already there at its published size, so it is kept
    // and not one byte of it is fetched; the sidecar alone is, and verified.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("cli-sidecar-alone");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(ARTIFACT), artifact_bytes()).unwrap();
    let endpoint = format!("http://{addr}");
    let dir_text = dir.display().to_string();
    let argv = ["model", "download", "test-model", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", &dir_text];

    let (stdout, progress, code) = ran(command(&argv, &operator_catalog())).await;

    assert_eq!(code, 0, "{progress:?}");
    assert_eq!(stdout.trim(), dir.join(ARTIFACT).display().to_string());
    assert_eq!(state.requested(), [SIDECAR], "{progress:?}");
    assert_eq!(state.sent(ARTIFACT), 0);
    assert_eq!(std::fs::read(dir.join(SIDECAR)).unwrap(), SIDECAR_BODY);
    assert!(progress.iter().any(|line| line.contains(ARTIFACT) && line.contains("kept")), "{progress:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn model_download_prints_the_entrys_license_and_its_link_before_it_fetches() {
    // ADR 0078: the license an entry states is printed first, as an
    // identifier and a link, with no acceptance step; an entry that states
    // none prints no license line.
    let (addr, _state) = repo_server().await;
    let endpoint = format!("http://{addr}");
    let mut stated = operator_catalog();
    stated.1 = stated.1.replace("    card_class: 32
", "    card_class: 32
    license: { id: acme-1.0, url: \"https://acme.example/LICENSE\" }
");
    for (files, license) in [(stated, true), (operator_catalog(), false)] {
        let dir = temp_dir("cli-license");
        let dir_text = dir.display().to_string();
        let argv = ["model", "download", "test-model", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", &dir_text];

        let (_stdout, progress, code) = ran(command(&argv, &files)).await;

        assert_eq!(code, 0, "{progress:?}");
        let said = progress.iter().position(|line| line.contains("license acme-1.0") && line.contains("https://acme.example/LICENSE"));
        assert_eq!(said.is_some(), license, "{progress:?}");
        if let Some(said) = said {
            let first_fetch = progress.iter().position(|line| line.contains("fetching")).expect("the fetch is reported");
            assert!(said < first_fetch, "the license comes before the fetch: {progress:?}");
        } else {
            assert!(!progress.iter().any(|line| line.contains(": license ")), "{progress:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test]
async fn model_download_out_puts_it_elsewhere_and_no_id_fetches_the_configured_model() {
    // 02 AC 12: `--out` wins over `download.path`; with no id named, the
    // configured `model.id` is the one fetched.
    let (addr, _state) = repo_server().await;
    let out = temp_dir("cli-out");
    let endpoint = format!("http://{addr}");
    let files = operator_catalog();
    let out_text = out.display().to_string();
    let argv = ["model", "download", "--out", &out_text, "--model-id", "test-model", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", "never-used"];

    let (stdout, progress, code) = ran(command(&argv, &files)).await;

    assert_eq!(code, 0, "{progress:?}");
    assert_eq!(stdout.trim(), out.join(ARTIFACT).display().to_string());
    assert!(out.join(SIDECAR).exists());
    assert!(!Path::new("never-used").exists());
    let _ = std::fs::remove_dir_all(&out);
}

#[tokio::test]
async fn model_download_refuses_an_entry_the_folder_has_no_room_for_before_any_byte() {
    // GitHub #378: the command checks the room as the server does, before
    // each entry: its bytes still missing plus `download.free_margin` above
    // the free space refuse it, both numbers named, nonzero exit. Nothing is
    // requested, and the folder, which did not exist, is not even created.
    // The short disk is the margin itself, set larger than any disk.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("cli-no-room");
    let endpoint = format!("http://{addr}");
    let files = operator_catalog();
    let dir_text = dir.display().to_string();
    let argv = ["model", "download", "test-model", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", &dir_text, "--download-free-margin", "1000000G"];

    let (stdout, progress, code) = ran(command(&argv, &files)).await;

    assert_ne!(code, 0, "{progress:?}");
    assert!(stdout.is_empty(), "{stdout}");
    let needed = format!("{} bytes needed", 1_000_000u64 * (1 << 30) + entry_bytes());
    assert!(
        progress.iter().any(|line| line.starts_with("test-model: failed") && line.contains(&needed) && line.contains("bytes free") && line.contains("download.free_margin")),
        "{progress:?}"
    );
    assert!(state.requested().is_empty(), "{:?}", state.requested());
    assert!(!dir.exists(), "nothing written");

    // An entry with nothing missing writes nothing: never refused for room.
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(SIDECAR), SIDECAR_BODY).unwrap();
    std::fs::write(dir.join(ARTIFACT), artifact_bytes()).unwrap();
    let (stdout, progress, code) = ran(command(&argv, &files)).await;
    assert_eq!(code, 0, "{progress:?}");
    assert_eq!(stdout.trim(), dir.join(ARTIFACT).display().to_string());
    assert!(state.requested().is_empty(), "{:?}", state.requested());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn model_download_exits_nonzero_when_an_entry_does_not_verify() {
    // 02 AC 12: a failure is a nonzero exit, its reason on the progress
    // stream; nothing unverified is printed as fetched.
    let (addr, state) = repo_server().await;
    state.extra_bytes.store(1, Ordering::SeqCst);
    let dir = temp_dir("cli-fail");
    let endpoint = format!("http://{addr}");
    let files = operator_catalog();
    let dir_text = dir.display().to_string();
    let argv = ["model", "download", "test-model", "--download-catalog", "ops.catalog.yaml", "--download-endpoint", &endpoint, "--download-path", &dir_text];

    let (stdout, progress, code) = ran(command(&argv, &files)).await;

    assert_ne!(code, 0);
    assert!(stdout.is_empty(), "{stdout}");
    assert!(progress.iter().any(|line| line.contains("test-model: failed") && line.contains("longer")), "{progress:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ── one writer per entry ────────────────────────────────────────────────────

/// The entry's lock in `dir`: `<artifact>.lock` beside its files.
fn lock_file(dir: &Path) -> PathBuf {
    dir.join(format!("{ARTIFACT}.lock"))
}

#[tokio::test]
async fn a_download_holds_its_entry_and_a_fetch_of_the_same_entry_is_refused_saying_so() {
    // GitHub #379: whichever starts first holds the entry's lock in the
    // models folder for the length of its fetch; a second fetch of the
    // entry is refused, saying the entry is being downloaded, and touches
    // nothing: no request, the first one's `.part` as it was.
    let (addr, state) = repo_server().await;
    *state.hold_after.lock().unwrap() = Some(4096);
    let dir = temp_dir("lock-held");
    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");
    until_on_disk(&download, SIDECAR_BODY.len() as u64 + 4096).await;

    let err = downloader(addr).fetch(&entry(), &dir).await.expect_err("one writer per entry");

    let message = err.to_string();
    assert!(message.contains("test-model is already being downloaded") && message.contains(&lock_file(&dir).display().to_string()), "{message}");
    assert!(message.contains(&format!("by a server (process {})", std::process::id())), "it names the holder: {message}");
    assert_eq!(state.requested(), [SIDECAR, ARTIFACT], "the refused fetch sent nothing");
    assert_eq!(std::fs::metadata(part(&dir, ARTIFACT)).unwrap().len(), 4096, "and wrote nothing");
    assert_eq!(download.ended(), None, "the first one still runs");
    state.release.notify_one();
    assert_eq!(download.wait().await, Ended::Fetched(dir.join(ARTIFACT)));
    // Released once it ended: the next fetch of the entry takes it.
    downloader(addr).fetch(&entry(), &dir).await.expect("free again after a success");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_entry_is_free_again_once_its_download_was_cancelled_or_failed() {
    // GitHub #379: the lock goes with the download however it ends. A
    // cancelled one leaves its `.part` and the entry free, so the next
    // fetch resumes it; a failed one leaves the entry free for the next
    // attempt, which lands.
    let (addr, state) = repo_server().await;
    *state.hold_after.lock().unwrap() = Some(4096);
    let dir = temp_dir("lock-cancel");
    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");
    until_on_disk(&download, SIDECAR_BODY.len() as u64 + 4096).await;
    download.cancel();
    assert_eq!(download.wait().await, Ended::Cancelled);
    *state.hold_after.lock().unwrap() = None;
    let path = downloader(addr).fetch(&entry(), &dir).await.expect("free after a cancel, and resumed");
    assert_eq!(std::fs::read(path).unwrap(), artifact_bytes());
    assert_eq!(artifact_ranges(&state), [None, Some("bytes=4096-".to_owned())]);
    let _ = std::fs::remove_dir_all(&dir);

    let (addr, state) = repo_server().await;
    state.extra_bytes.store(1, Ordering::SeqCst);
    let dir = temp_dir("lock-fail");
    let failed = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");
    assert!(matches!(failed.wait().await, Ended::Failed(_)));
    state.extra_bytes.store(0, Ordering::SeqCst);
    let again = downloader(addr).start(entry(), dir.clone()).expect("free after a failure");
    assert_eq!(again.wait().await, Ended::Fetched(dir.join(ARTIFACT)));
    let _ = std::fs::remove_dir_all(&dir);
}

/// An entry of its own: another id, another file, served by the same repo.
fn other_entry() -> CatalogEntry {
    CatalogEntry {
        id: "other-model".to_owned(),
        artifact: COMPANION.to_owned(),
        files: vec![pinned(COMPANION, &companion_bytes())],
        ..entry()
    }
}

#[tokio::test]
async fn two_different_entries_are_fetched_into_one_folder_at_the_same_time() {
    // GitHub #379: the lock is the entry's, not the folder's: while one
    // entry's download is held mid-body, another entry lands beside it.
    let (addr, state) = repo_server().await;
    *state.hold_after.lock().unwrap() = Some(4096);
    let dir = temp_dir("lock-two");
    let download = downloader(addr).start(entry(), dir.clone()).expect("the entry is free");
    until_on_disk(&download, SIDECAR_BODY.len() as u64 + 4096).await;

    let path = downloader(addr).fetch(&other_entry(), &dir).await.expect("another entry is not locked");

    assert_eq!(std::fs::read(path).unwrap(), companion_bytes());
    assert_eq!(download.ended(), None, "the first one still runs");
    state.release.notify_one();
    assert_eq!(download.wait().await, Ended::Fetched(dir.join(ARTIFACT)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_lock_holds_across_processes_and_dies_with_the_process_holding_it() {
    // GitHub #379: the real binary's `model download`, held mid-body by the
    // endpoint, holds the entry: a fetch in this process is refused saying
    // so. Killed there, as a crash or a `kill -9` would end it, it leaves
    // the entry free — the operating system dropped its lock with its
    // files — and the next fetch resumes what it left and lands.
    use tokio::io::AsyncBufReadExt;

    let (addr, state) = repo_server().await;
    *state.hold_after.lock().unwrap() = Some(4096);
    let dir = temp_dir("lock-process");
    let home = temp_dir("lock-process-home");
    std::fs::create_dir_all(&home).unwrap();
    let catalog = home.join("ops.catalog.yaml");
    std::fs::write(&catalog, operator_catalog().1).unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_ignis-server"))
        .args(["model", "download", "test-model", "--download-catalog", catalog.to_str().unwrap()])
        .args(["--download-endpoint", &format!("http://{addr}"), "--download-path", dir.to_str().unwrap()])
        // No config file on the machine, no token from it.
        .current_dir(&home)
        .env("APPDATA", &home)
        .env("XDG_CONFIG_HOME", &home)
        .env_remove("IGNIS_CONFIG")
        .env_remove("IGNIS_PROFILE")
        .env_remove("IGNIS_DOWNLOAD_TOKEN")
        .env_remove("HF_TOKEN")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn ignis-server model download");
    let mut progress = tokio::io::BufReader::new(child.stderr.take().unwrap()).lines();
    let fetching = format!("{ARTIFACT}: fetching");
    let mut seen = Vec::new();
    // Its artifact's request went out: it holds the entry, the body held.
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        while let Some(line) = progress.next_line().await.expect("its stderr") {
            seen.push(line);
            if seen.last().unwrap().starts_with(&fetching) {
                return;
            }
        }
        panic!("it ended before fetching its artifact: {seen:?}");
    })
    .await
    .unwrap_or_else(|_| panic!("no `{fetching}` line: {seen:?}"));

    let err = downloader(addr).fetch(&entry(), &dir).await.expect_err("held by the other process");
    assert!(err.to_string().contains("test-model is already being downloaded"), "{err}");
    // Story 17: the refused side reads who holds it from the lock file, the
    // other process's own note, on Windows as on Linux.
    let holder = format!("by `ignis-server model download` (process {}), which holds", child.id().expect("it runs"));
    assert!(err.to_string().contains(&holder), "it names the holder: {err}");

    child.kill().await.expect("killed");
    *state.hold_after.lock().unwrap() = None;
    let path = downloader(addr).fetch(&entry(), &dir).await.expect("free once its holder died");
    assert_eq!(std::fs::read(path).unwrap(), artifact_bytes());
    let _ = (std::fs::remove_dir_all(&dir), std::fs::remove_dir_all(&home));
}

#[tokio::test]
async fn a_lock_that_cannot_be_opened_refuses_the_fetch_naming_it_and_is_not_a_held_one() {
    // GitHub #379: a lock file that cannot be opened (a directory under its
    // name here) refuses the fetch before anything is fetched, saying why —
    // and not as an entry being downloaded, which it is not.
    let (addr, state) = repo_server().await;
    let dir = temp_dir("lock-unopenable");
    std::fs::create_dir_all(lock_file(&dir)).unwrap();

    let err = downloader(addr).fetch(&entry(), &dir).await.expect_err("no lock, no fetch");
    assert!(err.to_string().starts_with("cannot open the lock") && err.to_string().contains(&lock_file(&dir).display().to_string()), "{err}");
    let Err(NotLocked::Failed(_)) = downloader(addr).start(entry(), dir.clone()) else { panic!("a lock that cannot be opened is no held one") };
    assert!(state.requested().is_empty(), "{:?}", state.requested());
    let _ = std::fs::remove_dir_all(&dir);
}
