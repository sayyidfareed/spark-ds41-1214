//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, Submit, Tokens, VERSION};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, oneshot, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

struct Pending {
    tx: mpsc::UnboundedSender<Event>,
    n_top: u32,
    on_done: Option<Box<dyn FnOnce(DoneReason) + Send>>,
}

impl Pending {
    fn complete(self, done: Done) {
        if let Some(on_done) = self.on_done {
            on_done(done.reason);
        }
        let _ = self.tx.send(Event::Done(done));
    }
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    forgets: HashMap<u64, oneshot::Sender<Result<u32, String>>>,
}

struct Inner {
    path: PathBuf,
    quiet: bool,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    generation_tokens: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        Self::start_with_quiet(path, false)
    }

    pub fn start_with_quiet(path: PathBuf, quiet: bool) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            quiet,
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            generation_tokens: AtomicU64::new(0),
            info,
        });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    pub(crate) fn generation_tokens(&self) -> u64 {
        self.inner.generation_tokens.load(Ordering::Relaxed)
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done.
    pub fn submit(&self, s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        self.submit_with_done(s, None)
    }

    /// Run cleanup once on terminal delivery or loss of a successfully submitted request,
    /// even if its event receiver has gone away.
    pub fn submit_with_done(
        &self,
        mut s: Submit,
        on_done: Option<Box<dyn FnOnce(DoneReason) + Send>>,
    ) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        s.req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let mut c = self.inner.conn.lock().unwrap();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        let req_id = s.req_id;
        c.pending.insert(req_id, Pending { tx, n_top: if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 }, on_done });
        // encoded from the request itself, which is dropped with it: a request with images carries their
        // rows (10 KiB each), and a clone here was one more copy of them
        if wtx.send(Frame::Submit(s).encode()).is_err() {
            c.pending.remove(&req_id);
            return Err("engine not connected".into());
        }
        Ok((req_id, rx))
    }

    pub fn cancel(&self, req_id: u64) {
        self.send(Frame::Cancel { req_id });
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    pub async fn secure_forget(&self) -> Result<u32, String> {
        let req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut c = self.inner.conn.lock().unwrap();
            let wtx = c.tx.clone().ok_or("engine not connected")?;
            c.forgets.insert(req_id, tx);
            if wtx.send(Frame::SecureForget { req_id }.encode()).is_err() {
                c.forgets.remove(&req_id);
                return Err("engine not connected".into());
            }
        }
        rx.await.map_err(|_| "engine connection lost".to_string())?
    }

    fn send(&self, f: Frame) {
        if let Some(tx) = &self.inner.conn.lock().unwrap().tx {
            let _ = tx.send(f.encode());
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => if !inner.quiet { eprintln!("engine: connection closed"); },
                    Err(e) => if !inner.quiet { eprintln!("engine: connection lost: {e}"); },
                }
                let (pending, forgets) = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    (std::mem::take(&mut c.pending), std::mem::take(&mut c.forgets))
                };
                for (_, ftx) in forgets {
                    let _ = ftx.send(Err("engine connection lost".into()));
                }
                for (req_id, p) in pending {
                    p.complete(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                    });
                }
            }
            Err(e) => {
                if !logged_down {
                    if !inner.quiet {
                        eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    }
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    wr.write_all(&Frame::Hello { version: VERSION }.encode()).await.map_err(|e| e.to_string())?;
    let (ty, p) = read_frame(&mut rd).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let hello = match Frame::decode(ty, &p, |_| 0)? {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if hello.version != VERSION {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", hello.version));
    }
    if !inner.quiet {
        eprintln!(
            "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
            inner.path.display(),
            hello.name,
            hello.max_context,
            hello.vocab_size,
            hello.eos_id,
            hello.max_sessions
        );
    }
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    inner.conn.lock().unwrap().tx = Some(tx);
    inner.info.send_replace(Some(hello));
    let mut writer = tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    // Terminal callbacks may wait for the session table while another request tokenizes.
    // Process them in arrival order off the socket reader, with one blocking job at a time.
    let (cleanup_tx, mut cleanup_rx) = mpsc::unbounded_channel::<(Pending, Done)>();
    let quiet = inner.quiet;
    let cleanup = tokio::spawn(async move {
        while let Some((pending, done)) = cleanup_rx.recv().await {
            let completion = tokio::task::spawn_blocking(move || pending.complete(done));
            if completion.await.is_err() && !quiet {
                eprintln!("engine: terminal cleanup failed");
            }
        }
    });
    let result = loop {
        let incoming = tokio::select! {
            incoming = read_frame(&mut rd) => incoming,
            _ = &mut writer => break Err("engine writer closed".into()),
        };
        let (ty, p) = match incoming {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        let frame = {
            let c = inner.conn.lock().unwrap();
            Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
        };
        match frame {
            Ok(Frame::Tokens(t)) => {
                // The engine has already generated these IDs even if the HTTP request stops reading.
                // Quiet/secure connections never accumulate token counters.
                if !inner.quiet {
                    inner.generation_tokens.fetch_add(t.ids.len() as u64, Ordering::Relaxed);
                }
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&t.req_id) {
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Done(d)) => {
                let p = inner.conn.lock().unwrap().pending.remove(&d.req_id);
                if let Some(p) = p {
                    if p.on_done.is_some() {
                        if let Err(mpsc::error::SendError((p, d))) = cleanup_tx.send((p, d)) {
                            inner.conn.lock().unwrap().pending.insert(d.req_id, p);
                            break Err("terminal cleanup stopped".into());
                        }
                    } else {
                        p.complete(d);
                    }
                }
            }
            Ok(Frame::SecureForgetAck { req_id, forgotten }) => {
                let ftx = inner.conn.lock().unwrap().forgets.remove(&req_id);
                if let Some(ftx) = ftx {
                    let _ = ftx.send(Ok(forgotten));
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    inner.conn.lock().unwrap().tx = None;
    inner.info.send_replace(None);
    writer.abort();
    drop(cleanup_tx);
    cleanup.await.map_err(|e| e.to_string())?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn generation_counts_tokens_before_delivery_and_after_receiver_drop() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let (socket, mut peer) = UnixStream::pair().unwrap();
            let (info, _) = watch::channel(None);
            let inner = Arc::new(Inner {
                path: PathBuf::new(),
                quiet: false,
                conn: Mutex::new(Conn::default()),
                next_req: AtomicU64::new(1),
                generation_tokens: AtomicU64::new(0),
                info,
            });
            let client = EngineClient { inner: inner.clone() };
            let task = tokio::spawn(async move { connection(&inner, socket).await });
            let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Hello { version: VERSION }));
            let hello = Frame::HelloEngine(HelloEngine { version: VERSION, max_context: 128, vocab_size: 10, eos_id: 1, max_sessions: 2, name: "test".into() });
            peer.write_all(&hello.encode()).await.unwrap();
            assert!(client.wait_connected(Duration::from_secs(2)).await.is_some());

            let submit = |session_id| Submit {
                req_id: 0,
                session_id,
                base_session_id: 0,
                seed: 0,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_new_tokens: 9,
                flags: 0,
                n_top_logprobs: 0,
                prefix_hint: 0,
                stop_ids: vec![1],
                prompt: vec![4],
                images: None,
                prediction: Vec::new(),
            };
            let (request, pending) = client.submit(submit(1)).unwrap();
            let (marker, mut marker_events) = client.submit(submit(2)).unwrap();
            for req_id in [request, marker] {
                let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
                assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Submit(s) if s.req_id == req_id));
            }

            let tokens = |ids| Frame::Tokens(Tokens { req_id: request, ids, logprobs: None, top: None }).encode();
            peer.write_all(&tokens(vec![5, 6, 7])).await.unwrap();
            let done = Frame::Done(Done {
                req_id: marker, reason: DoneReason::Cancelled, prompt_tokens: 1, cached_tokens: 0,
                completion_tokens: 0, queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new(),
            });
            peer.write_all(&done.encode()).await.unwrap();
            assert!(matches!(marker_events.recv().await, Some(Event::Done(d)) if d.req_id == marker));
            assert_eq!(pending.len(), 1, "the first tokens are still buffered for the HTTP request");
            assert_eq!(client.generation_tokens(), 3, "decoded tokens count before HTTP delivery");

            drop(pending);
            peer.write_all(&tokens(vec![8, 9])).await.unwrap();
            drop(peer);
            task.await.unwrap().unwrap();
            assert_eq!(client.generation_tokens(), 5, "decoded tokens count after the HTTP request drops");
        }).await.expect("rank-zero exchange timed out");
    }

    #[tokio::test]
    async fn quiet_secure_engine_never_counts_generation_tokens() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let (socket, mut peer) = UnixStream::pair().unwrap();
            let (info, _) = watch::channel(None);
            let inner = Arc::new(Inner {
                path: PathBuf::new(),
                quiet: true,
                conn: Mutex::new(Conn::default()),
                next_req: AtomicU64::new(1),
                generation_tokens: AtomicU64::new(0),
                info,
            });
            let client = EngineClient { inner: inner.clone() };
            let task = tokio::spawn(async move { connection(&inner, socket).await });
            let _ = read_frame(&mut peer).await.unwrap().unwrap();
            let hello = Frame::HelloEngine(HelloEngine { version: VERSION, max_context: 128, vocab_size: 10, eos_id: 1, max_sessions: 2, name: "test".into() });
            peer.write_all(&hello.encode()).await.unwrap();
            assert!(client.wait_connected(Duration::from_secs(2)).await.is_some());
            peer.write_all(&Frame::Tokens(Tokens { req_id: 99, ids: vec![5, 6, 7], logprobs: None, top: None }).encode()).await.unwrap();
            drop(peer);
            task.await.unwrap().unwrap();
            assert_eq!(client.generation_tokens(), 0);
        }).await.expect("secure quiet test timed out");
    }
}
