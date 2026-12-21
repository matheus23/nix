use std::{
    net::SocketAddr,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context as TaskContext, Poll},
};

use anyhow::{Result, anyhow};
use bytes::Bytes;
use http::{HeaderValue, Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Empty, Full, combinators::BoxBody};
use hyper::{
    body::{Body, Frame, Incoming},
    service::service_fn,
};
use hyper_util::rt::TokioIo;
use iroh::{
    endpoint::{Connection, RecvStream},
    protocol::{AcceptError, ProtocolHandler},
};
use tokio::net::{TcpListener, TcpStream};
use tracing::{debug, info, warn};

use crate::{
    peers::PeerManager,
    protocol::{
        CacheRequest, CacheResponseHead, CacheStatsSnapshot, NIX_CACHE_ALPN, is_allowed_cache_path,
        read_json, write_json,
    },
};

type ProxyBody = BoxBody<Bytes, anyhow::Error>;

#[derive(Default)]
pub struct CacheStats {
    requests: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    peer_errors: AtomicU64,
    bytes_served: AtomicU64,
}

impl CacheStats {
    pub fn snapshot(&self) -> CacheStatsSnapshot {
        CacheStatsSnapshot {
            requests: self.requests.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            peer_errors: self.peer_errors.load(Ordering::Relaxed),
            bytes_served: self.bytes_served.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone)]
pub struct NixCacheHandler {
    peers: Arc<PeerManager>,
    harmonia_addr: SocketAddr,
}

impl std::fmt::Debug for NixCacheHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NixCacheHandler")
            .field("harmonia_addr", &self.harmonia_addr)
            .finish()
    }
}

impl NixCacheHandler {
    pub fn new(peers: Arc<PeerManager>, harmonia_addr: SocketAddr) -> Self {
        Self {
            peers,
            harmonia_addr,
        }
    }
}

impl ProtocolHandler for NixCacheHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let remote = connection.remote_id();
        if !self.peers.is_allowed(&remote) {
            warn!(id = %remote.fmt_short(), "rejected unauthorized nix-cache peer");
            connection.close(1u32.into(), b"unauthorized");
            return Ok(());
        }

        let peer_name = self.peers.peer_name(&remote);
        debug!(peer = %peer_name, "accepted nix-cache connection");

        loop {
            let (send, recv) = match connection.accept_bi().await {
                Ok(pair) => pair,
                Err(_) => break,
            };
            let harmonia_addr = self.harmonia_addr;
            let peer_name = peer_name.clone();
            tokio::spawn(async move {
                if let Err(err) = handle_cache_stream(send, recv, harmonia_addr).await {
                    debug!(peer = %peer_name, %err, "nix-cache stream ended with error");
                }
            });
        }
        Ok(())
    }
}

async fn handle_cache_stream(
    mut send: iroh::endpoint::SendStream,
    mut recv: RecvStream,
    harmonia_addr: SocketAddr,
) -> Result<()> {
    let req: CacheRequest = read_json(&mut recv).await?;
    let method = match req.method.as_str() {
        "GET" => Method::GET,
        "HEAD" => Method::HEAD,
        _ => {
            write_json(
                &mut send,
                &CacheResponseHead {
                    status: StatusCode::METHOD_NOT_ALLOWED.as_u16(),
                    content_type: None,
                    content_encoding: None,
                    content_length: None,
                },
            )
            .await?;
            send.finish()?;
            return Ok(());
        }
    };

    if !is_allowed_cache_path(&req.path) {
        write_json(
            &mut send,
            &CacheResponseHead {
                status: StatusCode::FORBIDDEN.as_u16(),
                content_type: None,
                content_encoding: None,
                content_length: None,
            },
        )
        .await?;
        send.finish()?;
        return Ok(());
    }

    let tcp = match TcpStream::connect(harmonia_addr).await {
        Ok(s) => s,
        Err(err) => {
            warn!(%harmonia_addr, %err, "failed to connect to local harmonia");
            write_json(
                &mut send,
                &CacheResponseHead {
                    status: StatusCode::BAD_GATEWAY.as_u16(),
                    content_type: None,
                    content_encoding: None,
                    content_length: None,
                },
            )
            .await?;
            send.finish()?;
            return Ok(());
        }
    };

    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(tcp)).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let http_req = Request::builder()
        .method(method.clone())
        .uri(&req.path)
        .header(header::HOST, harmonia_addr.to_string())
        .body(Empty::<Bytes>::new())?;

    let resp = sender.send_request(http_req).await?;
    let head = CacheResponseHead {
        status: resp.status().as_u16(),
        content_type: resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned),
        content_encoding: resp
            .headers()
            .get(header::CONTENT_ENCODING)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned),
        content_length: resp
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse().ok()),
    };

    write_json(&mut send, &head).await?;

    if method != Method::HEAD {
        let mut body = resp.into_body();
        while let Some(frame) = body.frame().await {
            let frame = frame?;
            if let Some(data) = frame.into_data().ok()
                && !data.is_empty()
            {
                send.write_all(&data).await?;
            }
        }
    }

    send.finish()?;
    Ok(())
}

pub async fn run_http_proxy(
    listen_addr: SocketAddr,
    peers: Arc<PeerManager>,
    stats: Arc<CacheStats>,
) -> Result<()> {
    let listener = TcpListener::bind(listen_addr).await?;
    info!(%listen_addr, "nix binary cache proxy listening");

    loop {
        let (stream, _) = listener.accept().await?;
        let peers = peers.clone();
        let stats = stats.clone();
        tokio::spawn(async move {
            let svc = service_fn(move |req: Request<Incoming>| {
                proxy_request(req, peers.clone(), stats.clone())
            });
            if let Err(err) = hyper::server::conn::http1::Builder::new()
                .keep_alive(true)
                .serve_connection(TokioIo::new(stream), svc)
                .await
            {
                debug!(%err, "http proxy connection closed");
            }
        });
    }
}

async fn proxy_request(
    req: Request<Incoming>,
    peers: Arc<PeerManager>,
    stats: Arc<CacheStats>,
) -> Result<Response<ProxyBody>, std::convert::Infallible> {
    let method = req.method().clone();
    if method != Method::GET && method != Method::HEAD {
        return Ok(simple_response(StatusCode::METHOD_NOT_ALLOWED));
    }

    let path = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or_else(|| req.uri().path())
        .to_string();
    if !is_allowed_cache_path(&path) {
        return Ok(simple_response(StatusCode::NOT_FOUND));
    }

    stats.requests.fetch_add(1, Ordering::Relaxed);

    let ordered = peers.ordered_peers();
    if ordered.is_empty() {
        stats.misses.fetch_add(1, Ordering::Relaxed);
        return Ok(simple_response(StatusCode::NOT_FOUND));
    }

    for peer in ordered {
        let conn = match peers.connect_cache(peer).await {
            Ok(c) => c,
            Err(err) => {
                debug!(peer = %peers.peer_name(&peer), %err, "peer unavailable for cache");
                stats.peer_errors.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };

        let (mut send, mut recv) = match conn.open_bi().await {
            Ok(pair) => pair,
            Err(err) => {
                debug!(peer = %peers.peer_name(&peer), %err, "failed to open cache stream");
                peers.invalidate(peer, NIX_CACHE_ALPN);
                stats.peer_errors.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };

        let cache_req = CacheRequest {
            method: method.as_str().to_string(),
            path: path.clone(),
        };
        if let Err(err) = write_json(&mut send, &cache_req).await {
            debug!(%err, "failed writing cache request");
            peers.invalidate(peer, NIX_CACHE_ALPN);
            stats.peer_errors.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let _ = send.finish();

        let head: CacheResponseHead = match read_json(&mut recv).await {
            Ok(h) => h,
            Err(err) => {
                debug!(%err, "failed reading cache response head");
                peers.invalidate(peer, NIX_CACHE_ALPN);
                stats.peer_errors.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };

        if head.status == StatusCode::NOT_FOUND.as_u16() {
            continue;
        }

        if head.status >= 500 {
            stats.peer_errors.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        if head.status == StatusCode::OK.as_u16() {
            stats.hits.fetch_add(1, Ordering::Relaxed);
        }

        let status = StatusCode::from_u16(head.status).unwrap_or(StatusCode::BAD_GATEWAY);
        let mut builder = Response::builder().status(status);
        if let Some(ct) = head.content_type
            && let Ok(val) = HeaderValue::from_str(&ct)
        {
            builder = builder.header(header::CONTENT_TYPE, val);
        }
        if let Some(ce) = head.content_encoding
            && let Ok(val) = HeaderValue::from_str(&ce)
        {
            builder = builder.header(header::CONTENT_ENCODING, val);
        }
        if let Some(cl) = head.content_length {
            builder = builder.header(header::CONTENT_LENGTH, cl);
        }

        let body: ProxyBody = if method == Method::HEAD {
            Empty::<Bytes>::new()
                .map_err(|never| match never {})
                .boxed()
        } else {
            RecvStreamBody::new(recv, stats.clone()).boxed()
        };

        return Ok(builder
            .body(body)
            .unwrap_or_else(|_| simple_response(StatusCode::INTERNAL_SERVER_ERROR)));
    }

    stats.misses.fetch_add(1, Ordering::Relaxed);
    Ok(simple_response(StatusCode::NOT_FOUND))
}

fn simple_response(status: StatusCode) -> Response<ProxyBody> {
    Response::builder()
        .status(status)
        .body(
            Full::new(Bytes::new())
                .map_err(|never| match never {})
                .boxed(),
        )
        .unwrap()
}

struct RecvStreamBody {
    recv: RecvStream,
    buf: Vec<u8>,
    stats: Arc<CacheStats>,
    done: bool,
}

impl RecvStreamBody {
    fn new(recv: RecvStream, stats: Arc<CacheStats>) -> Self {
        Self {
            recv,
            buf: vec![0u8; 64 * 1024],
            stats,
            done: false,
        }
    }
}

impl Body for RecvStreamBody {
    type Data = Bytes;
    type Error = anyhow::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.done {
            return Poll::Ready(None);
        }
        let this = self.get_mut();
        match this.recv.poll_read(cx, &mut this.buf) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Ok(0)) => {
                this.done = true;
                Poll::Ready(None)
            }
            Poll::Ready(Ok(n)) => {
                let chunk = Bytes::copy_from_slice(&this.buf[..n]);
                this.stats
                    .bytes_served
                    .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                Poll::Ready(Some(Ok(Frame::data(chunk))))
            }
            Poll::Ready(Err(err)) => {
                this.done = true;
                Poll::Ready(Some(Err(anyhow!("quic stream read error: {err}"))))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use iroh::{Endpoint, address_lookup::MemoryLookup, endpoint::presets, protocol::Router};
    use crate::config::PeerConfig;

    #[tokio::test]
    async fn proxy_serves_narinfo_from_peer_over_iroh() -> Result<()> {
        // Fake local Harmonia server on loopback
        let harmonia_listener = TcpListener::bind("127.0.0.1:0").await?;
        let harmonia_addr = harmonia_listener.local_addr()?;
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = harmonia_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let svc = service_fn(|req: Request<Incoming>| async move {
                        let resp = match req
                            .uri()
                            .path_and_query()
                            .map(|pq| pq.as_str())
                            .unwrap_or("")
                        {
                            "/nix-cache-info" => Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_TYPE, "text/x-nix-cache-info")
                                .body(Full::new(Bytes::from_static(
                                    b"StoreDir: /nix/store\nWantMassQuery: 1\nPriority: 30\n",
                                )))
                                .unwrap(),
                            "/nar/0123abcd.nar?hash=0123456789abcdfghijklmnpqrsvwxyz" => {
                                Response::builder()
                                    .status(StatusCode::OK)
                                    .header(header::CONTENT_TYPE, "application/x-nix-archive")
                                    .body(Full::new(Bytes::from_static(b"nix-archive-payload")))
                                    .unwrap()
                            }
                            _ => Response::builder()
                                .status(StatusCode::NOT_FOUND)
                                .body(Full::new(Bytes::new()))
                                .unwrap(),
                        };
                        Ok::<_, std::convert::Infallible>(resp)
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });

        let lookup_a = MemoryLookup::new();
        let lookup_b = MemoryLookup::new();

        let ep_server = Endpoint::builder(presets::Minimal)
            .address_lookup(lookup_a.clone())
            .bind()
            .await?;
        let ep_client = Endpoint::builder(presets::Minimal)
            .address_lookup(lookup_b.clone())
            .bind()
            .await?;

        lookup_a.add_endpoint_info(ep_client.addr());
        lookup_b.add_endpoint_info(ep_server.addr());

        let server_peers = Arc::new(PeerManager::new(
            ep_server.clone(),
            &[PeerConfig {
                name: "client".into(),
                id: ep_client.id().to_string(),
            }],
            Duration::from_millis(200),
            Duration::from_secs(2),
            Duration::from_secs(10),
        )?);
        let client_peers = Arc::new(PeerManager::new(
            ep_client.clone(),
            &[PeerConfig {
                name: "server".into(),
                id: ep_server.id().to_string(),
            }],
            Duration::from_millis(200),
            Duration::from_secs(2),
            Duration::from_secs(10),
        )?);

        let router = Router::builder(ep_server.clone())
            .accept(NIX_CACHE_ALPN, NixCacheHandler::new(server_peers, harmonia_addr))
            .spawn();

        let proxy_listener = TcpListener::bind("127.0.0.1:0").await?;
        let proxy_addr = proxy_listener.local_addr()?;
        drop(proxy_listener);

        let stats = Arc::new(CacheStats::default());
        let proxy_task = tokio::spawn(run_http_proxy(proxy_addr, client_peers, stats.clone()));
        tokio::time::sleep(Duration::from_millis(30)).await;

        let tcp = TcpStream::connect(proxy_addr).await?;
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(tcp)).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let resp = sender
            .send_request(
                Request::builder()
                    .uri("/nix-cache-info")
                    .header(header::HOST, proxy_addr.to_string())
                    .body(Empty::<Bytes>::new())?,
            )
            .await?;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await?.to_bytes();
        assert!(std::str::from_utf8(&body)?.contains("StoreDir: /nix/store"));
        assert_eq!(stats.snapshot().hits, 1);

        // Harmonia 3 NAR download with ?hash=<outhash> query parameter
        let nar_resp = sender
            .send_request(
                Request::builder()
                    .uri("/nar/0123abcd.nar?hash=0123456789abcdfghijklmnpqrsvwxyz")
                    .header(header::HOST, proxy_addr.to_string())
                    .body(Empty::<Bytes>::new())?,
            )
            .await?;
        assert_eq!(nar_resp.status(), StatusCode::OK);
        let nar_body = nar_resp.into_body().collect().await?.to_bytes();
        assert_eq!(&nar_body[..], b"nix-archive-payload");
        assert_eq!(stats.snapshot().hits, 2);

        // Unauthorized path rejected with 404 before hitting peer
        let resp404 = sender
            .send_request(
                Request::builder()
                    .uri("/etc/passwd")
                    .header(header::HOST, proxy_addr.to_string())
                    .body(Empty::<Bytes>::new())?,
            )
            .await?;
        assert_eq!(resp404.status(), StatusCode::NOT_FOUND);

        proxy_task.abort();
        router.shutdown().await?;
        Ok(())
    }
}
