//! GPUI One Light Ports & 1-Click Tunnel workspace.

use std::{
    collections::HashMap,
    io::Cursor,
    process::Command as ProcessCommand,
    sync::Arc,
    time::{Duration, Instant},
};

use base64::Engine as _;
use gpui::{
    AnyElement, Context, FontWeight, Image, ImageFormat, MouseButton, ObjectFit, SharedString,
    div, img, prelude::*, px,
};

use crate::{
    FlockTop, text_tooltip,
    protocol::{
        ActiveTunnel, FaviconAsset, HostState, ListeningPort, format_bytes, ipc_start_tunnel,
        ipc_stop_tunnel,
    },
    theme::Theme,
};

pub(crate) const TOAST_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
pub(crate) struct ToastNotice {
    pub is_error: bool,
    pub message: String,
    pub created_at: Instant,
}

impl ToastNotice {
    pub fn ok(msg: impl Into<String>) -> Self {
        Self {
            is_error: false,
            message: msg.into(),
            created_at: Instant::now(),
        }
    }

    pub fn err(msg: impl Into<String>) -> Self {
        Self {
            is_error: true,
            message: msg.into(),
            created_at: Instant::now(),
        }
    }

    pub fn is_expired(&self) -> bool {
        self.created_at.elapsed() >= TOAST_TTL
    }
}

pub(crate) fn decode_favicon_image(asset: &FaviconAsset) -> Option<Arc<Image>> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(asset.data_b64.as_bytes())
        .ok()?;
    if raw.is_empty() {
        return None;
    }

    if asset.mime == "image/x-icon" || asset.mime == "image/vnd.microsoft.icon" {
        // Decode ICO (handles both BMP-in-ICO and PNG-in-ICO) and re-encode as PNG for GPUI.
        let dyn_img = image::load_from_memory_with_format(&raw, image::ImageFormat::Ico).ok()?;
        let mut png_bytes = Vec::new();
        dyn_img
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .ok()?;
        return Some(Arc::new(Image::from_bytes(ImageFormat::Png, png_bytes)));
    }

    let fmt = ImageFormat::from_mime_type(&asset.mime)?;
    Some(Arc::new(Image::from_bytes(fmt, raw)))
}

fn open_url_in_browser(url: &str) -> anyhow::Result<()> {
    ProcessCommand::new("xdg-open")
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()?;
    Ok(())
}

fn shorten_path(path: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && let Some(rest) = path.strip_prefix(&home)
    {
        if rest.is_empty() {
            return "~".to_string();
        }
        return format!("~{rest}");
    }
    path.to_string()
}

fn friendly_service_title(p: &ListeningPort) -> String {
    if let Some(title) = p
        .http
        .as_ref()
        .and_then(|h| h.title.as_deref())
        .filter(|t| !t.trim().is_empty())
    {
        return title.to_string();
    }
    if let Some(unit) = p.systemd_unit.as_deref() {
        let stripped = unit.strip_suffix(".service").unwrap_or(unit);
        return stripped.to_string();
    }
    if let Some(cwd) = p.cwd.as_deref() {
        let trimmed = cwd.trim_end_matches('/');
        if let Some(last) = trimmed.rsplit('/').next()
            && !last.is_empty()
            && last != "philipp"
            && last != "home"
        {
            return format!("{last} ({})", p.comm);
        }
    }
    p.comm.clone()
}

fn format_bind_scope(p: &ListeningPort) -> &'static str {
    let any_all = p
        .bind_addrs
        .iter()
        .any(|a| a == "0.0.0.0" || a == "::")
        || p.bind_addr == "0.0.0.0"
        || p.bind_addr == "::";
    if any_all {
        "0.0.0.0"
    } else if p.bind_addr == "127.0.0.1" || p.bind_addr == "::1" {
        "localhost"
    } else {
        "lan"
    }
}

impl FlockTop {
    pub(crate) fn show_toast(&mut self, toast: ToastNotice, cx: &mut Context<Self>) {
        self.toast = Some(toast);
        cx.notify();
    }

    pub(crate) fn launch_open_or_tunnel(
        &mut self,
        peer_name: String,
        peer_id: String,
        is_local: bool,
        port: u16,
        open_browser: bool,
        cx: &mut Context<Self>,
    ) {
        if is_local {
            if open_browser {
                let url = format!("http://127.0.0.1:{port}");
                match open_url_in_browser(&url) {
                    Ok(()) => self.show_toast(ToastNotice::ok(format!("Opened {url}")), cx),
                    Err(err) => {
                        self.show_toast(ToastNotice::err(format!("Failed to open browser: {err}")), cx)
                    }
                }
            }
            return;
        }

        self.busy_tunnel_ports.insert(port);
        cx.notify();

        let socket = self.ipc_socket.clone();
        let peer_for_req = peer_id.clone();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { ipc_start_tunnel(&socket, peer_for_req, port) })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_tunnel_ports.remove(&port);
                match res {
                    Ok(tunnel) => {
                        if open_browser {
                            let url = format!("http://127.0.0.1:{port}");
                            match open_url_in_browser(&url) {
                                Ok(()) => view.show_toast(
                                    ToastNotice::ok(format!(
                                        "Opened {url} → {}:{port}",
                                        tunnel.peer_name
                                    )),
                                    cx,
                                ),
                                Err(err) => view.show_toast(
                                    ToastNotice::err(format!(
                                        "Tunnel ready on :{port}, but xdg-open failed: {err}"
                                    )),
                                    cx,
                                ),
                            }
                        } else {
                            view.show_toast(
                                ToastNotice::ok(format!(
                                    "Tunnel ready: 127.0.0.1:{port} → {}:{port}",
                                    tunnel.peer_name
                                )),
                                cx,
                            );
                        }
                    }
                    Err(err) => {
                        view.show_toast(
                            ToastNotice::err(format!("{peer_name}:{port} — {err}")),
                            cx,
                        );
                    }
                }
            });
        })
        .detach();
    }

    pub(crate) fn launch_stop_tunnel(&mut self, port: u16, cx: &mut Context<Self>) {
        self.busy_tunnel_ports.insert(port);
        cx.notify();

        let socket = self.ipc_socket.clone();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { ipc_stop_tunnel(&socket, port) })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_tunnel_ports.remove(&port);
                match res {
                    Ok(()) => view.show_toast(
                        ToastNotice::ok(format!("Stopped tunnel on :{port}")),
                        cx,
                    ),
                    Err(err) => view.show_toast(
                        ToastNotice::err(format!("Failed to stop :{port}: {err}")),
                        cx,
                    ),
                }
            });
        })
        .detach();
    }

    fn resolve_favicon(
        &mut self,
        hash: &str,
        favicons: &HashMap<String, FaviconAsset>,
    ) -> Option<Arc<Image>> {
        if let Some(cached) = self.favicon_cache.get(hash) {
            return cached.clone();
        }
        let asset = favicons.get(hash)?;
        let decoded = decode_favicon_image(asset);
        self.favicon_cache.insert(hash.to_string(), decoded.clone());
        decoded
    }

    pub(crate) fn render_toast_overlay(
        &self,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let toast = self.toast.as_ref()?;
        let accent = if toast.is_error {
            theme.red
        } else {
            theme.green
        };
        let badge = if toast.is_error { "!" } else { "✓" };

        Some(
            div()
                .id("flock-toast")
                .absolute()
                .bottom(px(16.0))
                .right(px(16.0))
                .max_w(px(460.0))
                .flex()
                .items_center()
                .gap_2()
                .px_3()
                .py_2()
                .rounded(px(8.0))
                .bg(theme.surface)
                .border_1()
                .border_color(accent)
                .cursor_pointer()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toast = None;
                    cx.notify();
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(18.0))
                        .flex_shrink_0()
                        .rounded_full()
                        .bg(Theme::with_alpha(accent, 0.16))
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(accent)
                        .child(badge),
                )
                .child(
                    div()
                        .flex_1()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.text)
                        .child(toast.message.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child("×"),
                )
                .into_any_element(),
        )
    }

    pub(crate) fn render_ports_workspace(
        &mut self,
        hosts: &[HostState],
        tunnels: &[ActiveTunnel],
        favicons: &HashMap<String, FaviconAsset>,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(host) = self.active_host(hosts).cloned() else {
            return div()
                .flex()
                .flex_1()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(theme.text_muted)
                .child("Waiting for flock daemon telemetry…")
                .into_any_element();
        };

        let filter_q = self.filter.trim().to_ascii_lowercase();
        let show_system = self.ports_show_system;

        let mut visible: Vec<&ListeningPort> = host
            .ports
            .iter()
            .filter(|p| show_system || !p.is_system)
            .filter(|p| {
                if filter_q.is_empty() {
                    return true;
                }
                p.port.to_string().contains(&filter_q)
                    || p.comm.to_ascii_lowercase().contains(&filter_q)
                    || p.cmdline.to_ascii_lowercase().contains(&filter_q)
                    || p.cwd
                        .as_deref()
                        .is_some_and(|c| c.to_ascii_lowercase().contains(&filter_q))
                    || p.systemd_unit
                        .as_deref()
                        .is_some_and(|u| u.to_ascii_lowercase().contains(&filter_q))
                    || p.http
                        .as_ref()
                        .and_then(|h| h.title.as_deref())
                        .is_some_and(|t| t.to_ascii_lowercase().contains(&filter_q))
            })
            .collect();

        // Sort: tunneled first, then HTTP-with-title, then HTTP, then other user ports, then system.
        visible.sort_by_key(|p| {
            let is_tunneled = tunnels
                .iter()
                .any(|t| t.port == p.port && t.peer_id == host.endpoint_id);
            let has_title = p
                .http
                .as_ref()
                .and_then(|h| h.title.as_ref())
                .is_some();
            let is_http = p.http.is_some();
            (!is_tunneled, p.is_system, !has_title, !is_http, p.port)
        });

        let hidden_system_count = host.ports.iter().filter(|p| p.is_system).count();

        let host_badge = if host.is_local {
            "Local machine"
        } else if !host.online {
            "Offline"
        } else if host.mdns_lan {
            "LAN (direct)"
        } else {
            "Remote (iroh)"
        };

        // Pre-resolve favicons before building immutable element closures.
        let resolved_icons: Vec<Option<Arc<Image>>> = visible
            .iter()
            .map(|p| {
                p.http
                    .as_ref()
                    .and_then(|h| h.favicon_hash.as_deref())
                    .and_then(|hash| self.resolve_favicon(hash, favicons))
            })
            .collect();

        let rows: Vec<AnyElement> = visible
            .into_iter()
            .zip(resolved_icons)
            .map(|(p, icon)| {
                let port = p.port;
                let is_http = p.http.is_some();
                let active_tunnel = tunnels
                    .iter()
                    .find(|t| t.port == port && t.peer_id == host.endpoint_id)
                    .cloned();
                let busy = self.busy_tunnel_ports.contains(&port);

                let title = friendly_service_title(p);
                let mut sub_parts = vec![p.comm.clone()];
                if let Some(cwd) = p.cwd.as_deref() {
                    sub_parts.push(shorten_path(cwd));
                }
                if let Some(unit) = p.systemd_unit.as_deref() {
                    sub_parts.push(unit.to_string());
                }
                sub_parts.push(format!("pid {}", p.pid));
                let subtitle = sub_parts.join(" · ");

                let mut tip_lines = vec![format!(
                    "{}:{} ({})",
                    p.bind_addrs.join(", "),
                    p.port,
                    format_bind_scope(p)
                )];
                if !p.cmdline.is_empty() {
                    tip_lines.push(p.cmdline.clone());
                }
                if let Some(h) = &p.http {
                    let mut http_line = format!("HTTP {}", h.status);
                    if let Some(ct) = &h.content_type {
                        http_line.push_str(&format!(" · {ct}"));
                    }
                    if let Some(srv) = &h.server {
                        http_line.push_str(&format!(" · {srv}"));
                    }
                    tip_lines.push(http_line);
                }
                let tooltip_text = tip_lines.join("\n");

                let icon_el: AnyElement = if let Some(image_arc) = icon {
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(28.0))
                        .flex_shrink_0()
                        .rounded(px(6.0))
                        .bg(theme.canvas)
                        .border_1()
                        .border_color(theme.grid)
                        .child(
                            img(image_arc)
                                .size(px(18.0))
                                .object_fit(ObjectFit::Contain),
                        )
                        .into_any_element()
                } else {
                    let (glyph, color) = if is_http {
                        ("🌐", theme.app_rss)
                    } else if p.is_system {
                        ("⚙", theme.text_muted)
                    } else {
                        ("⇄", theme.cache)
                    };
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(28.0))
                        .flex_shrink_0()
                        .rounded(px(6.0))
                        .bg(Theme::with_alpha(color, 0.10))
                        .border_1()
                        .border_color(Theme::with_alpha(color, 0.22))
                        .text_xs()
                        .text_color(color)
                        .child(glyph)
                        .into_any_element()
                };

                let peer_name_open = host.host_name.clone();
                let peer_id_open = host.endpoint_id.clone();
                let peer_name_tun = host.host_name.clone();
                let peer_id_tun = host.endpoint_id.clone();
                let is_local = host.is_local;

                let actions: AnyElement = if is_local {
                    if is_http {
                        div()
                            .id(SharedString::from(format!("open-local-{port}")))
                            .px(px(10.0))
                            .py(px(4.0))
                            .rounded(px(5.0))
                            .cursor_pointer()
                            .bg(Theme::with_alpha(theme.app_rss, 0.12))
                            .border_1()
                            .border_color(Theme::with_alpha(theme.app_rss, 0.30))
                            .hover(|s| s.bg(Theme::with_alpha(theme.app_rss, 0.20)))
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.app_rss)
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.launch_open_or_tunnel(
                                    peer_name_open.clone(),
                                    peer_id_open.clone(),
                                    true,
                                    port,
                                    true,
                                    cx,
                                );
                            }))
                            .child("Open")
                            .into_any_element()
                    } else {
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(format!("127.0.0.1:{port}"))
                            .into_any_element()
                    }
                } else if let Some(tun) = active_tunnel {
                    let conn_badge = if tun.active_conns > 0 {
                        format!("● :{port} ({})", tun.active_conns)
                    } else {
                        format!("● :{port}")
                    };
                    div()
                        .flex()
                        .items_center()
                        .gap_1p5()
                        .child(
                            div()
                                .px(px(7.0))
                                .py(px(3.0))
                                .rounded(px(5.0))
                                .bg(Theme::with_alpha(theme.green, 0.12))
                                .border_1()
                                .border_color(Theme::with_alpha(theme.green, 0.30))
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.green)
                                .child(conn_badge),
                        )
                        .when(is_http, |el| {
                            el.child(
                                div()
                                    .id(SharedString::from(format!("open-tun-{port}")))
                                    .px(px(9.0))
                                    .py(px(4.0))
                                    .rounded(px(5.0))
                                    .cursor_pointer()
                                    .bg(Theme::with_alpha(theme.app_rss, 0.12))
                                    .border_1()
                                    .border_color(Theme::with_alpha(theme.app_rss, 0.30))
                                    .hover(|s| s.bg(Theme::with_alpha(theme.app_rss, 0.20)))
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.app_rss)
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation()
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        let url = format!("http://127.0.0.1:{port}");
                                        match open_url_in_browser(&url) {
                                            Ok(()) => this.show_toast(
                                                ToastNotice::ok(format!("Opened {url}")),
                                                cx,
                                            ),
                                            Err(err) => this.show_toast(
                                                ToastNotice::err(format!(
                                                    "Failed to open browser: {err}"
                                                )),
                                                cx,
                                            ),
                                        }
                                    }))
                                    .child("Open"),
                            )
                        })
                        .child(
                            div()
                                .id(SharedString::from(format!("stop-tun-{port}")))
                                .px(px(9.0))
                                .py(px(4.0))
                                .rounded(px(5.0))
                                .cursor_pointer()
                                .bg(Theme::with_alpha(theme.red, 0.10))
                                .border_1()
                                .border_color(Theme::with_alpha(theme.red, 0.28))
                                .hover(|s| s.bg(Theme::with_alpha(theme.red, 0.18)))
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.red)
                                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.launch_stop_tunnel(port, cx);
                                }))
                                .child(if busy { "Stopping…" } else { "Stop" }),
                        )
                        .into_any_element()
                } else {
                    div()
                        .flex()
                        .items_center()
                        .gap_1p5()
                        .when(is_http, |el| {
                            el.child(
                                div()
                                    .id(SharedString::from(format!("open-remote-{port}")))
                                    .px(px(10.0))
                                    .py(px(4.0))
                                    .rounded(px(5.0))
                                    .cursor_pointer()
                                    .bg(theme.app_rss)
                                    .hover(|s| s.bg(Theme::with_alpha(theme.app_rss, 0.88)))
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.surface)
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation()
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.launch_open_or_tunnel(
                                            peer_name_open.clone(),
                                            peer_id_open.clone(),
                                            false,
                                            port,
                                            true,
                                            cx,
                                        );
                                    }))
                                    .child(if busy { "Opening…" } else { "Open" }),
                            )
                        })
                        .child(
                            div()
                                .id(SharedString::from(format!("tunnel-remote-{port}")))
                                .px(px(9.0))
                                .py(px(4.0))
                                .rounded(px(5.0))
                                .cursor_pointer()
                                .bg(theme.surface)
                                .border_1()
                                .border_color(theme.border)
                                .hover(|s| s.bg(theme.surface_hover))
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.text)
                                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.launch_open_or_tunnel(
                                        peer_name_tun.clone(),
                                        peer_id_tun.clone(),
                                        false,
                                        port,
                                        false,
                                        cx,
                                    );
                                }))
                                .child(if busy && !is_http {
                                    "Tunneling…"
                                } else {
                                    "Tunnel"
                                }),
                        )
                        .into_any_element()
                };

                div()
                    .id(SharedString::from(format!(
                        "port-row-{}-{}-{}",
                        host.endpoint_id, p.port, p.pid
                    )))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_3()
                    .py(px(9.0))
                    .rounded(px(6.0))
                    .bg(theme.surface)
                    .border_1()
                    .border_color(theme.border)
                    .hover(|s| s.bg(theme.surface_hover))
                    .tooltip(text_tooltip(tooltip_text, theme))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2p5()
                            .min_w_0()
                            .flex_1()
                            .child(icon_el)
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.0))
                                    .min_w_0()
                                    .flex_1()
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap_1p5()
                                            .min_w_0()
                                            .child(
                                                div()
                                                    .text_sm()
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(theme.text)
                                                    .truncate()
                                                    .child(title),
                                            )
                                            .child(
                                                div()
                                                    .flex_shrink_0()
                                                    .px(px(6.0))
                                                    .py(px(1.0))
                                                    .rounded(px(4.0))
                                                    .bg(Theme::with_alpha(theme.text, 0.07))
                                                    .text_xs()
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(theme.text)
                                                    .child(format!(":{port}")),
                                            )
                                            .when(is_http, |el| {
                                                el.child(
                                                    div()
                                                        .flex_shrink_0()
                                                        .px(px(5.0))
                                                        .py(px(1.0))
                                                        .rounded(px(4.0))
                                                        .bg(Theme::with_alpha(theme.app_rss, 0.12))
                                                        .text_size(px(10.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.app_rss)
                                                        .child("HTTP"),
                                                )
                                            })
                                            .when(p.is_system, |el| {
                                                el.child(
                                                    div()
                                                        .flex_shrink_0()
                                                        .px(px(5.0))
                                                        .py(px(1.0))
                                                        .rounded(px(4.0))
                                                        .bg(Theme::with_alpha(
                                                            theme.text_muted,
                                                            0.12,
                                                        ))
                                                        .text_size(px(10.0))
                                                        .text_color(theme.text_muted)
                                                        .child("system"),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_muted)
                                            .truncate()
                                            .child(subtitle),
                                    ),
                            ),
                    )
                    .child(div().flex_shrink_0().child(actions))
                    .into_any_element()
            })
            .collect();

        // Active tunnels summary bar (across all peers)
        let active_tunnels_section = if tunnels.is_empty() {
            None
        } else {
            let tun_pills: Vec<AnyElement> = tunnels
                .iter()
                .map(|t| {
                    let port = t.port;
                    let traffic = format!(
                        "↑ {} · ↓ {}",
                        format_bytes(t.bytes_tx),
                        format_bytes(t.bytes_rx)
                    );
                    div()
                        .id(SharedString::from(format!("active-tun-bar-{port}")))
                        .flex()
                        .items_center()
                        .gap_2()
                        .px_2p5()
                        .py(px(5.0))
                        .rounded(px(6.0))
                        .bg(theme.surface)
                        .border_1()
                        .border_color(Theme::with_alpha(theme.green, 0.40))
                        .tooltip(text_tooltip(
                            format!(
                                "{} → {}:{} ({} active / {} total conns · {})",
                                t.local_addr,
                                t.peer_name,
                                t.port,
                                t.active_conns,
                                t.total_conns,
                                traffic
                            ),
                            theme,
                        ))
                        .child(div().size(px(7.0)).rounded_full().bg(theme.green))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.text)
                                .child(format!(":{port} → {}", t.peer_name)),
                        )
                        .child(
                            div()
                                .id(SharedString::from(format!("active-tun-open-{port}")))
                                .px(px(6.0))
                                .py(px(2.0))
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .bg(Theme::with_alpha(theme.app_rss, 0.12))
                                .hover(|s| s.bg(Theme::with_alpha(theme.app_rss, 0.22)))
                                .text_xs()
                                .text_color(theme.app_rss)
                                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    let url = format!("http://127.0.0.1:{port}");
                                    let _ = open_url_in_browser(&url);
                                    this.show_toast(ToastNotice::ok(format!("Opened {url}")), cx);
                                }))
                                .child("Open"),
                        )
                        .child(
                            div()
                                .id(SharedString::from(format!("active-tun-stop-{port}")))
                                .px(px(6.0))
                                .py(px(2.0))
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .bg(Theme::with_alpha(theme.red, 0.10))
                                .hover(|s| s.bg(Theme::with_alpha(theme.red, 0.20)))
                                .text_xs()
                                .text_color(theme.red)
                                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.launch_stop_tunnel(port, cx);
                                }))
                                .child("×"),
                        )
                        .into_any_element()
                })
                .collect();

            Some(
                div()
                    .flex()
                    .flex_col()
                    .gap_1p5()
                    .px_4()
                    .py_2p5()
                    .bg(Theme::with_alpha(theme.green, 0.05))
                    .border_b_1()
                    .border_color(theme.grid)
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.green)
                            .child(format!("ACTIVE 1:1 TUNNELS ({})", tunnels.len())),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_2()
                            .children(tun_pills),
                    ),
            )
        };

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .bg(theme.canvas)
            .child(
                // Sub-header for selected device
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_4()
                    .py_2p5()
                    .bg(theme.surface)
                    .border_b_1()
                    .border_color(theme.border)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .size(px(8.0))
                                    .rounded_full()
                                    .bg(if host.online {
                                        theme.green
                                    } else {
                                        theme.text_muted
                                    }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.text)
                                    .child(format!("Ports — {}", host.host_name)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(format!("· {host_badge}")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .when(!show_system && hidden_system_count > 0, |el| {
                                el.child(format!("{hidden_system_count} system hidden"))
                            })
                            .child(
                                div()
                                    .id("ports-toggle-system")
                                    .px_2()
                                    .py(px(3.0))
                                    .rounded(px(5.0))
                                    .cursor_pointer()
                                    .bg(if show_system {
                                        Theme::with_alpha(theme.text, 0.08)
                                    } else {
                                        theme.canvas.into()
                                    })
                                    .border_1()
                                    .border_color(theme.border)
                                    .hover(|s| s.bg(theme.surface_hover))
                                    .text_xs()
                                    .text_color(if show_system {
                                        theme.text
                                    } else {
                                        theme.text_muted
                                    })
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation()
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ports_show_system = !this.ports_show_system;
                                        cx.notify();
                                    }))
                                    .child(if show_system {
                                        "Hide system"
                                    } else {
                                        "Show system"
                                    }),
                            ),
                    ),
            )
            .when_some(active_tunnels_section, |el, bar| el.child(bar))
            .child(
                div()
                    .id("ports-scroll-list")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_4()
                    .child(if !host.online && !host.is_local {
                        div()
                            .py_8()
                            .text_center()
                            .text_sm()
                            .text_color(theme.text_muted)
                            .child(format!("{} is currently offline.", host.host_name))
                            .into_any_element()
                    } else if rows.is_empty() {
                        div()
                            .py_8()
                            .text_center()
                            .text_sm()
                            .text_color(theme.text_muted)
                            .child(if filter_q.is_empty() {
                                "No listening services discovered on this device."
                            } else {
                                "No listening ports match your filter."
                            })
                            .into_any_element()
                    } else {
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .children(rows)
                            .into_any_element()
                    }),
            )
            .into_any_element()
    }
}
