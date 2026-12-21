//! GPUI One Light Ports & Tunnels table (click row to toggle tunnel, click active port to open).

use std::{
    collections::{HashMap, HashSet},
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
    FlockTop,
    protocol::{
        ActiveTunnel, FaviconAsset, HostState, HttpProbeInfo, ListeningPort, format_bytes,
        ipc_start_tunnel, ipc_stop_tunnel,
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

fn is_html_probe(h: &HttpProbeInfo) -> bool {
    h.is_html
        || h.content_type
            .as_deref()
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("html"))
}

/// Lower = higher priority in the table.
fn web_signal_tier(http: Option<&HttpProbeInfo>) -> u8 {
    let Some(h) = http else {
        return 4;
    };
    let has_favicon = h.favicon_hash.is_some();
    let has_title = h
        .title
        .as_deref()
        .is_some_and(|t| !t.trim().is_empty());
    let has_html = is_html_probe(h);

    match (has_favicon, has_title, has_html) {
        (true, true, _) => 0,
        (true, false, _) | (false, true, _) => 1,
        (false, false, true) => 2,
        (false, false, false) => 3,
    }
}

struct PortRowModel<'a> {
    port: u16,
    listening: Option<&'a ListeningPort>,
    tunnel: Option<&'a ActiveTunnel>,
}

impl FlockTop {
    pub(crate) fn show_toast(&mut self, toast: ToastNotice, cx: &mut Context<Self>) {
        self.toast = Some(toast);
        cx.notify();
    }

    pub(crate) fn launch_start_tunnel(
        &mut self,
        peer_name: String,
        peer_id: String,
        port: u16,
        cx: &mut Context<Self>,
    ) {
        if self.busy_tunnel_ports.contains(&port) {
            return;
        }
        self.busy_tunnel_ports.insert(port);
        cx.notify();

        let socket = self.ipc_socket.clone();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { ipc_start_tunnel(&socket, peer_id, port) })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.busy_tunnel_ports.remove(&port);
                match res {
                    Ok(tunnel) => {
                        view.show_toast(
                            ToastNotice::ok(format!(
                                "Tunnel open: localhost:{port} → {}:{port}",
                                tunnel.peer_name
                            )),
                            cx,
                        );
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
        if self.busy_tunnel_ports.contains(&port) {
            return;
        }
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
                .rounded(px(6.0))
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
        let is_local = host.is_local;

        // Unified inline list: discovered ports + any active tunnel whose remote port is absent.
        let mut models: Vec<PortRowModel<'_>> = Vec::new();
        let mut seen_ports: HashSet<u16> = HashSet::new();

        for p in &host.ports {
            let tun = tunnels
                .iter()
                .find(|t| t.port == p.port && t.peer_id == host.endpoint_id);
            if tun.is_none() && !show_system && p.is_system {
                continue;
            }
            if !filter_q.is_empty() {
                let matches = p.port.to_string().contains(&filter_q)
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
                        .is_some_and(|t| t.to_ascii_lowercase().contains(&filter_q));
                if !matches {
                    continue;
                }
            }
            seen_ports.insert(p.port);
            models.push(PortRowModel {
                port: p.port,
                listening: Some(p),
                tunnel: tun,
            });
        }

        for t in tunnels
            .iter()
            .filter(|t| t.peer_id == host.endpoint_id && !seen_ports.contains(&t.port))
        {
            if !filter_q.is_empty() && !t.port.to_string().contains(&filter_q) {
                continue;
            }
            models.push(PortRowModel {
                port: t.port,
                listening: None,
                tunnel: Some(t),
            });
        }

        // Sort: active tunnels first -> non-system -> web signal (favicon/title/HTML) -> port asc
        models.sort_by_key(|m| {
            let is_tunneled = m.tunnel.is_some();
            let is_system = m.listening.is_some_and(|p| p.is_system);
            let tier = web_signal_tier(m.listening.and_then(|p| p.http.as_ref()));
            (!is_tunneled, is_system, tier, m.port)
        });

        let hidden_system_count = host.ports.iter().filter(|p| p.is_system).count();
        let host_tunnel_count = tunnels
            .iter()
            .filter(|t| t.peer_id == host.endpoint_id)
            .count();

        let host_badge = if is_local {
            "Local"
        } else if !host.online {
            "Offline"
        } else if host.mdns_lan {
            "LAN"
        } else {
            "Remote"
        };

        let resolved_icons: Vec<Option<Arc<Image>>> = models
            .iter()
            .map(|m| {
                m.listening
                    .and_then(|p| p.http.as_ref())
                    .and_then(|h| h.favicon_hash.as_deref())
                    .and_then(|hash| self.resolve_favicon(hash, favicons))
            })
            .collect();

        let rows: Vec<AnyElement> = models
            .into_iter()
            .zip(resolved_icons)
            .map(|(m, icon)| {
                let port = m.port;
                let busy = self.busy_tunnel_ports.contains(&port);
                let is_tunneled = m.tunnel.is_some();
                let is_http = m.listening.is_some_and(|p| p.http.is_some());
                let is_system = m.listening.is_some_and(|p| p.is_system);

                let title = match m.listening {
                    Some(p) => friendly_service_title(p),
                    None => format!("Tunnel :{port}"),
                };

                let proc_col = match m.listening {
                    Some(p) => {
                        let mut parts = Vec::new();
                        parts.push(p.comm.clone());
                        if let Some(cwd) = p.cwd.as_deref() {
                            parts.push(shorten_path(cwd));
                        } else if let Some(unit) = p.systemd_unit.as_deref() {
                            parts.push(unit.to_string());
                        }
                        parts.join(" · ")
                    }
                    None => "remote not listening".to_string(),
                };

                let icon_el: AnyElement = if let Some(image_arc) = icon {
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(16.0))
                        .flex_shrink_0()
                        .child(
                            img(image_arc)
                                .size(px(16.0))
                                .object_fit(ObjectFit::Contain),
                        )
                        .into_any_element()
                } else {
                    let dot_color = if is_tunneled {
                        theme.green
                    } else if is_http {
                        theme.app_rss
                    } else {
                        theme.text_muted
                    };
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(16.0))
                        .flex_shrink_0()
                        .child(
                            div()
                                .size(px(6.0))
                                .rounded_full()
                                .bg(Theme::with_alpha(
                                    dot_color,
                                    if is_tunneled || is_http { 0.80 } else { 0.30 },
                                )),
                        )
                        .into_any_element()
                };

                let port_clickable = (is_local && is_http) || (is_tunneled && (is_http || m.listening.is_none()));
                let port_cell: AnyElement = if port_clickable {
                    div()
                        .w(px(150.0))
                        .flex_shrink_0()
                        .flex()
                        .justify_end()
                        .child(
                            div()
                                .id(SharedString::from(format!("port-link-{port}")))
                                .px_1p5()
                                .py(px(1.0))
                                .rounded(px(4.0))
                                .cursor_pointer()
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.app_rss)
                                .hover(|s| {
                                    s.underline()
                                        .bg(Theme::with_alpha(theme.app_rss, 0.08))
                                })
                                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    let url = format!("http://localhost:{port}");
                                    if let Err(err) = open_url_in_browser(&url) {
                                        this.show_toast(
                                            ToastNotice::err(format!(
                                                "Failed to open browser: {err}"
                                            )),
                                            cx,
                                        );
                                    }
                                }))
                                .child(format!("http://localhost:{port}")),
                        )
                        .into_any_element()
                } else {
                    div()
                        .w(px(150.0))
                        .flex_shrink_0()
                        .flex()
                        .justify_end()
                        .text_xs()
                        .text_color(if is_tunneled {
                            theme.green
                        } else {
                            theme.text_muted
                        })
                        .child(if busy {
                            format!(":{port} …")
                        } else {
                            format!(":{port}")
                        })
                        .into_any_element()
                };

                let up_text = m
                    .tunnel
                    .map(|t| format_bytes(t.bytes_tx))
                    .unwrap_or_else(|| "—".to_string());
                let down_text = m
                    .tunnel
                    .map(|t| format_bytes(t.bytes_rx))
                    .unwrap_or_else(|| "—".to_string());

                let peer_name = host.host_name.clone();
                let peer_id = host.endpoint_id.clone();
                let pid_key = m.listening.map_or(0, |p| p.pid);

                div()
                    .id(SharedString::from(format!(
                        "port-row-{}-{port}-{pid_key}",
                        host.endpoint_id
                    )))
                    .relative()
                    .flex()
                    .items_center()
                    .gap_3()
                    .h(px(36.0))
                    .px_4()
                    .border_b_1()
                    .border_color(theme.grid)
                    .bg(if is_tunneled {
                        Theme::with_alpha(theme.green, 0.05)
                    } else {
                        theme.surface.into()
                    })
                    .when(!is_local, |el| {
                        el.cursor_pointer()
                            .hover(|s| s.bg(theme.surface_hover))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if is_tunneled {
                                    this.launch_stop_tunnel(port, cx);
                                } else {
                                    this.launch_start_tunnel(
                                        peer_name.clone(),
                                        peer_id.clone(),
                                        port,
                                        cx,
                                    );
                                }
                            }))
                    })
                    .when(is_local, |el| el.hover(|s| s.bg(theme.surface_hover)))
                    .when(is_tunneled, |el| {
                        el.child(
                            div()
                                .absolute()
                                .left_0()
                                .top_0()
                                .bottom_0()
                                .w(px(2.0))
                                .bg(theme.green),
                        )
                    })
                    // Service column (favicon + title)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2p5()
                            .flex_1()
                            .min_w_0()
                            .child(icon_el)
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(if is_tunneled {
                                        FontWeight::SEMIBOLD
                                    } else {
                                        FontWeight::MEDIUM
                                    })
                                    .text_color(if is_system {
                                        theme.text_muted
                                    } else {
                                        theme.text
                                    })
                                    .truncate()
                                    .child(title),
                            ),
                    )
                    // Process / directory column
                    .child(
                        div()
                            .w(px(260.0))
                            .flex_shrink_0()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .truncate()
                            .child(proc_col),
                    )
                    // Port / clickable link column
                    .child(port_cell)
                    // Up / Down columns (remote hosts only)
                    .when(!is_local, |el| {
                        el.child(
                            div()
                                .w(px(76.0))
                                .flex_shrink_0()
                                .flex()
                                .justify_end()
                                .text_xs()
                                .text_color(if is_tunneled {
                                    theme.text
                                } else {
                                    theme.text_muted
                                })
                                .child(up_text),
                        )
                        .child(
                            div()
                                .w(px(76.0))
                                .flex_shrink_0()
                                .flex()
                                .justify_end()
                                .text_xs()
                                .text_color(if is_tunneled {
                                    theme.text
                                } else {
                                    theme.text_muted
                                })
                                .child(down_text),
                        )
                    })
                    .into_any_element()
            })
            .collect();

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .bg(theme.surface)
            // Compact section header
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .h(px(34.0))
                    .flex_shrink_0()
                    .px_4()
                    .bg(theme.surface)
                    .border_b_1()
                    .border_color(theme.grid)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.text)
                                    .child(format!("Ports — {}", host.host_name)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(format!("· {host_badge}")),
                            )
                            .when(host_tunnel_count > 0, |el| {
                                el.child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.green)
                                        .child(format!(
                                            "· {host_tunnel_count} tunneled"
                                        )),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .when(!is_local, |el| {
                                el.child("Click a row to toggle tunnel")
                            })
                            .when(!show_system && hidden_system_count > 0, |el| {
                                el.child(format!("{hidden_system_count} hidden"))
                            }),
                    ),
            )
            // Table column header row
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .h(px(28.0))
                    .flex_shrink_0()
                    .px_4()
                    .bg(theme.canvas)
                    .border_b_1()
                    .border_color(theme.border)
                    .text_size(px(11.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.text_muted)
                    .child(div().flex_1().min_w_0().child("SERVICE"))
                    .child(div().w(px(260.0)).flex_shrink_0().child("PROCESS"))
                    .child(
                        div()
                            .w(px(150.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .child("PORT"),
                    )
                    .when(!is_local, |el| {
                        el.child(
                            div()
                                .w(px(76.0))
                                .flex_shrink_0()
                                .flex()
                                .justify_end()
                                .child("UP"),
                        )
                        .child(
                            div()
                                .w(px(76.0))
                                .flex_shrink_0()
                                .flex()
                                .justify_end()
                                .child("DOWN"),
                        )
                    }),
            )
            // Table body
            .child(
                div()
                    .id("ports-scroll-list")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(if !host.online && !is_local && rows.is_empty() {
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
                            .children(rows)
                            .into_any_element()
                    }),
            )
            .into_any_element()
    }
}
