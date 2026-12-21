mod chart;
mod ports_ui;
mod protocol;
mod storage;
mod storage_ui;
mod theme;

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Mutex},
    time::Duration,
};

use btrfs_space_index::DEFAULT_PROXY_SOCKET;
use clap::Parser;
use gpui::{
    AnyElement, AnyView, App, Application, BorderStyle, Bounds, Context, CursorStyle, Entity,
    FocusHandle, Focusable as _, FontWeight, Image, KeyDownEvent, MouseButton, PathBuilder,
    Pixels, Rgba, SharedString, Subscription, TitlebarOptions, Window,
    WindowBackgroundAppearance, WindowBounds, WindowControlArea, WindowDecorations,
    WindowOptions, canvas, div, point, prelude::*, px, quad, size,
};
use gpui_component::{
    Root, Sizable as _,
    input::{Input, InputEvent, InputState},
};

use crate::{
    chart::{ChartSeries, SeriesUnit, render_area_chart},
    ports_ui::ToastNotice,
    protocol::{
        ActiveTunnel, DEFAULT_IPC_SOCKET, FleetState, HostState, ProcessSample, TelemetrySample,
        format_bytes, format_rate, spawn_ipc_reader,
    },
    storage::{StorageCmd, StorageHandle, StorageSnapshot, StorageStatus, StorageSubView},
    storage_ui::{fmt_bytes, parent_of_path},
    theme::Theme,
};

#[derive(Parser)]
#[command(
    name = "flock",
    about = "Multi-machine resource monitor, port tunnels & Btrfs storage explorer over flock"
)]
struct Cli {
    #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
    socket: PathBuf,
    #[arg(long, default_value = DEFAULT_PROXY_SOCKET)]
    storage_socket: PathBuf,
    /// Open directly into the Ports & Tunnels tab
    #[arg(long)]
    ports: bool,
    /// Open directly into the Btrfs Storage tab
    #[arg(long)]
    storage: bool,
    /// Initial Storage sub-view: explorer, ghosts, or snapshots (implies --storage)
    #[arg(long)]
    storage_view: Option<String>,
    /// Initial path to inspect in Storage (implies --storage)
    #[arg(long)]
    inspect: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AppMode {
    Monitor,
    Ports,
    Storage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowSpan {
    OneMin,
    FiveMin,
    FifteenMin,
}

impl WindowSpan {
    fn seconds(self) -> usize {
        match self {
            Self::OneMin => 60,
            Self::FiveMin => 300,
            Self::FifteenMin => 900,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::OneMin => "1m",
            Self::FiveMin => "5m",
            Self::FifteenMin => "15m",
        }
    }

    fn x_labels(self) -> Vec<String> {
        match self {
            Self::OneMin => vec!["-60s", "-45s", "-30s", "-15s", "Now"],
            Self::FiveMin => vec!["-5m", "-4m", "-3m", "-2m", "-1m", "Now"],
            Self::FifteenMin => vec!["-15m", "-12m", "-9m", "-6m", "-3m", "Now"],
        }
        .into_iter()
        .map(String::from)
        .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SortCol {
    Name,
    Pid,
    Cpu,
    Gpu,
    Rss,
    Gtt,
    Vram,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChartId {
    Memory,
    Cpu,
    Gpu,
    Thermal,
}

struct TextTooltip {
    text: SharedString,
    theme: Theme,
}

impl Render for TextTooltip {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .max_w(px(620.0))
            .px_2()
            .py(px(5.0))
            .rounded(px(4.0))
            .bg(self.theme.surface)
            .border_1()
            .border_color(self.theme.border)
            .text_xs()
            .text_color(self.theme.text)
            .child(self.text.clone())
    }
}

pub(crate) fn text_tooltip(
    text: impl Into<SharedString>,
    theme: Theme,
) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text = text.into();
    move |_window, cx| {
        let text = text.clone();
        cx.new(|_| TextTooltip { text, theme }).into()
    }
}

pub(crate) struct FlockTop {
    fleet: Arc<Mutex<FleetState>>,
    pub(crate) ipc_socket: PathBuf,
    pub(crate) storage: StorageHandle,
    focus_handle: FocusHandle,
    last_revision: u64,
    last_storage_rev: u64,
    pub(crate) mode: AppMode,
    pub(crate) selected_host: Option<String>,
    span: WindowSpan,
    sort_col: SortCol,
    sort_desc: bool,
    pub(crate) filter: String,
    filter_input: Entity<InputState>,
    _subscriptions: Vec<Subscription>,
    sidebar_open: bool,
    show_processes: bool,
    show_graphs: bool,
    hovered_chart: Option<(ChartId, f32)>,
    mem_plot_bounds: Rc<Cell<Bounds<Pixels>>>,
    cpu_plot_bounds: Rc<Cell<Bounds<Pixels>>>,
    gpu_plot_bounds: Rc<Cell<Bounds<Pixels>>>,
    thermal_plot_bounds: Rc<Cell<Bounds<Pixels>>>,
    // Ports & Tunnels tab UI state
    pub(crate) ports_show_system: bool,
    pub(crate) busy_tunnel_ports: HashSet<u16>,
    pub(crate) favicon_cache: HashMap<String, Option<Arc<Image>>>,
    pub(crate) toast: Option<ToastNotice>,
    // Storage tab UI state
    pub(crate) storage_sub_view: StorageSubView,
    pub(crate) storage_show_ghosts: bool,
    pub(crate) storage_confirm_trash: Option<String>,
    pub(crate) selected_ghost_paths: Vec<String>,
    pub(crate) spinner_frame: usize,
    pub(crate) cliff_chart_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub(crate) cliff_hover_idx: Option<usize>,
}

impl FlockTop {
    #[allow(clippy::too_many_arguments)]
    fn new(
        fleet: Arc<Mutex<FleetState>>,
        ipc_socket: PathBuf,
        storage: StorageHandle,
        start_in_ports: bool,
        start_in_storage: bool,
        initial_sub_view: StorageSubView,
        initial_inspect: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle);

        let initial_mode = if start_in_storage {
            if initial_sub_view != StorageSubView::Explorer {
                storage.send(StorageCmd::SetSubView(initial_sub_view));
            }
            if let Some(path) = initial_inspect {
                storage.send(StorageCmd::Inspect(path));
            }
            storage.send(StorageCmd::SetActive(true));
            AppMode::Storage
        } else if start_in_ports {
            AppMode::Ports
        } else {
            AppMode::Monitor
        };

        let initial_placeholder = match initial_mode {
            AppMode::Monitor => "Filter processes (/)",
            AppMode::Ports => "Filter ports, titles (/)",
            AppMode::Storage => "Filter paths (/)",
        };
        let filter_input = cx.new(|cx| {
            InputState::new(window, cx).placeholder(initial_placeholder)
        });
        let filter_sub = cx.subscribe_in(
            &filter_input,
            window,
            |this, state, event: &InputEvent, window, cx| match event {
                InputEvent::Change => {
                    this.filter = state.read(cx).value().to_string();
                    if this.mode == AppMode::Monitor && !this.filter.is_empty() {
                        this.show_processes = true;
                    }
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    window.focus(&this.focus_handle);
                    cx.notify();
                }
                InputEvent::Focus => {
                    if this.mode == AppMode::Monitor {
                        this.show_processes = true;
                    }
                    cx.notify();
                }
                InputEvent::Blur => {
                    cx.notify();
                }
            },
        );

        cx.spawn(async move |this, cx| loop {
            cx.background_executor()
                .timer(Duration::from_millis(120))
                .await;
            let keep_going = this
                .update(cx, |view, cx| {
                    let rev = view.fleet.lock().map(|f| f.revision).unwrap_or(0);
                    let srev = view.storage.revision();
                    let mut dirty = false;
                    if rev != view.last_revision {
                        view.last_revision = rev;
                        view.ensure_valid_selection();
                        dirty = true;
                    }
                    if srev != view.last_storage_rev {
                        view.last_storage_rev = srev;
                        dirty = true;
                    }
                    if view.mode == AppMode::Storage && view.storage.is_busy() {
                        view.spinner_frame = view.spinner_frame.wrapping_add(1);
                        dirty = true;
                    }
                    if view.toast.as_ref().is_some_and(ToastNotice::is_expired) {
                        view.toast = None;
                        dirty = true;
                    }
                    if dirty {
                        cx.notify();
                    }
                })
                .is_ok();
            if !keep_going {
                break;
            }
        })
        .detach();

        Self {
            fleet,
            ipc_socket,
            storage,
            focus_handle,
            last_revision: 0,
            last_storage_rev: 0,
            mode: initial_mode,
            selected_host: None,
            span: WindowSpan::FiveMin,
            sort_col: SortCol::Gtt,
            sort_desc: true,
            filter: String::new(),
            filter_input,
            _subscriptions: vec![filter_sub],
            sidebar_open: true,
            show_processes: true,
            show_graphs: true,
            hovered_chart: None,
            mem_plot_bounds: Rc::new(Cell::new(Bounds::default())),
            cpu_plot_bounds: Rc::new(Cell::new(Bounds::default())),
            gpu_plot_bounds: Rc::new(Cell::new(Bounds::default())),
            thermal_plot_bounds: Rc::new(Cell::new(Bounds::default())),
            ports_show_system: false,
            busy_tunnel_ports: HashSet::new(),
            favicon_cache: HashMap::new(),
            toast: None,
            storage_sub_view: initial_sub_view,
            storage_show_ghosts: true,
            storage_confirm_trash: None,
            selected_ghost_paths: Vec::new(),
            spinner_frame: 0,
            cliff_chart_bounds: Rc::new(Cell::new(Bounds::default())),
            cliff_hover_idx: None,
        }
    }

    fn ensure_valid_selection(&mut self) {
        let Ok(fleet) = self.fleet.lock() else {
            return;
        };
        let valid = self
            .selected_host
            .as_ref()
            .is_some_and(|id| fleet.hosts.contains_key(id));
        if !valid {
            if let Some((id, _)) = fleet.hosts.iter().find(|(_, h)| h.is_local) {
                self.selected_host = Some(id.clone());
            } else if let Some((id, _)) = fleet.hosts.iter().next() {
                self.selected_host = Some(id.clone());
            }
        }
    }

    pub(crate) fn active_host<'a>(&self, hosts: &'a [HostState]) -> Option<&'a HostState> {
        self.selected_host
            .as_ref()
            .and_then(|id| hosts.iter().find(|h| &h.endpoint_id == id))
            .or_else(|| hosts.iter().find(|h| h.is_local))
            .or_else(|| hosts.first())
    }

    fn toggle_sort(&mut self, col: SortCol) {
        if self.sort_col == col {
            self.sort_desc = !self.sort_desc;
        } else {
            self.sort_col = col;
            self.sort_desc = !matches!(col, SortCol::Name);
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let input_focused = self.filter_input.read(cx).focus_handle(cx).is_focused(window);
        if input_focused {
            if key == "escape" {
                self.filter.clear();
                self.filter_input
                    .update(cx, |state, cx| state.set_value("", window, cx));
                window.focus(&self.focus_handle);
                cx.notify();
            }
            return;
        }

        match key {
            "/" => {
                if self.mode == AppMode::Monitor {
                    self.show_processes = true;
                }
                self.filter_input
                    .update(cx, |state, cx| state.focus(window, cx));
                cx.notify();
            }
            "1" if self.mode == AppMode::Storage => {
                self.storage_sub_view = StorageSubView::Explorer;
                self.storage_confirm_trash = None;
                self.storage.send(StorageCmd::SetSubView(StorageSubView::Explorer));
                cx.notify();
            }
            "2" if self.mode == AppMode::Storage => {
                self.storage_sub_view = StorageSubView::Ghosts;
                self.storage_confirm_trash = None;
                self.storage.send(StorageCmd::SetSubView(StorageSubView::Ghosts));
                cx.notify();
            }
            "3" if self.mode == AppMode::Storage => {
                self.storage_sub_view = StorageSubView::Snapshots;
                self.storage_confirm_trash = None;
                self.storage.send(StorageCmd::SetSubView(StorageSubView::Snapshots));
                cx.notify();
            }
            "up" | "down"
                if self.mode == AppMode::Storage
                    && self.storage_sub_view == StorageSubView::Explorer =>
            {
                let snap = self.storage.snapshot();
                let filter_q = self.filter.trim().to_lowercase();
                let visible: Vec<String> = snap
                    .explore_view
                    .as_ref()
                    .map(|v| {
                        v.rows
                            .iter()
                            .filter(|r| self.storage_show_ghosts || !r.is_ghost)
                            .filter(|r| {
                                filter_q.is_empty()
                                    || r.name.to_lowercase().contains(&filter_q)
                                    || r.full_path.to_lowercase().contains(&filter_q)
                            })
                            .map(|r| r.full_path.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                if !visible.is_empty() {
                    let cur_idx = snap
                        .selected_path
                        .as_deref()
                        .and_then(|p| visible.iter().position(|x| x == p));
                    let next_idx = match (key, cur_idx) {
                        ("down", Some(i)) => (i + 1).min(visible.len() - 1),
                        ("down", None) => 0,
                        ("up", Some(i)) => i.saturating_sub(1),
                        ("up", None) => visible.len() - 1,
                        _ => 0,
                    };
                    self.storage_confirm_trash = None;
                    self.storage
                        .send(StorageCmd::Inspect(visible[next_idx].clone()));
                    cx.notify();
                }
            }
            "enter" | "right"
                if self.mode == AppMode::Storage
                    && self.storage_sub_view == StorageSubView::Explorer =>
            {
                let snap = self.storage.snapshot();
                if let (Some(sel), Some(ev)) = (&snap.selected_path, &snap.explore_view)
                    && ev.rows.iter().any(|r| &r.full_path == sel && r.is_dir)
                {
                    self.storage_confirm_trash = None;
                    self.storage.send(StorageCmd::Explore(Some(sel.clone())));
                    cx.notify();
                }
            }
            "backspace" | "left"
                if self.mode == AppMode::Storage
                    && self.storage_sub_view == StorageSubView::Explorer =>
            {
                let snap = self.storage.snapshot();
                if snap.explore_path.is_some() {
                    let parent = parent_of_path(snap.explore_path.as_deref());
                    self.storage_confirm_trash = None;
                    self.storage.send(StorageCmd::Explore(parent));
                    cx.notify();
                }
            }
            "[" if self.mode == AppMode::Monitor => {
                self.span = match self.span {
                    WindowSpan::OneMin => WindowSpan::FifteenMin,
                    WindowSpan::FiveMin => WindowSpan::OneMin,
                    WindowSpan::FifteenMin => WindowSpan::FiveMin,
                };
                cx.notify();
            }
            "]" if self.mode == AppMode::Monitor => {
                self.span = match self.span {
                    WindowSpan::OneMin => WindowSpan::FiveMin,
                    WindowSpan::FiveMin => WindowSpan::FifteenMin,
                    WindowSpan::FifteenMin => WindowSpan::OneMin,
                };
                cx.notify();
            }
            _ => {}
        }
    }

    fn render_toolbar(
        &self,
        storage_snap: &StorageSnapshot,
        tunnels: &[ActiveTunnel],
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mode_btn = |id: &'static str, label: &'static str, target: AppMode, cx: &mut Context<Self>| {
            let active = self.mode == target;
            div()
                .id(id)
                .px_2()
                .py(px(2.0))
                .rounded_sm()
                .cursor_pointer()
                .bg(if active {
                    theme.surface
                } else {
                    gpui::transparent_black().into()
                })
                .border_1()
                .border_color(if active {
                    theme.border
                } else {
                    gpui::transparent_black().into()
                })
                .text_xs()
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(if active { theme.text } else { theme.text_muted })
                .hover(|s| s.text_color(theme.text))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(move |this, _, window, cx| {
                    if this.mode != target {
                        this.mode = target;
                        this.filter.clear();
                        let placeholder = match target {
                            AppMode::Monitor => "Filter processes (/)",
                            AppMode::Ports => "Filter ports, titles (/)",
                            AppMode::Storage => "Filter paths (/)",
                        };
                        this.filter_input.update(cx, |state, cx| {
                            state.set_value("", window, cx);
                            state.set_placeholder(placeholder, window, cx);
                        });
                        window.focus(&this.focus_handle);
                        this.storage_confirm_trash = None;
                        this.storage.send(StorageCmd::SetActive(target == AppMode::Storage));
                        cx.notify();
                    }
                }))
                .child(label)
        };

        let sub_tab_btn = |id: &'static str,
                           label: String,
                           target: StorageSubView,
                           cx: &mut Context<Self>| {
            let active = self.storage_sub_view == target;
            div()
                .id(id)
                .px(px(10.0))
                .py(px(3.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .bg(if active {
                    theme.surface
                } else {
                    gpui::transparent_black().into()
                })
                .border_1()
                .border_color(if active {
                    theme.border
                } else {
                    gpui::transparent_black().into()
                })
                .text_xs()
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(if active { theme.text } else { theme.text_muted })
                .hover(|s| s.text_color(theme.text))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.storage_sub_view = target;
                    this.storage_confirm_trash = None;
                    this.storage.send(StorageCmd::SetSubView(target));
                    cx.notify();
                }))
                .child(label)
        };

        let span_btn = |span: WindowSpan, active: bool, cx: &mut Context<Self>| {
            div()
                .id(SharedString::from(format!("span-{}", span.label())))
                .px_2()
                .py(px(2.0))
                .rounded(px(4.0))
                .cursor_pointer()
                .bg(if active {
                    theme.surface
                } else {
                    gpui::transparent_black().into()
                })
                .border_1()
                .border_color(if active {
                    theme.border
                } else {
                    gpui::transparent_black().into()
                })
                .text_xs()
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(if active { theme.text } else { theme.text_muted })
                .hover(|s| s.text_color(theme.text))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.span = span;
                    cx.notify();
                }))
                .child(span.label())
        };

        let toggle_pill = |id: &'static str,
                           label: &'static str,
                           active: bool,
                           on_toggle: fn(&mut FlockTop),
                           cx: &mut Context<Self>| {
            div()
                .id(id)
                .px_2()
                .py(px(3.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .bg(if active {
                    theme.surface
                } else {
                    gpui::transparent_black().into()
                })
                .border_1()
                .border_color(if active { theme.border } else { theme.grid })
                .text_xs()
                .font_weight(if active {
                    FontWeight::MEDIUM
                } else {
                    FontWeight::NORMAL
                })
                .text_color(if active { theme.text } else { theme.text_muted })
                .hover(|s| s.text_color(theme.text))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(move |this, _, _, cx| {
                    on_toggle(this);
                    cx.notify();
                }))
                .child(label)
        };

        let ghosts_label = match &storage_snap.summary {
            Some(s) if s.ghost_bytes > 0 => format!("Ghosts ({})", fmt_bytes(s.ghost_bytes)),
            _ => "Ghosts".to_string(),
        };
        let snaps_label = if storage_snap.total_snapshots > 0 {
            format!("Snapshots ({})", storage_snap.total_snapshots)
        } else {
            "Snapshots".to_string()
        };
        let sync_badge_text = match &storage_snap.status {
            StorageStatus::Building => "Indexing…".to_string(),
            StorageStatus::Ready if storage_snap.last_sync_ms > 0.0 => {
                format!("Live · {:.1} ms", storage_snap.last_sync_ms)
            }
            StorageStatus::Ready => format!("Built · {:.2} s", storage_snap.build_time_ms / 1000.0),
            StorageStatus::Error(_) => "Offline".to_string(),
            StorageStatus::Idle => "Idle".to_string(),
        };

        div()
            .flex()
            .items_center()
            .justify_between()
            .h(px(44.0))
            .px_3()
            .bg(theme.sidebar)
            .border_b_1()
            .border_color(theme.border)
            .window_control_area(WindowControlArea::Drag)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &gpui::MouseDownEvent, window, cx| {
                    window.focus(&this.focus_handle);
                    if event.click_count == 2 {
                        window.zoom_window();
                    } else {
                        window.start_window_move();
                    }
                    cx.stop_propagation();
                }),
            )
            .on_mouse_down(MouseButton::Right, |event, window, cx| {
                cx.stop_propagation();
                window.show_window_menu(event.position);
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .id("toggle-sidebar")
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.surface_hover))
                            .text_color(theme.text_muted)
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.sidebar_open = !this.sidebar_open;
                                cx.notify();
                            }))
                            .child("☰"),
                    )
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.text)
                            .child("Flock"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .ml_2()
                            .p(px(2.0))
                            .rounded(px(6.0))
                            .bg(Theme::with_alpha(theme.text, 0.06))
                            .child(mode_btn("mode-monitor", "Monitor", AppMode::Monitor, cx))
                            .child(mode_btn("mode-ports", "Ports", AppMode::Ports, cx))
                            .child(mode_btn("mode-storage", "Storage", AppMode::Storage, cx)),
                    ),
            )
            .child(match self.mode {
                AppMode::Monitor => div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(toggle_pill(
                        "toggle-processes",
                        "Processes",
                        self.show_processes,
                        |this| this.show_processes = !this.show_processes,
                        cx,
                    ))
                    .child(toggle_pill(
                        "toggle-graphs",
                        "Graphs",
                        self.show_graphs,
                        |this| this.show_graphs = !this.show_graphs,
                        cx,
                    )),
                AppMode::Ports => div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(toggle_pill(
                        "toggle-system-ports",
                        "System ports",
                        self.ports_show_system,
                        |this| this.ports_show_system = !this.ports_show_system,
                        cx,
                    )),
                AppMode::Storage => div()
                    .flex()
                    .items_center()
                    .gap(px(2.0))
                    .p(px(2.0))
                    .rounded(px(6.0))
                    .bg(Theme::with_alpha(theme.text, 0.06))
                    .child(sub_tab_btn(
                        "sub-explorer",
                        "Explorer".to_string(),
                        StorageSubView::Explorer,
                        cx,
                    ))
                    .child(sub_tab_btn(
                        "sub-ghosts",
                        ghosts_label,
                        StorageSubView::Ghosts,
                        cx,
                    ))
                    .child(sub_tab_btn(
                        "sub-snapshots",
                        snaps_label,
                        StorageSubView::Snapshots,
                        cx,
                    )),
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(match self.mode {
                        AppMode::Monitor => div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .p(px(2.0))
                            .rounded(px(6.0))
                            .bg(Theme::with_alpha(theme.text, 0.06))
                            .child(span_btn(
                                WindowSpan::OneMin,
                                self.span == WindowSpan::OneMin,
                                cx,
                            ))
                            .child(span_btn(
                                WindowSpan::FiveMin,
                                self.span == WindowSpan::FiveMin,
                                cx,
                            ))
                            .child(span_btn(
                                WindowSpan::FifteenMin,
                                self.span == WindowSpan::FifteenMin,
                                cx,
                            )),
                        AppMode::Ports => {
                            let count = tunnels.len();
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .px_1()
                                .text_xs()
                                .text_color(if count > 0 {
                                    theme.green
                                } else {
                                    theme.text_muted
                                })
                                .when(count > 0, |el| {
                                    el.child(div().size(px(6.0)).rounded_full().bg(theme.green))
                                })
                                .child(if count == 0 {
                                    "No tunnels".to_string()
                                } else if count == 1 {
                                    "1 tunnel".to_string()
                                } else {
                                    format!("{count} tunnels")
                                })
                        }
                        AppMode::Storage => div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .px_1()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(div().size(px(6.0)).rounded_full().bg(
                                        match storage_snap.status {
                                            StorageStatus::Ready => theme.green,
                                            StorageStatus::Building => theme.amber,
                                            StorageStatus::Error(_) => theme.red,
                                            StorageStatus::Idle => theme.text_muted,
                                        },
                                    ))
                                    .child(sync_badge_text),
                            )
                            .child(
                                div()
                                    .id("storage-rescan")
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(26.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(Theme::with_alpha(theme.text, 0.06)))
                                    .text_sm()
                                    .text_color(theme.text_muted)
                                    .tooltip(text_tooltip("Rescan disk & snapshots", theme))
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation()
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.storage.send(StorageCmd::ForceRebuild);
                                        cx.notify();
                                    }))
                                    .child("↻"),
                            ),
                    })
                    .child(
                        div()
                            .w(px(196.0))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
                            .child({
                                let mut input = Input::new(&self.filter_input)
                                    .small()
                                    .h(px(26.0))
                                    .text_xs()
                                    .rounded(px(6.0))
                                    .bg(theme.surface);
                                if !self.filter.is_empty() {
                                    input = input.suffix(
                                        div()
                                            .id("clear-filter")
                                            .px_1()
                                            .cursor_pointer()
                                            .text_xs()
                                            .text_color(theme.text_muted)
                                            .hover(|s| s.text_color(theme.text))
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, _, window, cx| {
                                                    cx.stop_propagation();
                                                    this.filter.clear();
                                                    this.filter_input.update(cx, |state, cx| {
                                                        state.set_value("", window, cx);
                                                    });
                                                    window.focus(&this.focus_handle);
                                                    cx.notify();
                                                }),
                                            )
                                            .child("×"),
                                    );
                                }
                                input
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .pl_2()
                            .border_l_1()
                            .border_color(theme.border)
                            .child(
                                div()
                                    .id("win-max")
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(26.0))
                                    .rounded_sm()
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.surface_hover))
                                    .window_control_area(WindowControlArea::Max)
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation()
                                    })
                                    .on_click(|_, window, _| window.zoom_window())
                                    .child(render_maximize_icon(theme.text_muted)),
                            )
                            .child(
                                div()
                                    .id("win-close")
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(26.0))
                                    .rounded_sm()
                                    .cursor_pointer()
                                    .hover(|s| s.bg(Theme::with_alpha(theme.red, 0.16)))
                                    .window_control_area(WindowControlArea::Close)
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation()
                                    })
                                    .on_click(|_, window, cx| {
                                        window.remove_window();
                                        cx.quit();
                                    })
                                    .child(render_close_icon(theme.text_muted)),
                            ),
                    ),
            )
            .into_any_element()
    }

    fn render_sidebar(
        &self,
        hosts: &[HostState],
        tunnels: &[ActiveTunnel],
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut sorted: Vec<&HostState> = hosts.iter().collect();
        sorted.sort_by(|a, b| {
            b.is_local
                .cmp(&a.is_local)
                .then(a.host_name.cmp(&b.host_name))
        });

        let items: Vec<AnyElement> = sorted
            .into_iter()
            .map(|h| {
                let is_sel = self.selected_host.as_deref() == Some(h.endpoint_id.as_str());
                let host_id = h.endpoint_id.clone();
                let link_label = if h.is_local {
                    "Local"
                } else if !h.online {
                    "Offline"
                } else if h.mdns_lan {
                    "LAN"
                } else {
                    "Relay"
                };

                let metrics = h.latest().map(|s| {
                    let total = s.mem_total_bytes.max(1) as f32;
                    let gtt_f = (s.gtt_used_bytes as f32 / total).clamp(0.0, 1.0);
                    let app_f = (s.mem_app_bytes as f32 / total).clamp(0.0, 1.0 - gtt_f);

                    let used_mem = s.mem_total_bytes.saturating_sub(s.mem_available_bytes);
                    let mem_short = format_bytes(used_mem);
                    // Combined compute busyness: peak of CPU and GPU utilization (shared APU envelope).
                    let busy_pct = s.cpu_percent.max(s.gpu_busy_percent.unwrap_or(0.0));
                    // Total power: battery draw when discharging, otherwise APU socket PPT.
                    let total_watts = if s.battery_charging == Some(false) {
                        s.battery_watts.filter(|&w| w > 0.5).or(s.gpu_power_watts)
                    } else {
                        s.gpu_power_watts
                    };
                    let power_summary = match total_watts {
                        Some(w) => format!("{mem_short} · {busy_pct:.0}% · {w:.0}W"),
                        None => format!("{mem_short} · {busy_pct:.0}%"),
                    };

                    let mut tip_parts = vec![format!(
                        "Mem {} / {} (GPU {} · App {})",
                        format_bytes(used_mem),
                        format_bytes(s.mem_total_bytes),
                        format_bytes(s.gtt_used_bytes),
                        format_bytes(s.mem_app_bytes),
                    )];
                    tip_parts.push(format!("CPU {:.0}%", s.cpu_percent));
                    if let Some(g) = s.gpu_busy_percent {
                        tip_parts.push(format!("GPU {g:.0}%"));
                    }
                    if let Some(w) = total_watts {
                        tip_parts.push(format!("{w:.1} W"));
                    }
                    let tip = tip_parts.join(" · ");
                    let user_ports = h.ports.iter().filter(|p| !p.is_system).count();
                    let host_tunnels = tunnels
                        .iter()
                        .filter(|t| t.peer_id == h.endpoint_id)
                        .count();

                    (
                        gtt_f,
                        app_f,
                        power_summary,
                        tip,
                        s.battery_percent,
                        s.battery_charging,
                        user_ports,
                        host_tunnels,
                    )
                });
                let row_tip = metrics.as_ref().map(|m| m.3.clone());

                div()
                    .id(SharedString::from(format!("host-{}", h.endpoint_id)))
                    .relative()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .px_3()
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(theme.grid)
                    .cursor_pointer()
                    .bg(if is_sel {
                        theme.sidebar_selected
                    } else {
                        gpui::transparent_black().into()
                    })
                    .hover(|s| {
                        if is_sel {
                            s.bg(theme.sidebar_selected)
                        } else {
                            s.bg(theme.sidebar_hover)
                        }
                    })
                    .when_some(row_tip, |el, tip| el.tooltip(text_tooltip(tip, theme)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected_host = Some(host_id.clone());
                        cx.notify();
                    }))
                    .when(is_sel, |el| {
                        el.child(
                            div()
                                .absolute()
                                .left_0()
                                .top_0()
                                .bottom_0()
                                .w(px(2.0))
                                .bg(theme.text_muted),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(7.0))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .size(px(7.0))
                                            .flex_shrink_0()
                                            .rounded_full()
                                            .bg(if h.online {
                                                Theme::with_alpha(theme.green, 1.0)
                                            } else {
                                                Theme::with_alpha(theme.text_muted, 0.45)
                                            }),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .truncate()
                                            .font_weight(if is_sel {
                                                FontWeight::SEMIBOLD
                                            } else {
                                                FontWeight::MEDIUM
                                            })
                                            .text_color(if h.online || is_sel {
                                                theme.text
                                            } else {
                                                theme.text_muted
                                            })
                                            .child(h.host_name.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(link_label),
                            ),
                    )
                    .when_some(
                        metrics,
                        |el, (gtt_f, app_f, summary, _tip, bat_pct, bat_chg, user_ports, host_tunnels)| {
                            el.child(
                                div()
                                    .flex()
                                    .h(px(3.0))
                                    .w_full()
                                    .overflow_hidden()
                                    .bg(Theme::with_alpha(theme.text, 0.08))
                                    .child(div().h_full().w(gpui::relative(gtt_f)).bg(theme.gtt))
                                    .child(div().h_full().w(gpui::relative(app_f)).bg(theme.app_rss)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_2()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(div().truncate().child(summary))
                                    .when_some(bat_pct, |row, pct| {
                                        row.child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(4.0))
                                                .flex_shrink_0()
                                                .child(render_battery_icon(pct, bat_chg, theme))
                                                .child(format!("{pct:.0}%")),
                                        )
                                    }),
                            )
                            .when(user_ports > 0 || host_tunnels > 0, |el| {
                                let label = match (user_ports, host_tunnels) {
                                    (p, 0) => format!("{p} {}", if p == 1 { "port" } else { "ports" }),
                                    (0, t) => format!("{t} {}", if t == 1 { "tunnel" } else { "tunnels" }),
                                    (p, t) => format!(
                                        "{p} {} · {t} {}",
                                        if p == 1 { "port" } else { "ports" },
                                        if t == 1 { "tunnel" } else { "tunnels" }
                                    ),
                                };
                                el.child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.0))
                                        .text_size(px(11.0))
                                        .text_color(if host_tunnels > 0 {
                                            theme.green
                                        } else {
                                            theme.text_muted
                                        })
                                        .when(host_tunnels > 0, |r| {
                                            r.child(div().size(px(5.0)).rounded_full().bg(theme.green))
                                        })
                                        .child(label),
                                )
                            })
                        },
                    )
                    .into_any_element()
            })
            .collect();

        div()
            .flex()
            .flex_col()
            .w(px(224.0))
            .h_full()
            .flex_shrink_0()
            .bg(theme.sidebar)
            .border_r_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .h(px(32.0))
                    .flex_shrink_0()
                    .px_3()
                    .bg(theme.sidebar)
                    .border_b_1()
                    .border_color(theme.grid)
                    .text_size(px(10.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.text_muted)
                    .child("DEVICES"),
            )
            .children(items)
            .into_any_element()
    }

    fn render_processes_section(
        &self,
        hosts: &[HostState],
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let filter_lc = self.filter.to_lowercase();

        let mut rows: Vec<ProcessSample> = self
            .active_host(hosts)
            .map(|h| {
                h.processes
                    .iter()
                    .filter(|p| filter_lc.is_empty() || p.name.to_lowercase().contains(&filter_lc))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();

        let total_rows = rows.len();

        let section_header = div()
            .id("section-hdr-processes")
            .flex()
            .items_center()
            .justify_between()
            .h(px(38.0))
            .flex_shrink_0()
            .px(px(16.0))
            .cursor_pointer()
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.grid)
            .hover(|s| s.bg(theme.surface_hover))
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_processes = !this.show_processes;
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.text)
                    .child(if self.show_processes { "▾" } else { "▸" })
                    .child(format!("Processes ({total_rows})")),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(if self.show_processes { "Hide" } else { "Show" }),
            );

        if !self.show_processes {
            return div()
                .flex()
                .flex_col()
                .flex_shrink_0()
                .child(section_header)
                .into_any_element();
        }

        rows.sort_by(|a, b| {
            let ord = match self.sort_col {
                SortCol::Name => a.name.cmp(&b.name),
                SortCol::Pid => a.pid.cmp(&b.pid),
                SortCol::Cpu => a.cpu_percent.total_cmp(&b.cpu_percent),
                SortCol::Gpu => a.gpu_percent.total_cmp(&b.gpu_percent),
                SortCol::Rss => a.rss_bytes.cmp(&b.rss_bytes),
                SortCol::Gtt => a.gtt_bytes.cmp(&b.gtt_bytes),
                SortCol::Vram => a.vram_bytes.cmp(&b.vram_bytes),
            };
            if self.sort_desc { ord.reverse() } else { ord }
        });

        let max_gtt = rows
            .iter()
            .map(|p| p.gtt_bytes)
            .max()
            .unwrap_or(1)
            .max(1) as f32;

        let hdr_cell = |col: SortCol,
                        title: &'static str,
                        width: Pixels,
                        right: bool,
                        cx: &mut Context<Self>| {
            let active = self.sort_col == col;
            let arrow = if active {
                if self.sort_desc { " ▼" } else { " ▲" }
            } else {
                ""
            };
            div()
                .id(SharedString::from(format!("hdr-{title}")))
                .flex()
                .items_center()
                .when(right, |el| el.justify_end())
                .w(width)
                .flex_shrink_0()
                .cursor_pointer()
                .text_size(px(11.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(if active { theme.text } else { theme.text_muted })
                .hover(|s| s.text_color(theme.text))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.toggle_sort(col);
                    cx.notify();
                }))
                .child(format!("{title}{arrow}"))
        };

        let row_els: Vec<AnyElement> = rows
            .into_iter()
            .take(50)
            .map(|p| {
                let gtt_bar_w = ((p.gtt_bytes as f32 / max_gtt) * 48.0).round();
                let full_cmd = if p.cmdline.is_empty() {
                    p.name.clone()
                } else {
                    p.cmdline.clone()
                };
                div()
                    .id(("proc-row", p.pid as usize))
                    .flex()
                    .items_center()
                    .h(px(32.0))
                    .flex_shrink_0()
                    .px(px(16.0))
                    .bg(theme.surface)
                    .border_b_1()
                    .border_color(theme.grid)
                    .hover(|s| s.bg(theme.surface_hover))
                    .tooltip(text_tooltip(full_cmd, theme))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(140.0))
                            .pr_3()
                            .child(
                                div()
                                    .w_full()
                                    .truncate()
                                    .text_sm()
                                    .text_color(theme.text)
                                    .child(p.name),
                            ),
                    )
                    .child(
                        div()
                            .w(px(76.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(format!("{}", p.pid)),
                    )
                    .child(
                        div()
                            .w(px(76.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(if p.cpu_percent > 0.05 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(format!("{:.1}%", p.cpu_percent)),
                    )
                    .child(
                        div()
                            .w(px(76.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(if p.gpu_percent > 0.05 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(format!("{:.1}%", p.gpu_percent)),
                    )
                    .child(
                        div()
                            .w(px(92.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(theme.text)
                            .child(format_bytes(p.rss_bytes)),
                    )
                    .child(
                        div()
                            .w(px(156.0))
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap_2()
                            .text_xs()
                            .font_weight(if p.gtt_bytes > 0 {
                                FontWeight::MEDIUM
                            } else {
                                FontWeight::NORMAL
                            })
                            .text_color(if p.gtt_bytes > 0 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(format_bytes(p.gtt_bytes))
                            .child(
                                div()
                                    .w(px(48.0))
                                    .h(px(6.0))
                                    .rounded_full()
                                    .overflow_hidden()
                                    .bg(Theme::with_alpha(theme.text, 0.06))
                                    .child(
                                        div()
                                            .h_full()
                                            .w(px(gtt_bar_w))
                                            .rounded_full()
                                            .bg(theme.gtt),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .w(px(92.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(if p.vram_bytes > 0 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(format_bytes(p.vram_bytes)),
                    )
                    .into_any_element()
            })
            .collect();

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h(px(150.0))
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.border)
            .child(section_header)
            .child(
                div()
                    .flex()
                    .items_center()
                    .h(px(28.0))
                    .flex_shrink_0()
                    .px(px(16.0))
                    .bg(theme.canvas)
                    .border_b_1()
                    .border_color(theme.border)
                    .child(
                        div()
                            .id("hdr-name")
                            .flex_1()
                            .min_w(px(140.0))
                            .pr_3()
                            .cursor_pointer()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if self.sort_col == SortCol::Name {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .hover(|s| s.text_color(theme.text))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_sort(SortCol::Name);
                                cx.notify();
                            }))
                            .child(if self.sort_col == SortCol::Name {
                                if self.sort_desc {
                                    "Process Name ▼"
                                } else {
                                    "Process Name ▲"
                                }
                            } else {
                                "Process Name"
                            }),
                    )
                    .child(hdr_cell(SortCol::Pid, "PID", px(76.0), true, cx))
                    .child(hdr_cell(SortCol::Cpu, "CPU %", px(76.0), true, cx))
                    .child(hdr_cell(SortCol::Gpu, "GPU %", px(76.0), true, cx))
                    .child(hdr_cell(SortCol::Rss, "RSS", px(92.0), true, cx))
                    .child(hdr_cell(SortCol::Gtt, "GPU Mem", px(156.0), true, cx))
                    .child(hdr_cell(SortCol::Vram, "VRAM", px(92.0), true, cx)),
            )
            .child(
                div()
                    .id("process-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .overflow_y_scroll()
                    .children(row_els),
            )
            .into_any_element()
    }

    fn render_graphs_section(
        &self,
        hosts: &[HostState],
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let host = self.active_host(hosts);
        let host_label = host.map(|h| h.host_name.as_str()).unwrap_or("connecting…");

        let section_header = div()
            .id("section-hdr-graphs")
            .flex()
            .items_center()
            .justify_between()
            .h(px(38.0))
            .flex_shrink_0()
            .px(px(16.0))
            .cursor_pointer()
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.grid)
            .hover(|s| s.bg(theme.surface_hover))
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_graphs = !this.show_graphs;
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.text)
                    .child(if self.show_graphs { "▾" } else { "▸" })
                    .child(format!("Overview Graphs — {host_label}")),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(if self.show_graphs { "Hide" } else { "Show" }),
            );

        if !self.show_graphs {
            return div()
                .flex()
                .flex_col()
                .flex_shrink_0()
                .child(section_header)
                .into_any_element();
        }

        let Some(host) = host else {
            return div()
                .flex()
                .flex_col()
                .flex_1()
                .bg(theme.canvas)
                .child(section_header)
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_color(theme.text_muted)
                        .child("Waiting for telemetry from flock daemon…"),
                )
                .into_any_element();
        };

        let window_secs = self.span.seconds();
        let slice: Vec<&TelemetrySample> = host
            .samples
            .iter()
            .rev()
            .take(window_secs)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let timestamps_ms: Vec<u64> = slice.iter().map(|s| s.timestamp_ms).collect();
        let latest = host.latest().cloned().unwrap_or_default();

        let make_hover_cb = |chart_id: ChartId, cx: &mut Context<Self>| {
            let view = cx.entity().downgrade();
            move |frac: Option<f32>, _window: &mut Window, cx: &mut App| {
                let _ = view.update(cx, |this, cx| match frac {
                    Some(f) => {
                        let changed = match this.hovered_chart {
                            Some((id, prev)) => id != chart_id || (prev - f).abs() > 0.001,
                            None => true,
                        };
                        if changed {
                            this.hovered_chart = Some((chart_id, f));
                            cx.notify();
                        }
                    }
                    None => {
                        if this.hovered_chart.is_some_and(|(id, _)| id == chart_id) {
                            this.hovered_chart = None;
                            cx.notify();
                        }
                    }
                });
            }
        };

        let hover_for = |chart_id: ChartId| {
            self.hovered_chart
                .and_then(|(id, f)| (id == chart_id).then_some(f))
        };

        // 1) Memory Over Time
        let total_gib = (latest.mem_total_bytes as f32 / (1024.0 * 1024.0 * 1024.0)).max(1.0);
        let to_gib = |b: u64| b as f32 / (1024.0 * 1024.0 * 1024.0);
        let mem_series = vec![
            ChartSeries {
                label: "VRAM",
                color: theme.vram,
                values: slice.iter().map(|s| to_gib(s.vram_used_bytes)).collect(),
                unit: SeriesUnit::GiB,
                fill: true,
            },
            ChartSeries {
                label: "File Cache",
                color: theme.cache,
                values: slice.iter().map(|s| to_gib(s.mem_cache_bytes)).collect(),
                unit: SeriesUnit::GiB,
                fill: true,
            },
            ChartSeries {
                label: "App Memory",
                color: theme.app_rss,
                values: slice.iter().map(|s| to_gib(s.mem_app_bytes)).collect(),
                unit: SeriesUnit::GiB,
                fill: true,
            },
            ChartSeries {
                label: "GPU Memory",
                color: theme.gtt,
                values: slice.iter().map(|s| to_gib(s.gtt_used_bytes)).collect(),
                unit: SeriesUnit::GiB,
                fill: true,
            },
        ];
        let mem_max_y = total_gib.ceil();
        let mem_y_labels = (0..=4)
            .rev()
            .map(|i| format!("{:.0}G", mem_max_y * i as f32 / 4.0))
            .collect();

        let (pressure_lbl, pressure_col) = if latest.mem_pressure_full_avg10 > 5.0
            || latest.mem_available_bytes < 2 * 1024 * 1024 * 1024
        {
            ("Memory Pressure: High", theme.red)
        } else if latest.mem_pressure_some_avg10 > 1.0
            || latest.mem_available_bytes < 8 * 1024 * 1024 * 1024
        {
            ("Memory Pressure: Elevated", theme.amber)
        } else {
            ("Memory Pressure: Nominal", theme.green)
        };

        let used_bytes = latest
            .mem_total_bytes
            .saturating_sub(latest.mem_available_bytes);
        let total = latest.mem_total_bytes.max(1) as f32;
        let bar_w = 236.0f32;
        let w_gtt = (bar_w * (latest.gtt_used_bytes as f32 / total).clamp(0.0, 1.0)).round();
        let w_app = (bar_w * (latest.mem_app_bytes as f32 / total).clamp(0.0, 1.0)).round();
        let w_cache = (bar_w * (latest.mem_cache_bytes as f32 / total).clamp(0.0, 1.0)).round();
        let w_vram = (bar_w * (latest.vram_used_bytes as f32 / total).clamp(0.0, 1.0))
            .max(if latest.vram_used_bytes > 0 { 3.0 } else { 0.0 })
            .round();

        let kv = |k: &'static str, v: String, dot: Option<Rgba>| {
            div()
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .size(px(8.0))
                                .rounded_full()
                                .flex_shrink_0()
                                .when_some(dot, |d, col| d.bg(col)),
                        )
                        .child(div().text_color(theme.text_muted).child(k)),
                )
                .child(
                    div()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.text)
                        .child(v),
                )
        };

        let mem_card = div()
            .flex()
            .flex_col()
            .when(self.show_processes, |el| el.flex_shrink_0())
            .when(!self.show_processes, |el| el.flex_1().min_h(px(236.0)))
            .p_3()
            .rounded_md()
            .bg(theme.surface)
            .border_1()
            .border_color(theme.border)
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_shrink_0()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_sm()
                            .text_color(theme.text)
                            .child("Memory Over Time"),
                    )
                    .child(
                        div()
                            .px_2()
                            .py(px(2.0))
                            .rounded_sm()
                            .bg(Theme::with_alpha(pressure_col, 0.14))
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(pressure_col)
                            .child(pressure_lbl),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(176.0))
                    .gap_4()
                    .child(
                        div()
                            .flex_1()
                            .h_full()
                            .min_h(px(176.0))
                            .child(render_area_chart(
                        "mem-chart-plot",
                        mem_series,
                        timestamps_ms.clone(),
                        mem_max_y,
                        window_secs,
                        true,
                        mem_y_labels,
                        self.span.x_labels(),
                        self.mem_plot_bounds.clone(),
                        hover_for(ChartId::Memory),
                        make_hover_cb(ChartId::Memory, cx),
                        theme,
                    )))
                    .child(
                        div()
                            .w(px(244.0))
                            .flex_shrink_0()
                            .flex()
                            .flex_col()
                            .justify_between()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .flex()
                                    .h(px(10.0))
                                    .w(px(bar_w))
                                    .rounded_sm()
                                    .overflow_hidden()
                                    .bg(theme.grid)
                                    .child(div().h_full().w(px(w_gtt)).bg(theme.gtt))
                                    .child(div().h_full().w(px(w_app)).bg(theme.app_rss))
                                    .child(div().h_full().w(px(w_cache)).bg(theme.cache))
                                    .child(div().h_full().w(px(w_vram)).bg(theme.vram)),
                            )
                            .child(kv(
                                "Physical Memory",
                                format_bytes(latest.mem_total_bytes),
                                None,
                            ))
                            .child(kv("Memory Used", format_bytes(used_bytes), None))
                            .child(kv(
                                "GPU Memory",
                                format!(
                                    "{} / {}",
                                    format_bytes(latest.gtt_used_bytes),
                                    format_bytes(latest.gtt_total_bytes)
                                ),
                                Some(theme.gtt),
                            ))
                            .child(kv(
                                "App Memory",
                                format_bytes(latest.mem_app_bytes),
                                Some(theme.app_rss),
                            ))
                            .child(kv(
                                "VRAM",
                                format!(
                                    "{} / {}",
                                    format_bytes(latest.vram_used_bytes),
                                    format_bytes(latest.vram_total_bytes)
                                ),
                                Some(theme.vram),
                            ))
                            .child(kv(
                                "File Cache",
                                format_bytes(latest.mem_cache_bytes),
                                Some(theme.cache),
                            ))
                            .child(kv("Swap Used", format_bytes(latest.swap_used_bytes), None)),
                    ),
            );

        // 2) CPU Over Time (Usage %) + per-core bars
        let cpu_series = vec![ChartSeries {
            label: "CPU",
            color: theme.app_rss,
            values: slice.iter().map(|s| s.cpu_percent).collect(),
            unit: SeriesUnit::Percent,
            fill: true,
        }];
        let pct_labels: Vec<String> = vec!["100%", "75%", "50%", "25%", "0%"]
            .into_iter()
            .map(String::from)
            .collect();

        let core_bars: Vec<AnyElement> = latest
            .per_core_percent
            .iter()
            .enumerate()
            .map(|(idx, &pct)| {
                let h = ((pct / 100.0).clamp(0.08, 1.0) * 22.0).round();
                let tip = format!("Thread {idx}: {pct:.1}%");
                div()
                    .id(("cpu-core", idx))
                    .flex()
                    .flex_col()
                    .justify_end()
                    .flex_1()
                    .max_w(px(12.0))
                    .h(px(22.0))
                    .rounded_sm()
                    .bg(theme.grid)
                    .hover(|s| s.bg(theme.border))
                    .tooltip(text_tooltip(tip, theme))
                    .child(
                        div()
                            .w_full()
                            .h(px(h))
                            .rounded_sm()
                            .bg(if pct > 80.0 {
                                theme.compute
                            } else {
                                theme.app_rss
                            }),
                    )
                    .into_any_element()
            })
            .collect();

        let cpu_card = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h(px(168.0))
            .p_3()
            .rounded_md()
            .bg(theme.surface)
            .border_1()
            .border_color(theme.border)
            .gap_2()
            .child(
                div()
                    .flex()
                    .justify_between()
                    .flex_shrink_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(div().size(px(8.0)).rounded_full().bg(theme.app_rss))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_sm()
                                    .text_color(theme.text)
                                    .child(format!("CPU ({:.1}%)", latest.cpu_percent)),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(format!("{} threads", latest.per_core_percent.len())),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h(px(84.0))
                    .child(render_area_chart(
                        "cpu-chart-plot",
                        cpu_series,
                        timestamps_ms.clone(),
                        100.0,
                        window_secs,
                        false,
                        pct_labels.clone(),
                        self.span.x_labels(),
                        self.cpu_plot_bounds.clone(),
                        hover_for(ChartId::Cpu),
                        make_hover_cb(ChartId::Cpu, cx),
                        theme,
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_end()
                    .gap(px(2.0))
                    .h(px(24.0))
                    .flex_shrink_0()
                    .pl(px(46.0))
                    .children(core_bars),
            );

        // 3) GPU Busy & GPU Memory Over Time
        let gtt_max = latest.gtt_total_bytes.max(1) as f32;
        let gpu_series = vec![
            ChartSeries {
                label: "GPU Busy",
                color: theme.compute,
                values: slice
                    .iter()
                    .map(|s| s.gpu_busy_percent.unwrap_or(0.0))
                    .collect(),
                unit: SeriesUnit::Percent,
                fill: true,
            },
            ChartSeries {
                label: "GPU Mem",
                color: theme.gtt,
                values: slice
                    .iter()
                    .map(|s| (s.gtt_used_bytes as f32 / gtt_max * 100.0).clamp(0.0, 100.0))
                    .collect(),
                unit: SeriesUnit::Percent,
                fill: true,
            },
        ];

        let gpu_right_el: Option<AnyElement> = latest.battery_percent.map(|bat| {
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .text_xs()
                .text_color(theme.text_muted)
                .child(render_battery_icon(bat, latest.battery_charging, theme))
                .child(format!("{bat:.0}%"))
                .into_any_element()
        });

        let gpu_card = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h(px(168.0))
            .p_3()
            .rounded_md()
            .bg(theme.surface)
            .border_1()
            .border_color(theme.border)
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .flex_shrink_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(div().size(px(8.0)).rounded_full().bg(theme.compute))
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_sm()
                                    .text_color(theme.text)
                                    .child(format!(
                                        "GPU ({:.0}%)",
                                        latest.gpu_busy_percent.unwrap_or(0.0)
                                    )),
                            ),
                    )
                    .when_some(gpu_right_el, |el, right| el.child(right)),
            )
            .child(
                div()
                    .flex_1()
                    .min_h(px(84.0))
                    .child(render_area_chart(
                        "gpu-chart-plot",
                        gpu_series,
                        timestamps_ms.clone(),
                        100.0,
                        window_secs,
                        false,
                        pct_labels,
                        self.span.x_labels(),
                        self.gpu_plot_bounds.clone(),
                        hover_for(ChartId::Gpu),
                        make_hover_cb(ChartId::Gpu, cx),
                        theme,
                    )),
            )
            .child(
                div()
                    .h(px(24.0))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pl(px(46.0))
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(div().size(px(8.0)).rounded_full().bg(theme.gtt))
                            .child(format!(
                                "GPU Mem {} / {}",
                                format_bytes(latest.gtt_used_bytes),
                                format_bytes(latest.gtt_total_bytes),
                            )),
                    )
                    .child(format!(
                        "VRAM {} / {}",
                        format_bytes(latest.vram_used_bytes),
                        format_bytes(latest.vram_total_bytes),
                    )),
            );

        // 4) Unified Thermal, Power & Fan Controller card (all wattages + temperatures live here)
        let has_cpu_temp = slice.iter().any(|s| s.cpu_temp_c.is_some());
        let has_gpu_temp = slice.iter().any(|s| s.gpu_temp_c.is_some());
        let has_apu_power = slice
            .iter()
            .any(|s| s.thermal.is_some() || s.gpu_power_watts.is_some());
        let has_bat_power = slice
            .iter()
            .any(|s| s.battery_watts.is_some_and(|w| w > 0.5));
        let has_thermal_card =
            latest.thermal.is_some() || has_cpu_temp || has_gpu_temp || has_apu_power || has_bat_power;

        let thermal_card: Option<AnyElement> = has_thermal_card.then(|| {
            let psu_orange = gpui::rgb(0xD96B27);
            let power_max_w: f32 = if latest.thermal.is_some() || latest.battery_percent.is_none() {
                160.0
            } else {
                60.0
            };
            let thermal_y_labels: Vec<String> = vec!["100", "75", "50", "25", "0"]
                .into_iter()
                .map(String::from)
                .collect();

            let mut thermal_series: Vec<ChartSeries> = Vec::new();

            let has_psu_floor = slice.iter().any(|s| {
                s.thermal
                    .as_ref()
                    .is_some_and(|t| t.psu_floor_duty_pct > 0.5)
            });

            if latest.thermal.is_some() {
                thermal_series.push(ChartSeries {
                    label: "Fan Duty",
                    color: theme.app_rss,
                    values: slice
                        .iter()
                        .map(|s| s.thermal.as_ref().map(|t| t.duty_pct as f32).unwrap_or(0.0))
                        .collect(),
                    unit: SeriesUnit::Percent,
                    fill: true,
                });

                if has_psu_floor {
                    thermal_series.push(ChartSeries {
                        label: "PSU Floor",
                        color: theme.gtt,
                        values: slice
                            .iter()
                            .map(|s| {
                                s.thermal
                                    .as_ref()
                                    .map(|t| t.psu_floor_duty_pct)
                                    .unwrap_or(0.0)
                            })
                            .collect(),
                        unit: SeriesUnit::Percent,
                        fill: false,
                    });
                }
            }

            if has_apu_power {
                thermal_series.push(ChartSeries {
                    label: "Power",
                    color: theme.green,
                    values: slice
                        .iter()
                        .map(|s| {
                            let w = s
                                .thermal
                                .as_ref()
                                .map(|t| t.power_watts)
                                .or(s.gpu_power_watts)
                                .unwrap_or(0.0);
                            (w / power_max_w * 100.0).clamp(0.0, 100.0)
                        })
                        .collect(),
                    unit: SeriesUnit::Watts(power_max_w / 100.0),
                    fill: false,
                });
            }

            if has_bat_power && latest.thermal.is_none() {
                thermal_series.push(ChartSeries {
                    label: "Battery",
                    color: theme.app_rss,
                    values: slice
                        .iter()
                        .map(|s| {
                            (s.battery_watts.unwrap_or(0.0) / power_max_w * 100.0).clamp(0.0, 100.0)
                        })
                        .collect(),
                    unit: SeriesUnit::Watts(power_max_w / 100.0),
                    fill: false,
                });
            }

            if has_cpu_temp {
                thermal_series.push(ChartSeries {
                    label: "CPU Temp",
                    color: theme.red,
                    values: slice
                        .iter()
                        .map(|s| s.cpu_temp_c.unwrap_or(0.0).clamp(0.0, 100.0))
                        .collect(),
                    unit: SeriesUnit::Celsius,
                    fill: false,
                });
            }

            if has_gpu_temp {
                thermal_series.push(ChartSeries {
                    label: "GPU Temp",
                    color: theme.amber,
                    values: slice
                        .iter()
                        .map(|s| s.gpu_temp_c.unwrap_or(0.0).clamp(0.0, 100.0))
                        .collect(),
                    unit: SeriesUnit::Celsius,
                    fill: false,
                });
            }

            if latest.thermal.is_some() {
                if has_psu_floor {
                    thermal_series.push(ChartSeries {
                        label: "PSU Est",
                        color: psu_orange,
                        values: slice
                            .iter()
                            .map(|s| {
                                s.thermal
                                    .as_ref()
                                    .map(|t| t.psu_est_c.clamp(0.0, 100.0))
                                    .unwrap_or(0.0)
                            })
                            .collect(),
                        unit: SeriesUnit::Celsius,
                        fill: false,
                    });
                }

                thermal_series.push(ChartSeries {
                    label: "Ambient",
                    color: theme.cache,
                    values: slice
                        .iter()
                        .map(|s| {
                            s.thermal
                                .as_ref()
                                .map(|t| t.ambient_c.clamp(0.0, 100.0))
                                .unwrap_or(0.0)
                        })
                        .collect(),
                    unit: SeriesUnit::Celsius,
                    fill: false,
                });
            }

            let title = if latest.thermal.is_some() {
                "Thermal & Fan (fw-thermal)"
            } else {
                "Thermal & Power"
            };

            let header_badge: Option<AnyElement> = latest.thermal.as_ref().map(|th| {
                let driver_col = if th.emergency {
                    theme.red
                } else if th.reason == "psu-heat-floor" || th.reason == "die-backstop" {
                    theme.amber
                } else if th.reason == "wattage" {
                    theme.app_rss
                } else {
                    theme.green
                };
                div()
                    .px_2()
                    .py(px(2.0))
                    .rounded_sm()
                    .bg(Theme::with_alpha(driver_col, 0.14))
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(driver_col)
                    .child(format!("Driver: {}", th.reason))
                    .into_any_element()
            });

            let cpu_temp_str = latest
                .cpu_temp_c
                .map(|c| format!("{c:.1}°C"))
                .unwrap_or_else(|| "—".to_string());
            let gpu_temp_str = latest
                .gpu_temp_c
                .map(|g| format!("{g:.1}°C"))
                .unwrap_or_else(|| "—".to_string());

            let stats_col = if let Some(th) = latest.thermal.as_ref() {
                div()
                    .w(px(244.0))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(2.0))
                    .child(kv(
                        "Fan Speed",
                        format!("{} RPM ({}%)", th.fan_rpm, th.duty_pct),
                        Some(theme.app_rss),
                    ))
                    .child(kv(
                        "Power / EMA",
                        format!("{:.1} W / {:.1} W", th.power_watts, th.power_ema_w),
                        has_apu_power.then_some(theme.green),
                    ))
                    .child(kv("CPU Temp", cpu_temp_str, has_cpu_temp.then_some(theme.red)))
                    .child(kv("GPU Temp", gpu_temp_str, has_gpu_temp.then_some(theme.amber)))
                    .when(has_psu_floor, |el| {
                        el.child(kv(
                            "Virtual PSU",
                            format!("{:.1}°C (flr {:.0}%)", th.psu_est_c, th.psu_floor_duty_pct),
                            Some(psu_orange),
                        ))
                    })
                    .child(kv("Ambient", format!("{:.1}°C", th.ambient_c), Some(theme.cache)))
                    .child(kv("Wattage Target", format!("{:.0}%", th.power_duty_pct), None))
            } else {
                let bat_str = match (
                    latest.battery_percent,
                    latest.battery_watts,
                    latest.battery_charging,
                ) {
                    (Some(pct), Some(w), Some(true)) => format!("{pct:.0}% · +{w:.1} W"),
                    (Some(pct), Some(w), Some(false)) => format!("{pct:.0}% · {w:.1} W"),
                    (Some(pct), _, _) => format!("{pct:.0}%"),
                    _ => "—".to_string(),
                };
                div()
                    .w(px(244.0))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(3.0))
                    .child(kv("CPU Temp", cpu_temp_str, has_cpu_temp.then_some(theme.red)))
                    .child(kv("GPU Temp", gpu_temp_str, has_gpu_temp.then_some(theme.amber)))
                    .child(kv(
                        "APU Power",
                        latest
                            .gpu_power_watts
                            .map(|w| format!("{w:.1} W"))
                            .unwrap_or_else(|| "—".to_string()),
                        has_apu_power.then_some(theme.green),
                    ))
                    .child(kv(
                        "Battery",
                        bat_str,
                        has_bat_power.then_some(theme.app_rss),
                    ))
            };

            div()
                .flex()
                .flex_col()
                .flex_shrink_0()
                .p_3()
                .rounded_md()
                .bg(theme.surface)
                .border_1()
                .border_color(theme.border)
                .gap_2()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .flex_shrink_0()
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_sm()
                                .text_color(theme.text)
                                .child(title),
                        )
                        .when_some(header_badge, |el, badge| {
                            el.child(div().flex_shrink_0().child(badge))
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_1()
                        .min_h(px(164.0))
                        .gap_4()
                        .child(
                            div()
                                .flex_1()
                                .h_full()
                                .min_h(px(164.0))
                                .child(render_area_chart(
                                    "thermal-chart-plot",
                                    thermal_series,
                                    timestamps_ms,
                                    100.0,
                                    window_secs,
                                    false,
                                    thermal_y_labels,
                                    self.span.x_labels(),
                                    self.thermal_plot_bounds.clone(),
                                    hover_for(ChartId::Thermal),
                                    make_hover_cb(ChartId::Thermal, cx),
                                    theme,
                                )),
                        )
                        .child(stats_col),
                )
                .into_any_element()
        });

        // Fixed-column footer bar so changing rates never shift adjacent columns horizontally.
        let footer_col = |label: &'static str, value: String, with_divider: bool| {
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .when(with_divider, |el| {
                    el.pl_3().border_l_1().border_color(theme.grid)
                })
                .child(
                    div()
                        .flex_shrink_0()
                        .text_color(theme.text_muted)
                        .child(label),
                )
                .child(
                    div()
                        .truncate()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.text)
                        .child(value),
                )
        };

        let footer_bar = div()
            .flex()
            .items_center()
            .flex_shrink_0()
            .px_3()
            .py(px(6.0))
            .rounded_md()
            .bg(theme.surface)
            .border_1()
            .border_color(theme.border)
            .text_xs()
            .child(footer_col(
                "Disk",
                format!(
                    "R {} · W {}",
                    format_rate(latest.disk_read_bps),
                    format_rate(latest.disk_write_bps),
                ),
                false,
            ))
            .child(footer_col(
                "Net",
                format!(
                    "↓ {} · ↑ {}",
                    format_rate(latest.net_rx_bps),
                    format_rate(latest.net_tx_bps),
                ),
                true,
            ))
            .child(footer_col(
                "/ free",
                format!(
                    "{} / {}",
                    format_bytes(latest.root_free_bytes),
                    format_bytes(latest.root_total_bytes),
                ),
                true,
            ))
            .child(footer_col(
                "Flock cache",
                format!(
                    "{} hits ({})",
                    latest.cache_hits,
                    format_bytes(latest.cache_bytes_served),
                ),
                true,
            ));

        div()
            .flex()
            .flex_col()
            .when(!self.show_processes, |el| el.flex_1().min_h_0())
            .when(self.show_processes, |el| el.h(px(524.0)))
            .child(section_header)
            .child(
                div()
                    .id("graphs-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(10.0))
                    .gap(px(10.0))
                    .child(mem_card)
                    .child(
                        div()
                            .flex()
                            .when(self.show_processes, |el| el.flex_shrink_0().h(px(176.0)))
                            .when(!self.show_processes, |el| el.flex_1().min_h(px(176.0)))
                            .gap(px(10.0))
                            .child(cpu_card)
                            .child(gpu_card),
                    )
                    .when_some(thermal_card, |el, card| el.child(card))
                    .child(footer_bar),
            )
            .into_any_element()
    }
}

fn render_maximize_icon(color: Rgba) -> AnyElement {
    canvas(
        |bounds, _, _| bounds,
        move |bounds: Bounds<Pixels>, _, window, _| {
            let cx = f32::from(bounds.origin.x) + f32::from(bounds.size.width) * 0.5;
            let cy = f32::from(bounds.origin.y) + f32::from(bounds.size.height) * 0.5;
            let half = 4.25f32;
            let mut b = PathBuilder::stroke(px(1.25));
            b.move_to(point(px(cx - half), px(cy - half)));
            b.line_to(point(px(cx + half), px(cy - half)));
            b.line_to(point(px(cx + half), px(cy + half)));
            b.line_to(point(px(cx - half), px(cy + half)));
            b.close();
            if let Ok(path) = b.build() {
                window.paint_path(path, color);
            }
        },
    )
    .size(px(14.0))
    .into_any_element()
}

fn render_close_icon(color: Rgba) -> AnyElement {
    canvas(
        |bounds, _, _| bounds,
        move |bounds: Bounds<Pixels>, _, window, _| {
            let cx = f32::from(bounds.origin.x) + f32::from(bounds.size.width) * 0.5;
            let cy = f32::from(bounds.origin.y) + f32::from(bounds.size.height) * 0.5;
            let half = 4.25f32;
            let mut b1 = PathBuilder::stroke(px(1.35));
            b1.move_to(point(px(cx - half), px(cy - half)));
            b1.line_to(point(px(cx + half), px(cy + half)));
            if let Ok(path) = b1.build() {
                window.paint_path(path, color);
            }
            let mut b2 = PathBuilder::stroke(px(1.35));
            b2.move_to(point(px(cx + half), px(cy - half)));
            b2.line_to(point(px(cx - half), px(cy + half)));
            if let Ok(path) = b2.build() {
                window.paint_path(path, color);
            }
        },
    )
    .size(px(14.0))
    .into_any_element()
}

fn render_battery_icon(percent: f32, charging: Option<bool>, theme: Theme) -> AnyElement {
    let frac = (percent / 100.0).clamp(0.0, 1.0);
    let fill_col = if charging == Some(true) || percent > 30.0 {
        theme.green
    } else if percent > 15.0 {
        theme.amber
    } else {
        theme.red
    };
    canvas(
        |bounds, _, _| bounds,
        move |bounds: Bounds<Pixels>, _, window, _| {
            let x0 = f32::from(bounds.origin.x);
            let y0 = f32::from(bounds.origin.y);
            let body_w = 14.0f32;
            let body_h = 9.0f32;
            let by = y0 + (f32::from(bounds.size.height) - body_h) * 0.5;

            // Battery outline
            window.paint_quad(quad(
                Bounds::new(point(px(x0), px(by)), size(px(body_w), px(body_h))),
                px(1.5),
                gpui::transparent_black(),
                px(1.1),
                theme.text_muted,
                BorderStyle::Solid,
            ));

            // Positive terminal nub on right
            window.paint_quad(quad(
                Bounds::new(
                    point(px(x0 + body_w + 0.5), px(by + 2.5)),
                    size(px(2.0), px(4.0)),
                ),
                px(0.75),
                theme.text_muted,
                px(0.0),
                gpui::transparent_black(),
                BorderStyle::Solid,
            ));

            // Inner charge fill
            let inner_max_w = body_w - 4.0;
            let fill_w = (inner_max_w * frac).max(if frac > 0.0 { 1.5 } else { 0.0 });
            if fill_w > 0.0 {
                window.paint_quad(quad(
                    Bounds::new(
                        point(px(x0 + 2.0), px(by + 2.0)),
                        size(px(fill_w), px(body_h - 4.0)),
                    ),
                    px(0.75),
                    fill_col,
                    px(0.0),
                    gpui::transparent_black(),
                    BorderStyle::Solid,
                ));
            }
        },
    )
    .w(px(17.0))
    .h(px(11.0))
    .flex_shrink_0()
    .into_any_element()
}

impl Render for FlockTop {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = Theme::one_light();
        let (hosts, tunnels, favicons, err_banner) = {
            let guard = self.fleet.lock().unwrap();
            let err = if !guard.connected {
                guard.last_error.clone()
            } else {
                None
            };
            (
                guard.hosts.values().cloned().collect::<Vec<_>>(),
                guard.tunnels.clone(),
                guard.favicons.clone(),
                err,
            )
        };

        let storage_snap = self.storage.snapshot();
        let toast_overlay = self.render_toast_overlay(theme, cx);

        div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .overflow_hidden()
            .cursor(CursorStyle::Arrow)
            .track_focus(&self.focus_handle)
            .bg(theme.canvas)
            .text_color(theme.text)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, _cx| {
                    window.focus(&this.focus_handle);
                }),
            )
            .on_key_down(cx.listener(Self::on_key_down))
            .child(self.render_toolbar(&storage_snap, &tunnels, theme, cx))
            .when_some(err_banner, |el, msg| {
                el.child(
                    div()
                        .px_3()
                        .py_1()
                        .bg(Theme::with_alpha(theme.amber, 0.16))
                        .border_b_1()
                        .border_color(theme.border)
                        .text_xs()
                        .text_color(theme.amber)
                        .child(format!("Connecting to flock daemon: {msg}")),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .when(self.sidebar_open, |el| {
                        el.child(self.render_sidebar(&hosts, &tunnels, theme, cx))
                    })
                    .child(match self.mode {
                        AppMode::Monitor => div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .min_h_0()
                            .child(self.render_processes_section(&hosts, theme, cx))
                            .child(self.render_graphs_section(&hosts, theme, cx))
                            .into_any_element(),
                        AppMode::Ports => {
                            self.render_ports_workspace(&hosts, &tunnels, &favicons, theme, cx)
                        }
                        AppMode::Storage => {
                            self.render_storage_workspace(&hosts, &storage_snap, theme, cx)
                        }
                    }),
            )
            .when_some(toast_overlay, |el, toast| el.child(toast))
    }
}

fn main() {
    // Cap glibc per-thread malloc arenas so the 24-thread Btrfs cold build stays compact in RSS.
    #[cfg(target_env = "gnu")]
    {
        const M_ARENA_MAX: i32 = -8;
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        unsafe {
            mallopt(M_ARENA_MAX, 4);
        }
    }

    let cli = Cli::parse();
    let ipc_socket = cli.socket.clone();
    let fleet = Arc::new(Mutex::new(FleetState::default()));
    spawn_ipc_reader(cli.socket, fleet.clone());
    let storage = StorageHandle::spawn(cli.storage_socket);
    let initial_sub_view = match cli.storage_view.as_deref() {
        Some("ghosts") => StorageSubView::Ghosts,
        Some("snapshots") => StorageSubView::Snapshots,
        _ => StorageSubView::Explorer,
    };
    let initial_inspect = cli.inspect;
    let start_in_ports = cli.ports;
    let start_in_storage =
        cli.storage || cli.storage_view.is_some() || initial_inspect.is_some();

    Application::new().run(move |cx: &mut App| {
        gpui_component::init(cx);
        gpui_component::Theme::change(gpui_component::ThemeMode::Light, None, cx);
        {
            let flock_theme = Theme::one_light();
            let gt = gpui_component::Theme::global_mut(cx);
            gt.radius = px(6.0);
            gt.shadow = false;
            gt.font_size = px(16.0);
            gt.colors.window_border = flock_theme.border.into();
            gt.colors.background = flock_theme.surface.into();
            gt.colors.foreground = flock_theme.text.into();
            gt.colors.muted_foreground = flock_theme.text_muted.into();
            gt.colors.input = flock_theme.border.into();
            gt.colors.ring = flock_theme.app_rss.into();
            gt.colors.caret = flock_theme.app_rss.into();
            gt.colors.selection = Theme::with_alpha(flock_theme.app_rss, 0.22);
        }

        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1260.0), px(880.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Flock".into()),
                    ..Default::default()
                }),
                window_background: WindowBackgroundAppearance::Opaque,
                window_decorations: Some(WindowDecorations::Client),
                app_id: Some("flock".into()),
                window_min_size: Some(size(px(820.0), px(560.0))),
                ..Default::default()
            },
            |window, cx| {
                let view = cx.new(|cx| {
                    FlockTop::new(
                        fleet.clone(),
                        ipc_socket.clone(),
                        storage.clone(),
                        start_in_ports,
                        start_in_storage,
                        initial_sub_view,
                        initial_inspect.clone(),
                        window,
                        cx,
                    )
                });
                cx.new(|cx| Root::new(view, window, cx))
            },
        )
        .unwrap();
        cx.activate(true);
    });
}
