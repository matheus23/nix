//! GPUI One Light Storage workspace (`Explorer`, `Ghosts`, `Snapshots` Cliff & What-If Pruner)
//! backed by the live-syncing in-memory `BtrfsIndex` (`storage.rs`).

use gpui::{
    AnyElement, BorderStyle, Bounds, Context, FontWeight, Hsla, MouseButton, MouseDownEvent,
    MouseMoveEvent, PathBuilder, Pixels, Rgba, SharedString, canvas, div, linear_color_stop,
    linear_gradient, point, prelude::*, px, quad, size,
};

use btrfs_space_index::{ExploreRow, GhostItem, SnapshotRow, SnapshotTick, SpaceBreakdown};

use crate::{
    FlockTop, text_tooltip,
    protocol::HostState,
    storage::{
        ActionFeedback, PrivilegedAction, StorageCmd, StorageSnapshot, StorageStatus,
        StorageSubView,
    },
    theme::Theme,
};

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

// Unified Storage design tokens (4px spacing grid, 2 radii, 3-level surface ladder)
const PAD_X: f32 = 16.0;
const SUBBAR_H: f32 = 38.0;
const COL_HDR_H: f32 = 28.0;
const ROW_H: f32 = 32.0;
const INSPECTOR_W: f32 = 360.0;
const RADIUS_SM: f32 = 4.0;
const RADIUS_MD: f32 = 6.0;

fn spinner_glyph(frame: usize) -> &'static str {
    SPINNER_FRAMES[frame % SPINNER_FRAMES.len()]
}

fn section_header(label: &str, right: Option<String>, theme: Theme) -> AnyElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .child(
            div()
                .text_size(px(11.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.text_muted)
                .child(label.to_string()),
        )
        .when_some(right, |el, r| {
            el.child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.text)
                    .child(r),
            )
        })
        .into_any_element()
}

impl FlockTop {
    pub(crate) fn render_storage_workspace(
        &self,
        hosts: &[HostState],
        snap: &StorageSnapshot,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        // If user selected a non-local host in the sidebar, explain cleanly and offer a 1-click jump.
        if let Some(active) = self.active_host(hosts)
            && !active.is_local
        {
            let local_id = hosts
                .iter()
                .find(|h| h.is_local)
                .map(|h| h.endpoint_id.clone());
            let host_name = active.host_name.clone();
            return div()
                .flex()
                .flex_1()
                .items_center()
                .justify_center()
                .p_6()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap_3()
                        .max_w(px(460.0))
                        .p_5()
                        .rounded(px(6.0))
                        .bg(theme.surface)
                        .border_1()
                        .border_color(theme.border)
                        .child(
                            div()
                                .text_base()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.text)
                                .child(format!(
                                    "Storage is only available on this machine (not {host_name})"
                                )),
                        )
                        .child(
                            div()
                                .text_sm()
                                .text_color(theme.text_muted)
                                .child("Disk and snapshot analysis inspects local storage directly."),
                        )
                        .when_some(local_id, |el, lid| {
                            el.child(
                                div()
                                    .id("switch-local-host")
                                    .mt_1()
                                    .px_3()
                                    .py(px(6.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(theme.app_rss)
                                    .text_sm()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.surface)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.selected_host = Some(lid.clone());
                                        cx.notify();
                                    }))
                                    .child("Switch to This Machine"),
                            )
                        }),
                )
                .into_any_element();
        }

        match &snap.status {
            StorageStatus::Idle | StorageStatus::Building => {
                return div()
                    .flex()
                    .flex_1()
                    .items_center()
                    .justify_center()
                    .p_6()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .items_center()
                            .gap_3()
                            .px_6()
                            .py_5()
                            .rounded(px(8.0))
                            .bg(theme.surface)
                            .border_1()
                            .border_color(theme.border)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(34.0))
                                    .rounded_full()
                                    .bg(Theme::with_alpha(theme.app_rss, 0.10))
                                    .text_lg()
                                    .text_color(theme.app_rss)
                                    .child(spinner_glyph(self.spinner_frame)),
                            )
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.text)
                                    .child("Scanning storage & snapshots…"),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(theme.text_muted)
                                    .child("This usually takes a couple of seconds."),
                            ),
                    )
                    .into_any_element();
            }
            StorageStatus::Error(msg) => {
                let err_text = msg.clone();
                return div()
                    .flex()
                    .flex_1()
                    .items_center()
                    .justify_center()
                    .p_6()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .items_center()
                            .gap_3()
                            .max_w(px(560.0))
                            .p_5()
                            .rounded(px(6.0))
                            .bg(theme.surface)
                            .border_1()
                            .border_color(theme.red)
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.red)
                                    .child("Couldn't scan storage"),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(theme.text)
                                    .child(err_text),
                            )
                            .child(
                                div()
                                    .id("storage-retry")
                                    .px_3()
                                    .py(px(5.0))
                                    .rounded(px(4.0))
                                    .cursor_pointer()
                                    .bg(theme.toolbar)
                                    .border_1()
                                    .border_color(theme.border)
                                    .hover(|s| s.bg(theme.surface_hover))
                                    .text_sm()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.text)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.storage.send(StorageCmd::ForceRebuild);
                                        cx.notify();
                                    }))
                                    .child("Retry"),
                            ),
                    )
                    .into_any_element();
            }
            StorageStatus::Ready => {}
        }

        let body = match self.storage_sub_view {
            StorageSubView::Explorer => self.render_explorer_view(snap, theme, cx),
            StorageSubView::Ghosts => self.render_ghosts_view(snap, theme, cx),
            StorageSubView::Snapshots => self.render_snapshots_view(snap, theme, cx),
        };

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .overflow_hidden()
            .child(self.render_disk_header(snap, theme))
            .child(body)
            .into_any_element()
    }

    // -----------------------------------------------------------------------
    // Persistent Top Disk & Logical Allocation Strip
    // -----------------------------------------------------------------------

    fn render_disk_header(&self, snap: &StorageSnapshot, theme: Theme) -> AnyElement {
        let h = &snap.health;
        let s = snap.summary.as_ref();
        let meta_phys = h.metadata_used.saturating_mul(h.metadata_ratio.max(1));
        let unsnap = s.map_or(0, |d| d.unsnapshotted_bytes);
        let live_only = s.map_or(0, |d| d.live_only_bytes);
        let shared = s.map_or(0, |d| d.shared_live_snap_bytes);
        let ghosts = s.map_or(0, |d| d.ghost_bytes);
        let free = h.statfs_avail;
        let denom = (unsnap + live_only + shared + ghosts + meta_phys + free).max(1) as f32;

        let seg = |bytes: u64, color: Hsla| {
            let frac = (bytes as f32 / denom).clamp(0.0, 1.0);
            div().h_full().w(gpui::relative(frac)).bg(color)
        };

        let legend_dot = |label: &str, bytes: u64, color: Rgba| {
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .text_xs()
                .child(div().size(px(7.0)).rounded_full().bg(color))
                .child(div().text_color(theme.text_muted).child(label.to_string()))
                .child(
                    div()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.text)
                        .child(fmt_bytes(bytes)),
                )
        };

        let used_bytes = unsnap + live_only + shared + ghosts + meta_phys;
        let total_bytes = h.device_size.max(used_bytes + free);

        let low_unalloc = h.device_unallocated < 24 * 1024 * 1024 * 1024;
        let crit_unalloc = h.device_unallocated < 2 * 1024 * 1024 * 1024;
        let health_color = if crit_unalloc {
            theme.red
        } else if low_unalloc {
            theme.amber
        } else {
            theme.green
        };

        let xcheck_pct = if h.data_used > 0 {
            100.0 * snap.indexed_data_bytes as f64 / h.data_used as f64
        } else {
            100.0
        };
        let health_tip = format!(
            "Device: {} allocated / {} total ({} unallocated)\nData logical: {} / {} · Metadata (×{}): {} / {}\nIndexed: {} ({:.2}% of kernel Data used) · {} extents · {} subvols\nCold build: {:.2} s · Live sync: {:.1} ms (every {} s)",
            fmt_bytes(h.device_allocated),
            fmt_bytes(h.device_size),
            fmt_bytes(h.device_unallocated),
            fmt_bytes(h.data_used),
            fmt_bytes(h.data_total),
            h.metadata_ratio,
            fmt_bytes(meta_phys),
            fmt_bytes(h.metadata_total.saturating_mul(h.metadata_ratio.max(1))),
            fmt_bytes(snap.indexed_data_bytes),
            xcheck_pct,
            snap.unique_extents,
            snap.active_subvols,
            snap.build_time_ms / 1000.0,
            snap.last_sync_ms,
            snap.sync_interval_ms / 1000,
        );

        let health_el = if low_unalloc || crit_unalloc {
            div()
                .id("btrfs-health-pill")
                .flex()
                .items_center()
                .gap(px(5.0))
                .flex_shrink_0()
                .px_2()
                .py(px(2.0))
                .rounded(px(RADIUS_SM))
                .bg(Theme::with_alpha(health_color, 0.10))
                .border_1()
                .border_color(Theme::with_alpha(health_color, 0.35))
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(health_color)
                .tooltip(text_tooltip(health_tip, theme))
                .child(div().size(px(6.0)).rounded_full().bg(health_color))
                .child(format!("Unallocated: {}", fmt_bytes(h.device_unallocated)))
        } else {
            div()
                .id("btrfs-health-pill")
                .flex()
                .items_center()
                .gap(px(5.0))
                .flex_shrink_0()
                .text_xs()
                .text_color(theme.text_muted)
                .tooltip(text_tooltip(health_tip, theme))
                .child(div().size(px(6.0)).rounded_full().bg(health_color))
                .child(format!("{} unallocated", fmt_bytes(h.device_unallocated)))
        };

        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .px(px(PAD_X))
            .py(px(12.0))
            .flex_shrink_0()
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.text)
                                    .child(fmt_bytes(used_bytes)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(format!(
                                        "used of {} · {} available",
                                        fmt_bytes(total_bytes),
                                        fmt_bytes(free)
                                    )),
                            ),
                    )
                    .child(health_el),
            )
            .child(
                div()
                    .flex()
                    .gap(px(1.5))
                    .h(px(10.0))
                    .w_full()
                    .rounded_full()
                    .overflow_hidden()
                    .bg(Theme::with_alpha(theme.text, 0.06))
                    .when(unsnap > 0, |el| el.child(seg(unsnap, theme.cache.into())))
                    .when(live_only > 0, |el| el.child(seg(live_only, theme.app_rss.into())))
                    .when(shared > 0, |el| el.child(seg(shared, theme.gtt.into())))
                    .when(ghosts > 0, |el| el.child(seg(ghosts, theme.amber.into())))
                    .when(meta_phys > 0, |el| {
                        el.child(seg(meta_phys, Theme::with_alpha(theme.text_muted, 0.55)))
                    })
                    .when(free > 0, |el| {
                        el.child(seg(free, Theme::with_alpha(theme.green, 0.30)))
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap_x_4()
                    .gap_y_1()
                    .child(legend_dot("Unsnapshotted", unsnap, theme.cache))
                    .child(legend_dot("Live-only", live_only, theme.app_rss))
                    .child(legend_dot("Shared", shared, theme.gtt))
                    .child(legend_dot("Ghosts", ghosts, theme.amber))
                    .child(legend_dot("Metadata", meta_phys, theme.text_muted))
                    .child(legend_dot("Free", free, theme.green)),
            )
            .into_any_element()
    }

    // -----------------------------------------------------------------------
    // Sub-View 1: Unified Explorer + Right-hand Inspector
    // -----------------------------------------------------------------------

    fn render_explorer_view(
        &self,
        snap: &StorageSnapshot,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let cur_path = snap.explore_path.as_deref();
        let crumbs = build_breadcrumbs(cur_path);

        let filter_q = self.filter.trim().to_lowercase();
        let rows: Vec<&ExploreRow> = snap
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
                    .collect()
            })
            .unwrap_or_default();

        let max_row_bytes = rows.iter().map(|r| r.space.total_bytes).max().unwrap_or(1).max(1);
        let parent_path = parent_of_path(cur_path);

        let breadcrumb_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .h(px(SUBBAR_H))
            .flex_shrink_0()
            .px(px(PAD_X))
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.grid)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .min_w_0()
                    .overflow_hidden()
                    .child(
                        div()
                            .id("explorer-up")
                            .px_2()
                            .py(px(3.0))
                            .rounded(px(RADIUS_SM))
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .bg(theme.canvas)
                            .border_1()
                            .border_color(theme.border)
                            .text_color(if cur_path.is_some() {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .when(cur_path.is_some(), |el| {
                                let p = parent_path.clone();
                                el.cursor_pointer()
                                    .hover(|s| s.bg(theme.surface_hover))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.storage_confirm_trash = None;
                                        this.storage.send(StorageCmd::Explore(p.clone()));
                                        cx.notify();
                                    }))
                            })
                            .child("↑ Up"),
                    )
                    .children(crumbs.into_iter().enumerate().map(|(i, (label, target))| {
                        let is_last = target.as_deref() == cur_path;
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .when(i > 0, |el| {
                                el.child(div().text_xs().text_color(theme.text_muted).child("›"))
                            })
                            .child(
                                div()
                                    .id(SharedString::from(format!("crumb-{i}")))
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(RADIUS_SM))
                                    .text_xs()
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.surface_hover))
                                    .font_weight(if is_last {
                                        FontWeight::SEMIBOLD
                                    } else {
                                        FontWeight::NORMAL
                                    })
                                    .text_color(if is_last {
                                        theme.text
                                    } else {
                                        theme.text_muted
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.storage_confirm_trash = None;
                                        this.storage.send(StorageCmd::Explore(target.clone()));
                                        cx.notify();
                                    }))
                                    .child(label),
                            )
                    })),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .flex_shrink_0()
                    .when(snap.explore_loading, |el| {
                        el.child(render_spinner_pill(
                            "Loading…".to_string(),
                            self.spinner_frame,
                            theme.app_rss,
                        ))
                    })
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(format!("{} items", rows.len())),
                    )
                    .child(
                        div()
                            .id("toggle-inline-ghosts")
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .px_2()
                            .py(px(3.0))
                            .rounded(px(RADIUS_SM))
                            .cursor_pointer()
                            .bg(theme.canvas)
                            .border_1()
                            .border_color(theme.border)
                            .hover(|s| s.bg(theme.surface_hover))
                            .text_xs()
                            .text_color(if self.storage_show_ghosts {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.storage_show_ghosts = !this.storage_show_ghosts;
                                cx.notify();
                            }))
                            .child(div().size(px(6.0)).rounded_full().bg(
                                if self.storage_show_ghosts {
                                    theme.amber.into()
                                } else {
                                    Theme::with_alpha(theme.text_muted, 0.35)
                                },
                            ))
                            .child("Show ghosts"),
                    ),
            );

        let col_hdr = div()
            .flex()
            .items_center()
            .h(px(COL_HDR_H))
            .flex_shrink_0()
            .px(px(PAD_X))
            .bg(theme.canvas)
            .border_b_1()
            .border_color(theme.border)
            .text_size(px(11.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(theme.text_muted)
            .child(div().flex_1().min_w_0().child("Path"))
            .child(div().w(px(120.0)).flex_shrink_0().pr_3().child("Composition"))
            .child(div().w(px(80.0)).flex_shrink_0().flex().justify_end().child("Total"))
            .child(
                div()
                    .w(px(84.0))
                    .flex_shrink_0()
                    .flex()
                    .justify_end()
                    .child("If Scrubbed"),
            )
            .child(
                div()
                    .w(px(96.0))
                    .flex_shrink_0()
                    .flex()
                    .justify_end()
                    .child("If rm Live"),
            )
            .child(div().w(px(34.0)).flex_shrink_0());

        let selected_path = snap.selected_path.as_deref();
        let rendered_rows: Vec<AnyElement> = rows
            .into_iter()
            .take(300)
            .enumerate()
            .map(|(i, row)| {
                let is_sel = selected_path == Some(row.full_path.as_str());
                let path_sel = row.full_path.clone();
                let path_open = row.full_path.clone();
                let is_dir = row.is_dir;

                // Quiet inline metadata instead of rainbow pill spam; reserve tinted pill for Ghosts.
                let mut meta_parts: Vec<String> = Vec::new();
                if !row.is_ghost {
                    if row.is_unsnapshotted_subvol {
                        meta_parts.push("no snapshots".to_string());
                    } else if row.snapshot_count > 0 {
                        meta_parts.push(format!("{} snaps", row.snapshot_count));
                    }
                    if row.space.shared_elsewhere_bytes > 0 {
                        meta_parts.push("shared".to_string());
                    }
                }
                let meta_text = (!meta_parts.is_empty()).then(|| meta_parts.join(" · "));

                let rm_live_pinned =
                    row.space.total_bytes > 0 && row.space.reclaim_live_bytes == 0 && !row.is_ghost;
                let rm_live_label = if row.is_ghost {
                    "—".to_string()
                } else if rm_live_pinned {
                    "pinned".to_string()
                } else {
                    fmt_bytes(row.space.reclaim_live_bytes)
                };

                div()
                    .id(SharedString::from(format!("exp-row-{i}")))
                    .flex()
                    .items_center()
                    .h(px(ROW_H))
                    .flex_shrink_0()
                    .px(px(PAD_X))
                    .border_b_1()
                    .border_color(theme.grid)
                    .cursor_pointer()
                    .bg(if is_sel {
                        theme.sidebar_selected
                    } else {
                        theme.surface
                    })
                    .hover(|s| {
                        if is_sel {
                            s.bg(theme.sidebar_selected)
                        } else {
                            s.bg(theme.surface_hover)
                        }
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                            this.storage_confirm_trash = None;
                            if ev.click_count >= 2 && is_dir {
                                this.storage.send(StorageCmd::Explore(Some(path_open.clone())));
                            } else {
                                this.storage.send(StorageCmd::Inspect(path_sel.clone()));
                            }
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .flex_1()
                            .min_w_0()
                            .pr_3()
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .text_sm()
                                    .font_weight(if is_dir {
                                        FontWeight::MEDIUM
                                    } else {
                                        FontWeight::NORMAL
                                    })
                                    .text_color(if row.is_ghost {
                                        theme.amber
                                    } else {
                                        theme.text
                                    })
                                    .child(if is_dir && !row.name.ends_with('/') {
                                        format!("{}/", row.name)
                                    } else {
                                        row.name.clone()
                                    }),
                            )
                            .when(row.is_ghost, |el| {
                                el.child(render_badge(
                                    format!("Ghost · {} snaps", row.snapshot_count),
                                    theme.amber,
                                ))
                            })
                            .when_some(meta_text, |el, txt| {
                                el.child(
                                    div()
                                        .flex_shrink_0()
                                        .text_size(px(11.0))
                                        .text_color(theme.text_muted)
                                        .child(txt),
                                )
                            }),
                    )
                    .child(
                        div()
                            .w(px(120.0))
                            .flex_shrink_0()
                            .pr_3()
                            .child(render_composition_bar(&row.space, max_row_bytes, theme)),
                    )
                    .child(
                        div()
                            .w(px(80.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.text)
                            .child(fmt_bytes(row.space.total_bytes)),
                    )
                    .child(
                        div()
                            .w(px(84.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(if row.space.reclaim_scrub_bytes > 0 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(fmt_bytes(row.space.reclaim_scrub_bytes)),
                    )
                    .child(
                        div()
                            .w(px(96.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(if rm_live_pinned {
                                theme.amber
                            } else if row.space.reclaim_live_bytes > 0 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(rm_live_label),
                    )
                    .child(if is_dir {
                        let p_btn = row.full_path.clone();
                        div()
                            .w(px(34.0))
                            .h_full()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .justify_end()
                            .child(
                                div()
                                    .id(SharedString::from(format!("exp-open-{i}")))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .w(px(26.0))
                                    .h(px(24.0))
                                    .rounded(px(RADIUS_SM))
                                    .cursor_pointer()
                                    .text_sm()
                                    .text_color(theme.text_muted)
                                    .hover(|s| {
                                        s.bg(Theme::with_alpha(theme.text, 0.08))
                                            .text_color(theme.text)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.storage_confirm_trash = None;
                                            this.storage
                                                .send(StorageCmd::Explore(Some(p_btn.clone())));
                                            cx.notify();
                                        }),
                                    )
                                    .child("›"),
                            )
                            .into_any_element()
                    } else {
                        div().w(px(34.0)).flex_shrink_0().into_any_element()
                    })
                    .into_any_element()
            })
            .collect();

        let left_pane = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .bg(theme.surface)
            .border_r_1()
            .border_color(theme.border)
            .child(breadcrumb_bar)
            .child(col_hdr)
            .when_some(snap.explore_error.clone(), |el, err| {
                el.child(
                    div()
                        .p_3()
                        .text_xs()
                        .text_color(theme.red)
                        .child(err),
                )
            })
            .child(
                div()
                    .id("storage-explorer-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(rendered_rows),
            );

        div()
            .flex()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .child(left_pane)
            .child(self.render_inspector_pane(snap, theme, false, cx))
            .into_any_element()
    }

    // -----------------------------------------------------------------------
    // Sub-View 2: Ghosts Hit-List + Inspector
    // -----------------------------------------------------------------------

    fn render_ghosts_view(
        &self,
        snap: &StorageSnapshot,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let filter_q = self.filter.trim().to_lowercase();
        let ghosts: Vec<&GhostItem> = snap
            .ghosts
            .iter()
            .filter(|g| {
                filter_q.is_empty()
                    || g.path.to_lowercase().contains(&filter_q)
                    || g.family_name.to_lowercase().contains(&filter_q)
            })
            .collect();

        let total_reclaim: u64 = ghosts.iter().map(|g| g.reclaim_bytes).sum();
        let cur_cfg = snap.ghost_config_filter.as_deref();

        let chip = |id: String, label: String, active: bool, target: Option<String>, cx: &mut Context<Self>| {
            div()
                .id(SharedString::from(id))
                .px(px(10.0))
                .py(px(2.0))
                .rounded(px(RADIUS_SM))
                .cursor_pointer()
                .bg(if active {
                    Hsla::from(theme.surface)
                } else {
                    gpui::transparent_black()
                })
                .border_1()
                .border_color(if active {
                    Hsla::from(theme.border)
                } else {
                    gpui::transparent_black()
                })
                .text_xs()
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(if active { theme.text } else { theme.text_muted })
                .hover(|s| s.text_color(theme.text))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.storage.send(StorageCmd::SetGhostFilter(target.clone()));
                    cx.notify();
                }))
                .child(label)
        };

        let mut filter_chips = vec![chip(
            "ghost-cfg-all".to_string(),
            "All".to_string(),
            cur_cfg.is_none(),
            None,
            cx,
        )];
        for cfg in &snap.snapshot_configs {
            filter_chips.push(chip(
                format!("ghost-cfg-{cfg}"),
                cfg.clone(),
                cur_cfg == Some(cfg.as_str()),
                Some(cfg.clone()),
                cx,
            ));
        }

        let selected_ghosts: Vec<&GhostItem> = ghosts
            .iter()
            .copied()
            .filter(|g| self.selected_ghost_paths.contains(&g.path))
            .collect();
        let selected_count = selected_ghosts.len();
        let selected_reclaim: u64 = selected_ghosts.iter().map(|g| g.reclaim_bytes).sum();
        let selected_paths_for_scrub: Vec<String> =
            selected_ghosts.iter().map(|g| g.path.clone()).collect();
        let all_visible_paths: Vec<String> = ghosts.iter().map(|g| g.path.clone()).collect();
        let all_checked = !ghosts.is_empty() && selected_count == ghosts.len();

        let bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .h(px(SUBBAR_H))
            .flex_shrink_0()
            .px(px(PAD_X))
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.grid)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(2.0))
                    .p(px(2.0))
                    .rounded(px(RADIUS_MD))
                    .bg(Theme::with_alpha(theme.text, 0.05))
                    .children(filter_chips),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .when(snap.ghosts_loading, |el| {
                        el.child(render_spinner_pill(
                            "Updating…".to_string(),
                            self.spinner_frame,
                            theme.amber,
                        ))
                    })
                    .when(selected_count > 0, |el| {
                        let paths = selected_paths_for_scrub.clone();
                        el.child(
                            div()
                                .id("btn-ghost-scrub-selected")
                                .px(px(10.0))
                                .py(px(4.0))
                                .rounded(px(RADIUS_MD))
                                .cursor_pointer()
                                .bg(theme.amber)
                                .hover(|s| s.bg(Theme::with_alpha(theme.amber, 0.88)))
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.surface)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.selected_ghost_paths.clear();
                                    this.storage.send(StorageCmd::RunPrivileged(
                                        PrivilegedAction::ScrubSnapshotsOnly {
                                            paths: paths.clone(),
                                        },
                                    ));
                                    cx.notify();
                                }))
                                .child(if selected_reclaim > 0 {
                                    format!(
                                        "Scrub {selected_count} Selected (+{})",
                                        fmt_bytes(selected_reclaim)
                                    )
                                } else {
                                    format!("Scrub {selected_count} Selected")
                                }),
                        )
                        .child(
                            div()
                                .id("btn-ghost-clear-sel")
                                .px_2()
                                .py(px(4.0))
                                .rounded(px(RADIUS_MD))
                                .cursor_pointer()
                                .bg(theme.canvas)
                                .border_1()
                                .border_color(theme.border)
                                .hover(|s| s.bg(theme.surface_hover))
                                .text_xs()
                                .text_color(theme.text_muted)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.selected_ghost_paths.clear();
                                    cx.notify();
                                }))
                                .child("Clear"),
                        )
                    })
                    .when(selected_count == 0, |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(theme.text_muted)
                                .child(format!(
                                    "{} ghosts · {} reclaimable",
                                    ghosts.len(),
                                    fmt_bytes(total_reclaim)
                                )),
                        )
                    }),
            );

        let col_hdr = div()
            .flex()
            .items_center()
            .h(px(COL_HDR_H))
            .flex_shrink_0()
            .px(px(PAD_X))
            .bg(theme.canvas)
            .border_b_1()
            .border_color(theme.border)
            .text_size(px(11.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(theme.text_muted)
            .child(
                div()
                    .id("ghost-hdr-check-all")
                    .w(px(28.0))
                    .flex_shrink_0()
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if all_checked {
                            this.selected_ghost_paths.clear();
                        } else {
                            this.selected_ghost_paths = all_visible_paths.clone();
                        }
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(14.0))
                            .rounded(px(RADIUS_SM))
                            .border_1()
                            .border_color(if all_checked {
                                theme.amber
                            } else {
                                theme.border
                            })
                            .bg(if all_checked {
                                theme.amber
                            } else {
                                theme.surface
                            })
                            .text_xs()
                            .text_color(theme.surface)
                            .child(if all_checked { "✓" } else { "" }),
                    ),
            )
            .child(div().flex_1().min_w_0().child("Deleted Path"))
            .child(div().w(px(84.0)).flex_shrink_0().flex().justify_end().child("Reclaim"))
            .child(div().w(px(84.0)).flex_shrink_0().flex().justify_end().child("Total Ghost"))
            .child(div().w(px(54.0)).flex_shrink_0().flex().justify_end().child("Snaps"))
            .child(div().w(px(96.0)).flex_shrink_0().flex().justify_end().child("Span"));

        let selected_path = snap.selected_path.as_deref();
        let rows_el: Vec<AnyElement> = ghosts
            .into_iter()
            .enumerate()
            .map(|(i, g)| {
                let is_sel = selected_path == Some(g.path.as_str());
                let is_checked = self.selected_ghost_paths.contains(&g.path);
                let p_sel = g.path.clone();
                let p_check = g.path.clone();
                let span = match (g.oldest_snap_num, g.newest_snap_num) {
                    (Some(a), Some(b)) if a == b => format!("#{a}"),
                    (Some(a), Some(b)) => format!("#{a}..#{b}"),
                    _ => "—".to_string(),
                };
                let label = if g.is_dir && !g.path.ends_with('/') {
                    format!("{}/", g.path)
                } else {
                    g.path.clone()
                };

                div()
                    .id(SharedString::from(format!("ghost-row-{i}")))
                    .flex()
                    .items_center()
                    .h(px(ROW_H))
                    .flex_shrink_0()
                    .px(px(PAD_X))
                    .border_b_1()
                    .border_color(theme.grid)
                    .cursor_pointer()
                    .bg(if is_sel {
                        theme.sidebar_selected.into()
                    } else if is_checked {
                        Theme::with_alpha(theme.amber, 0.08)
                    } else {
                        theme.surface.into()
                    })
                    .hover(|s| {
                        if is_sel {
                            s.bg(theme.sidebar_selected)
                        } else {
                            s.bg(theme.surface_hover)
                        }
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.storage_confirm_trash = None;
                        this.storage.send(StorageCmd::Inspect(p_sel.clone()));
                        cx.notify();
                    }))
                    .child(
                        div()
                            .id(SharedString::from(format!("ghost-chk-{i}")))
                            .flex()
                            .items_center()
                            .w(px(28.0))
                            .h_full()
                            .flex_shrink_0()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if let Some(pos) = this
                                        .selected_ghost_paths
                                        .iter()
                                        .position(|p| p == &p_check)
                                    {
                                        this.selected_ghost_paths.remove(pos);
                                    } else {
                                        this.selected_ghost_paths.push(p_check.clone());
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(14.0))
                                    .rounded(px(RADIUS_SM))
                                    .border_1()
                                    .border_color(if is_checked {
                                        theme.amber
                                    } else {
                                        theme.border
                                    })
                                    .bg(if is_checked {
                                        theme.amber
                                    } else {
                                        theme.surface
                                    })
                                    .text_xs()
                                    .text_color(theme.surface)
                                    .child(if is_checked { "✓" } else { "" }),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .pr_3()
                            .child(
                                div()
                                    .w_full()
                                    .truncate()
                                    .text_sm()
                                    .text_color(theme.text)
                                    .child(label),
                            ),
                    )
                    .child(
                        div()
                            .w(px(84.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if g.reclaim_bytes > 0 {
                                theme.amber
                            } else {
                                theme.text_muted
                            })
                            .child(fmt_bytes(g.reclaim_bytes)),
                    )
                    .child(
                        div()
                            .w(px(84.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(fmt_bytes(g.total_ghost_bytes)),
                    )
                    .child(
                        div()
                            .w(px(54.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(format!("{}", g.snapshot_count)),
                    )
                    .child(
                        div()
                            .w(px(96.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(span),
                    )
                    .into_any_element()
            })
            .collect();

        let left_pane = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .bg(theme.surface)
            .border_r_1()
            .border_color(theme.border)
            .child(bar)
            .child(col_hdr)
            .child(
                div()
                    .id("storage-ghosts-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(rows_el),
            );

        div()
            .flex()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .child(left_pane)
            .child(self.render_inspector_pane(snap, theme, true, cx))
            .into_any_element()
    }

    // -----------------------------------------------------------------------
    // Right-hand Inspector Pane (Explorer + Ghosts)
    // -----------------------------------------------------------------------

    fn render_inspector_pane(
        &self,
        snap: &StorageSnapshot,
        theme: Theme,
        from_ghosts: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(view) = &snap.inspect_view else {
            if snap.inspect_loading {
                let target = snap
                    .selected_path
                    .as_deref()
                    .unwrap_or("selection")
                    .to_string();
                return div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap_2()
                    .w(px(INSPECTOR_W))
                    .flex_shrink_0()
                    .p_4()
                    .bg(theme.canvas)
                    .child(render_spinner_pill(
                        "Analyzing disk usage…".to_string(),
                        self.spinner_frame,
                        theme.app_rss,
                    ))
                    .child(
                        div()
                            .max_w(px(320.0))
                            .truncate()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(target),
                    )
                    .into_any_element();
            }
            if let Some(err) = &snap.inspect_error {
                return div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap_1()
                    .w(px(INSPECTOR_W))
                    .flex_shrink_0()
                    .p_4()
                    .bg(theme.canvas)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.red)
                            .child("Could not inspect path"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(err.clone()),
                    )
                    .into_any_element();
            }
            return div()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_2()
                .w(px(INSPECTOR_W))
                .flex_shrink_0()
                .p_4()
                .bg(theme.canvas)
                .when(snap.action_busy, |el| {
                    let msg = snap
                        .action_status_msg
                        .clone()
                        .unwrap_or_else(|| "Scrubbing snapshots…".to_string());
                    el.child(render_spinner_pill(msg, self.spinner_frame, theme.amber))
                })
                .when_some(snap.action_feedback.clone(), |el, fb| {
                    el.child(div().w_full().child(render_action_feedback(fb, theme, cx)))
                })
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.text_muted)
                        .child("Click any row to inspect"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child(if from_ghosts {
                            "Check multiple rows to scrub them in one prompt"
                        } else {
                            "Double-click folders or click ▸ to drill down"
                        }),
                )
                .into_any_element();
        };

        let (status_label, status_color) = if view.is_unsnapshotted_subvol {
            if view.snapshot_count > 0 {
                (
                    format!("Unsnapshotted subvol · {} older snaps", view.snapshot_count),
                    theme.cache,
                )
            } else {
                ("Not in snapshots".to_string(), theme.cache)
            }
        } else if view.is_ghost {
            (
                format!("Deleted from live · {} snaps", view.snapshot_count),
                theme.amber,
            )
        } else if view.snapshot_count > 0 {
            (format!("Live · {} snaps", view.snapshot_count), theme.gtt)
        } else {
            ("Live only".to_string(), theme.app_rss)
        };

        let stat_row = |label: &str, bytes: u64, color: Rgba| {
            div()
                .flex()
                .items_center()
                .justify_between()
                .py(px(2.5))
                .text_xs()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(div().size(px(7.0)).rounded_full().bg(color))
                        .child(div().text_color(theme.text_muted).child(label.to_string())),
                )
                .child(
                    div()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(if bytes > 0 {
                            theme.text
                        } else {
                            theme.text_muted
                        })
                        .child(fmt_bytes(bytes)),
                )
        };

        let breakdown_items: Vec<(&str, u64, Rgba)> = [
            ("Unsnapshotted", view.space.unsnapshotted_bytes, theme.cache),
            ("Live-only", view.space.live_only_bytes, theme.app_rss),
            ("Shared (Live + Snaps)", view.space.shared_snap_bytes, theme.gtt),
            ("Ghosts inside", view.space.ghost_bytes, theme.amber),
            (
                "Shared with other files",
                view.space.shared_elsewhere_bytes,
                theme.text_muted,
            ),
        ]
        .into_iter()
        .filter(|&(_, b, _)| b > 0)
        .collect();

        let home = std::env::var("HOME").unwrap_or_default();
        let can_trash = !view.is_ghost
            && !home.is_empty()
            && view.path.starts_with(&format!("{home}/"))
            && view.space.reclaim_live_bytes > 0;
        let can_scrub_snapshots_only = !view.is_ghost && view.snapshot_count > 0;
        let can_scrub_ghost = view.is_ghost;
        let confirming_trash = self.storage_confirm_trash.as_deref() == Some(view.path.as_str());

        let path_for_preview = view.path.clone();
        let path_for_scrub_snaps = view.path.clone();
        let path_for_scrub_all = view.path.clone();
        let path_for_trash = view.path.clone();
        let path_for_open = parent_of_path(Some(&view.path));
        let is_dir_open = view.is_dir;
        let self_path_open = view.path.clone();

        div()
            .id("storage-inspector-scroll")
            .flex()
            .flex_col()
            .gap(px(14.0))
            .w(px(INSPECTOR_W))
            .flex_shrink_0()
            .h_full()
            .px(px(PAD_X))
            .py(px(14.0))
            .bg(theme.canvas)
            .overflow_y_scroll()
            .when(snap.inspect_loading, |el| {
                let target = snap
                    .selected_path
                    .as_deref()
                    .unwrap_or("selection")
                    .to_string();
                el.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .px_2()
                        .py(px(5.0))
                        .rounded(px(RADIUS_MD))
                        .bg(Theme::with_alpha(theme.app_rss, 0.08))
                        .border_1()
                        .border_color(Theme::with_alpha(theme.app_rss, 0.30))
                        .text_xs()
                        .text_color(theme.app_rss)
                        .child(format!("{} Loading", spinner_glyph(self.spinner_frame)))
                        .child(div().flex_1().min_w_0().truncate().child(target)),
                )
            })
            // Header: path + single quiet metadata line (no badge pile)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.text)
                            .child(view.path.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(div().size(px(7.0)).rounded_full().bg(status_color))
                            .child(status_label)
                            .when(view.family_name != view.path, |el| {
                                el.child(format!("· {}", view.family_name))
                            }),
                    ),
            )
            // Flat 2-column reclaim metric strip (hairline divided, zero nested cards)
            .child(
                div()
                    .flex()
                    .py(px(10.0))
                    .border_t_1()
                    .border_b_1()
                    .border_color(theme.grid)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .gap(px(2.0))
                            .pr_3()
                            .border_r_1()
                            .border_color(theme.grid)
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.text_muted)
                                    .child("IF SCRUBBED"),
                            )
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(if view.space.reclaim_scrub_bytes > 0 {
                                        theme.green
                                    } else {
                                        theme.text_muted
                                    })
                                    .child(fmt_bytes(view.space.reclaim_scrub_bytes)),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .gap(px(2.0))
                            .pl_3()
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.text_muted)
                                    .child("IF RM LIVE"),
                            )
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(if view.space.reclaim_live_bytes > 0 {
                                        theme.text
                                    } else if view.space.total_bytes > 0 && !view.is_ghost {
                                        theme.amber
                                    } else {
                                        theme.text_muted
                                    })
                                    .child(if view.is_ghost {
                                        "Deleted".to_string()
                                    } else if view.space.total_bytes > 0
                                        && view.space.reclaim_live_bytes == 0
                                    {
                                        "0 B (pinned)".to_string()
                                    } else {
                                        fmt_bytes(view.space.reclaim_live_bytes)
                                    }),
                            ),
                    ),
            )
            // Flat Space Breakdown section
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(section_header(
                        "SPACE BREAKDOWN",
                        Some(fmt_bytes(view.space.total_bytes)),
                        theme,
                    ))
                    .child(render_composition_bar(
                        &view.space,
                        view.space.total_bytes.max(1),
                        theme,
                    ))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .when(breakdown_items.is_empty(), |el| {
                                el.child(stat_row("Total data", 0, theme.text_muted))
                            })
                            .children(
                                breakdown_items
                                    .into_iter()
                                    .map(|(lbl, b, c)| stat_row(lbl, b, c)),
                            ),
                    ),
            )
            // Snapshot Lifespan Strip (flat section)
            .when(!view.lifespan.is_empty(), |el| {
                el.child(render_lifespan_strip(&view.lifespan, theme))
            })
            // External refs (flat section — capped at 5 so actions stay above the fold)
            .when(!view.external_refs.is_empty(), |el| {
                let total_refs = view.external_refs.len();
                let extra_refs = total_refs.saturating_sub(5);
                el.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .pt(px(12.0))
                        .border_t_1()
                        .border_color(theme.grid)
                        .child(section_header(
                            "REFERENCED ELSEWHERE",
                            (extra_refs > 0).then(|| format!("+{extra_refs} more")),
                            theme,
                        ))
                        .children(view.external_refs.iter().take(5).map(|er| {
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .py(px(1.5))
                                .text_xs()
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .pr_1()
                                        .child(
                                            div()
                                                .w_full()
                                                .truncate()
                                                .text_color(theme.text_muted)
                                                .child(er.path.clone()),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(6.0))
                                        .flex_shrink_0()
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(if er.is_live {
                                                    theme.app_rss
                                                } else {
                                                    theme.text_muted
                                                })
                                                .child(if er.is_live { "live" } else { "snap" }),
                                        )
                                        .child(
                                            div()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(theme.text)
                                                .child(fmt_bytes(er.shared_bytes)),
                                        ),
                                )
                        })),
                )
            })
            // Contextual Actions (flat footer section)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .pt(px(12.0))
                    .border_t_1()
                    .border_color(theme.grid)
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_2()
                            .when(can_scrub_snapshots_only, |el| {
                                let p_snaps = path_for_scrub_snaps.clone();
                                let p_all = path_for_scrub_all.clone();
                                let p_prev = path_for_preview.clone();
                                el.child(
                                    div()
                                        .id("btn-scrub-snaps-only")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(RADIUS_MD))
                                        .cursor_pointer()
                                        .bg(Theme::with_alpha(theme.amber, 0.14))
                                        .border_1()
                                        .border_color(Theme::with_alpha(theme.amber, 0.45))
                                        .hover(|s| s.bg(Theme::with_alpha(theme.amber, 0.22)))
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.amber)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.storage_confirm_trash = None;
                                            this.storage.send(StorageCmd::RunPrivileged(
                                                PrivilegedAction::ScrubSnapshotsOnly {
                                                    paths: vec![p_snaps.clone()],
                                                },
                                            ));
                                            cx.notify();
                                        }))
                                        .child("Scrub Snapshots Only"),
                                )
                                .when(!view.is_unsnapshotted_subvol, |el| {
                                    el.child(
                                        div()
                                            .id("btn-scrub-everywhere")
                                            .px(px(10.0))
                                            .py(px(5.0))
                                            .rounded(px(RADIUS_MD))
                                            .cursor_pointer()
                                            .bg(Theme::with_alpha(theme.red, 0.10))
                                            .border_1()
                                            .border_color(Theme::with_alpha(theme.red, 0.35))
                                            .hover(|s| s.bg(Theme::with_alpha(theme.red, 0.16)))
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.red)
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.storage_confirm_trash = None;
                                                this.storage.send(StorageCmd::RunPrivileged(
                                                    PrivilegedAction::ScrubEverywhere {
                                                        path: p_all.clone(),
                                                    },
                                                ));
                                                cx.notify();
                                            }))
                                            .child("Scrub Snaps + Live"),
                                    )
                                })
                                .child(
                                    div()
                                        .id("btn-preview-scrub")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(RADIUS_MD))
                                        .cursor_pointer()
                                        .bg(theme.surface)
                                        .border_1()
                                        .border_color(theme.border)
                                        .hover(|s| s.bg(theme.surface_hover))
                                        .text_xs()
                                        .text_color(theme.text)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.storage_confirm_trash = None;
                                            this.storage.send(StorageCmd::RunPrivileged(
                                                PrivilegedAction::PreviewScrub {
                                                    path: p_prev.clone(),
                                                    skip_live: true,
                                                },
                                            ));
                                            cx.notify();
                                        }))
                                        .child("Preview…"),
                                )
                            })
                            .when(can_scrub_ghost, |el| {
                                let p_snaps = path_for_scrub_snaps.clone();
                                let p_prev = path_for_preview.clone();
                                el.child(
                                    div()
                                        .id("btn-scrub-ghost")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(RADIUS_MD))
                                        .cursor_pointer()
                                        .bg(Theme::with_alpha(theme.amber, 0.14))
                                        .border_1()
                                        .border_color(Theme::with_alpha(theme.amber, 0.45))
                                        .hover(|s| s.bg(Theme::with_alpha(theme.amber, 0.22)))
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.amber)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.storage_confirm_trash = None;
                                            this.storage.send(StorageCmd::RunPrivileged(
                                                PrivilegedAction::ScrubSnapshotsOnly {
                                                    paths: vec![p_snaps.clone()],
                                                },
                                            ));
                                            cx.notify();
                                        }))
                                        .child("Scrub from Snapshots"),
                                )
                                .child(
                                    div()
                                        .id("btn-preview-scrub-ghost")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(RADIUS_MD))
                                        .cursor_pointer()
                                        .bg(theme.surface)
                                        .border_1()
                                        .border_color(theme.border)
                                        .hover(|s| s.bg(theme.surface_hover))
                                        .text_xs()
                                        .text_color(theme.text)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.storage_confirm_trash = None;
                                            this.storage.send(StorageCmd::RunPrivileged(
                                                PrivilegedAction::PreviewScrub {
                                                    path: p_prev.clone(),
                                                    skip_live: true,
                                                },
                                            ));
                                            cx.notify();
                                        }))
                                        .child("Preview…"),
                                )
                            })
                            .when(can_trash && !confirming_trash, |el| {
                                let p = path_for_trash.clone();
                                el.child(
                                    div()
                                        .id("btn-trash-ask")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(RADIUS_MD))
                                        .cursor_pointer()
                                        .bg(Theme::with_alpha(theme.red, 0.10))
                                        .border_1()
                                        .border_color(Theme::with_alpha(theme.red, 0.35))
                                        .hover(|s| s.bg(Theme::with_alpha(theme.red, 0.16)))
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.red)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.storage_confirm_trash = Some(p.clone());
                                            cx.notify();
                                        }))
                                        .child("Move to Trash"),
                                )
                            })
                            .when(from_ghosts || is_dir_open, |el| {
                                let dest = if is_dir_open {
                                    Some(self_path_open)
                                } else {
                                    path_for_open
                                };
                                let btn_label = if from_ghosts {
                                    "Open in Explorer"
                                } else {
                                    "Open Folder ›"
                                };
                                el.child(
                                    div()
                                        .id("btn-open-in-explorer")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(RADIUS_MD))
                                        .cursor_pointer()
                                        .bg(theme.surface)
                                        .border_1()
                                        .border_color(theme.border)
                                        .hover(|s| s.bg(theme.surface_hover))
                                        .text_xs()
                                        .text_color(theme.text)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.storage_sub_view = StorageSubView::Explorer;
                                            this.storage
                                                .send(StorageCmd::SetSubView(StorageSubView::Explorer));
                                            this.storage.send(StorageCmd::Explore(dest.clone()));
                                            cx.notify();
                                        }))
                                        .child(btn_label),
                                )
                            }),
                    )
                    .when(confirming_trash, |el| {
                        let p = path_for_trash.clone();
                        el.child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .p_2()
                                .rounded(px(4.0))
                                .bg(Theme::with_alpha(theme.red, 0.08))
                                .border_1()
                                .border_color(Theme::with_alpha(theme.red, 0.45))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.red)
                                        .child("Move live path to Trash?"),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap_1()
                                        .child(
                                            div()
                                                .id("btn-trash-confirm")
                                                .px_2()
                                                .py(px(3.0))
                                                .rounded(px(3.0))
                                                .cursor_pointer()
                                                .bg(theme.red)
                                                .text_xs()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(theme.surface)
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.storage_confirm_trash = None;
                                                    this.storage.send(StorageCmd::TrashLivePath(
                                                        p.clone(),
                                                    ));
                                                    cx.notify();
                                                }))
                                                .child("Confirm"),
                                        )
                                        .child(
                                            div()
                                                .id("btn-trash-cancel")
                                                .px_2()
                                                .py(px(3.0))
                                                .rounded(px(3.0))
                                                .cursor_pointer()
                                                .bg(theme.surface)
                                                .border_1()
                                                .border_color(theme.border)
                                                .text_xs()
                                                .text_color(theme.text)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.storage_confirm_trash = None;
                                                    cx.notify();
                                                }))
                                                .child("Cancel"),
                                        ),
                                ),
                        )
                    })
                    .when(snap.action_busy, |el| {
                        let msg = snap
                            .action_status_msg
                            .clone()
                            .unwrap_or_else(|| "Running command…".to_string());
                        el.child(render_spinner_pill(msg, self.spinner_frame, theme.amber))
                    })
                    .when_some(snap.action_feedback.clone(), |el, fb| {
                        el.child(render_action_feedback(fb, theme, cx))
                    }),
            )
            .into_any_element()
    }

    // -----------------------------------------------------------------------
    // Sub-View 3: Snapshots Cliff Curve & Live What-If Pruner
    // -----------------------------------------------------------------------

    fn render_snapshots_view(
        &self,
        snap: &StorageSnapshot,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let rows = &snap.snap_rows;
        let all_nums: Vec<u64> = rows
            .iter()
            .filter_map(|r| r.snapper.as_ref().map(|m| m.num))
            .collect();

        let cfg_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .h(px(SUBBAR_H))
            .flex_shrink_0()
            .px(px(PAD_X))
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.grid)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(2.0))
                    .p(px(2.0))
                    .rounded(px(RADIUS_MD))
                    .bg(Theme::with_alpha(theme.text, 0.05))
                    .children(snap.snapshot_configs.iter().map(|cfg| {
                        let active = snap.snap_config == *cfg;
                        let c = cfg.clone();
                        div()
                            .id(SharedString::from(format!("snap-cfg-{cfg}")))
                            .px(px(10.0))
                            .py(px(2.0))
                            .rounded(px(RADIUS_SM))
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
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.cliff_hover_idx = None;
                                this.storage.send(StorageCmd::SetSnapConfig(c.clone()));
                                cx.notify();
                            }))
                            .child(cfg.clone())
                    })),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .when(snap.snaps_loading, |el| {
                        el.child(render_spinner_pill(
                            "Updating…".to_string(),
                            self.spinner_frame,
                            theme.app_rss,
                        ))
                    })
                    .child(preset_btn(
                        "preset-25",
                        "Older 25%",
                        all_nums[..(all_nums.len() / 4).max(1).min(all_nums.len())].to_vec(),
                        theme,
                        cx,
                    ))
                    .child(preset_btn(
                        "preset-50",
                        "Older 50%",
                        all_nums[..(all_nums.len() / 2).max(1).min(all_nums.len())].to_vec(),
                        theme,
                        cx,
                    ))
                    .child(preset_btn(
                        "preset-all",
                        "All",
                        all_nums.clone(),
                        theme,
                        cx,
                    ))
                    .child(preset_btn("preset-clear", "Clear", Vec::new(), theme, cx)),
            );

        // Cumulative Reclaim Chart (top)
        let chart_panel = self.render_cliff_chart(rows, &snap.selected_snap_nums, theme, cx);

        // Snapshot Table (bottom-left)
        let col_hdr = div()
            .flex()
            .items_center()
            .h(px(COL_HDR_H))
            .flex_shrink_0()
            .px(px(PAD_X))
            .bg(theme.canvas)
            .border_b_1()
            .border_color(theme.border)
            .text_size(px(11.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(theme.text_muted)
            .child(div().w(px(28.0)).flex_shrink_0().child("✓"))
            .child(div().w(px(58.0)).flex_shrink_0().child("#"))
            .child(div().flex_1().min_w_0().child("Date"))
            .child(div().w(px(74.0)).flex_shrink_0().child("Rule"))
            .child(div().w(px(78.0)).flex_shrink_0().flex().justify_end().child("Exclusive"))
            .child(div().w(px(86.0)).flex_shrink_0().flex().justify_end().child("Cumulative"))
            .child(div().w(px(100.0)).flex_shrink_0().flex().justify_end().child("Delta"));

        let snap_rows_el: Vec<AnyElement> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let num_opt = r.snapper.as_ref().map(|m| m.num);
                let is_checked =
                    num_opt.is_some_and(|n| snap.selected_snap_nums.contains(&n));
                let is_cliff = r.cliff_delta_bytes >= 512 * 1024 * 1024;
                let (num_str, date, cleanup) = match &r.snapper {
                    Some(sm) => (format!("#{}", sm.num), sm.date.clone(), sm.cleanup.clone()),
                    None => (format!("r{}", r.root_id), String::new(), String::new()),
                };

                div()
                    .id(SharedString::from(format!("snap-row-{i}")))
                    .flex()
                    .items_center()
                    .h(px(ROW_H))
                    .flex_shrink_0()
                    .px(px(PAD_X))
                    .border_b_1()
                    .border_color(theme.grid)
                    .cursor_pointer()
                    .bg(if is_checked {
                        Theme::with_alpha(theme.app_rss, 0.08)
                    } else {
                        theme.surface.into()
                    })
                    .hover(|s| s.bg(theme.surface_hover))
                    .when_some(num_opt, |el, num| {
                        el.on_click(cx.listener(move |this, _, _, cx| {
                            this.storage.send(StorageCmd::ToggleSnapSelection(num));
                            cx.notify();
                        }))
                    })
                    .child(
                        div()
                            .w(px(28.0))
                            .flex_shrink_0()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(14.0))
                                    .rounded(px(RADIUS_SM))
                                    .border_1()
                                    .border_color(if is_checked {
                                        theme.app_rss
                                    } else {
                                        theme.border
                                    })
                                    .bg(if is_checked {
                                        theme.app_rss
                                    } else {
                                        theme.surface
                                    })
                                    .text_xs()
                                    .text_color(theme.surface)
                                    .child(if is_checked { "✓" } else { "" }),
                            ),
                    )
                    .child(
                        div()
                            .w(px(58.0))
                            .flex_shrink_0()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.text)
                            .child(num_str),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(date),
                    )
                    .child(
                        div()
                            .w(px(74.0))
                            .flex_shrink_0()
                            .truncate()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(cleanup),
                    )
                    .child(
                        div()
                            .w(px(78.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .text_color(if r.exclusive_bytes > 0 {
                                theme.text
                            } else {
                                theme.text_muted
                            })
                            .child(fmt_bytes(r.exclusive_bytes)),
                    )
                    .child(
                        div()
                            .w(px(86.0))
                            .flex_shrink_0()
                            .flex()
                            .justify_end()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.text)
                            .child(fmt_bytes(r.cumulative_pruned_bytes)),
                    )
                    .child(
                        div()
                            .w(px(100.0))
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(px(5.0))
                            .child(if is_cliff {
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.amber)
                                    .child(div().size(px(6.0)).rounded_full().bg(theme.amber))
                                    .child(format!("+{}", fmt_bytes(r.cliff_delta_bytes)))
                                    .into_any_element()
                            } else if r.cliff_delta_bytes > 0 {
                                div()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child(format!("+{}", fmt_bytes(r.cliff_delta_bytes)))
                                    .into_any_element()
                            } else {
                                div()
                                    .text_xs()
                                    .text_color(theme.text_muted)
                                    .child("—")
                                    .into_any_element()
                            }),
                    )
                    .into_any_element()
            })
            .collect();

        let table_pane = div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .bg(theme.surface)
            .border_r_1()
            .border_color(theme.border)
            .child(col_hdr)
            .child(
                div()
                    .id("storage-snaps-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .children(snap_rows_el),
            );

        // Live What-If Inspector (bottom-right)
        let whatif_pane = self.render_whatif_pane(snap, theme, cx);

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .child(cfg_bar)
            .child(chart_panel)
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .child(table_pane)
                    .child(whatif_pane),
            )
            .into_any_element()
    }

    fn render_cliff_chart(
        &self,
        rows: &[SnapshotRow],
        selected_nums: &[u64],
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let count = rows.len();
        let max_bytes = rows
            .iter()
            .map(|r| r.cumulative_pruned_bytes)
            .max()
            .unwrap_or(0)
            .max(1024 * 1024);
        let values: Vec<f32> = rows
            .iter()
            .map(|r| r.cumulative_pruned_bytes as f32 / max_bytes as f32)
            .collect();
        let is_cliff: Vec<bool> = rows
            .iter()
            .map(|r| r.cliff_delta_bytes >= 512 * 1024 * 1024)
            .collect();
        let is_sel: Vec<bool> = rows
            .iter()
            .map(|r| {
                r.snapper
                    .as_ref()
                    .is_some_and(|m| selected_nums.contains(&m.num))
            })
            .collect();
        let hover_idx = self.cliff_hover_idx.filter(|&i| i < count);

        let tooltip = hover_idx.map(|i| {
            let r = &rows[i];
            let title = r
                .snapper
                .as_ref()
                .map(|m| format!("#{}  {}", m.num, m.date))
                .unwrap_or_else(|| format!("root {}", r.root_id));
            let frac = if count <= 1 {
                0.5
            } else {
                i as f32 / (count - 1) as f32
            };
            let plot_w = f32::from(self.cliff_chart_bounds.get().size.width).max(200.0);
            let card = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .px_2()
                .py(px(4.0))
                .rounded(px(4.0))
                .bg(Theme::with_alpha(theme.surface, 0.96))
                .border_1()
                .border_color(theme.border)
                .text_xs()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.text)
                        .child(title),
                )
                .child(
                    div()
                        .text_color(theme.text_muted)
                        .child(format!("Pruned ≤ #: {}", fmt_bytes(r.cumulative_pruned_bytes))),
                )
                .child(
                    div()
                        .text_color(if r.cliff_delta_bytes >= 512 * 1024 * 1024 {
                            theme.amber
                        } else {
                            theme.text_muted
                        })
                        .child(format!(
                            "Cliff: +{}  (Excl: {})",
                            fmt_bytes(r.cliff_delta_bytes),
                            fmt_bytes(r.exclusive_bytes)
                        )),
                );
            if frac > 0.58 {
                div()
                    .absolute()
                    .top(px(4.0))
                    .right(px(((1.0 - frac) * plot_w + 10.0).max(6.0)))
                    .child(card)
            } else {
                div()
                    .absolute()
                    .top(px(4.0))
                    .left(px((frac * plot_w + 10.0).max(6.0)))
                    .child(card)
            }
        });

        let bounds_prepaint = self.cliff_chart_bounds.clone();
        let bounds_move = self.cliff_chart_bounds.clone();
        let bounds_click = self.cliff_chart_bounds.clone();
        let click_nums: Vec<u64> = rows
            .iter()
            .filter_map(|r| r.snapper.as_ref().map(|m| m.num))
            .collect();

        let plot = canvas(
            move |bounds, _, _| {
                bounds_prepaint.set(bounds);
                bounds
            },
            move |bounds: Bounds<Pixels>, _, window, _| {
                let w = f32::from(bounds.size.width).max(1.0);
                let h = f32::from(bounds.size.height).max(1.0);
                let x0 = f32::from(bounds.origin.x);
                let y0 = f32::from(bounds.origin.y);

                let pad_y = 6.0f32;
                let pad_r = 6.0f32;
                let pw = (w - pad_r).max(1.0);
                let ph = (h - 2.0 * pad_y).max(1.0);
                let y_top = y0 + pad_y;
                let y_bot = y_top + ph;

                for g in 0..=3 {
                    let py = y_top + ph * (g as f32 / 3.0);
                    let mut b = PathBuilder::stroke(px(1.0)).dash_array(&[px(4.0), px(4.0)]);
                    b.move_to(point(px(x0), px(py)));
                    b.line_to(point(px(x0 + pw), px(py)));
                    if let Ok(path) = b.build() {
                        window.paint_path(path, theme.grid);
                    }
                }
                if count < 2 {
                    return;
                }
                let x_at = |i: usize| x0 + (i as f32 / (count - 1) as f32) * pw;
                let y_at = |i: usize| y_top + ph * (1.0 - values[i].clamp(0.0, 1.0));

                let mut fill = PathBuilder::fill();
                let mut stroke = PathBuilder::stroke(px(2.0));
                for i in 0..count {
                    let px_x = x_at(i);
                    let px_y = y_at(i);
                    if i == 0 {
                        fill.move_to(point(px(px_x), px(y_bot)));
                        fill.line_to(point(px(px_x), px(px_y)));
                        stroke.move_to(point(px(px_x), px(px_y)));
                    } else {
                        fill.line_to(point(px(px_x), px(px_y)));
                        stroke.line_to(point(px(px_x), px(px_y)));
                    }
                }
                fill.line_to(point(px(x_at(count - 1)), px(y_bot)));
                fill.close();
                if let Ok(path) = fill.build() {
                    let grad = linear_gradient(
                        180.0,
                        linear_color_stop(Theme::with_alpha(theme.amber, 0.22), 0.0),
                        linear_color_stop(Theme::with_alpha(theme.amber, 0.02), 1.0),
                    );
                    window.paint_path(path, grad);
                }
                if let Ok(path) = stroke.build() {
                    window.paint_path(path, theme.amber);
                }

                // Highlight cliff dots and selected points.
                for i in 0..count {
                    if is_cliff[i] || is_sel[i] || hover_idx == Some(i) {
                        let r = if hover_idx == Some(i) { 4.5 } else { 3.0 };
                        let col = if is_sel[i] { theme.app_rss } else { theme.amber };
                        window.paint_quad(quad(
                            Bounds::new(
                                point(px(x_at(i) - r), px(y_at(i) - r)),
                                size(px(2.0 * r), px(2.0 * r)),
                            ),
                            px(r),
                            col,
                            px(1.5),
                            theme.surface,
                            BorderStyle::Solid,
                        ));
                    }
                }
            },
        )
        .size_full();

        div()
            .flex()
            .flex_col()
            .h(px(148.0))
            .flex_shrink_0()
            .px(px(PAD_X))
            .py(px(12.0))
            .bg(theme.surface)
            .border_b_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pb(px(6.0))
                    .text_xs()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.text)
                            .child("Cumulative space reclaimed"),
                    )
                    .child(
                        div()
                            .text_color(theme.text_muted)
                            .child("Click chart to select older snapshots"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(80.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .justify_between()
                            .w(px(58.0))
                            .pr_2()
                            .flex_shrink_0()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(div().flex().justify_end().child(fmt_bytes(max_bytes)))
                            .child(div().flex().justify_end().child(fmt_bytes(max_bytes / 2)))
                            .child(div().flex().justify_end().child("0 B")),
                    )
                    .child(
                        div()
                            .id("cliff-chart-area")
                            .relative()
                            .flex_1()
                            .h_full()
                            .cursor_pointer()
                            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                                if count < 2 {
                                    return;
                                }
                                let b = bounds_move.get();
                                let w = f32::from(b.size.width);
                                if w > 1.0 {
                                    let frac = ((f32::from(ev.position.x) - f32::from(b.origin.x))
                                        / w)
                                        .clamp(0.0, 1.0);
                                    let idx = (frac * (count - 1) as f32).round() as usize;
                                    if this.cliff_hover_idx != Some(idx) {
                                        this.cliff_hover_idx = Some(idx);
                                        cx.notify();
                                    }
                                }
                            }))
                            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                                if !*hovered && this.cliff_hover_idx.is_some() {
                                    this.cliff_hover_idx = None;
                                    cx.notify();
                                }
                            }))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    if click_nums.is_empty() {
                                        return;
                                    }
                                    let b = bounds_click.get();
                                    let w = f32::from(b.size.width);
                                    if w > 1.0 {
                                        let frac = ((f32::from(ev.position.x)
                                            - f32::from(b.origin.x))
                                            / w)
                                            .clamp(0.0, 1.0);
                                        let idx = ((frac * (click_nums.len() - 1) as f32).round()
                                            as usize)
                                            .min(click_nums.len() - 1);
                                        this.storage.send(StorageCmd::SelectSnapNums(
                                            click_nums[..=idx].to_vec(),
                                        ));
                                        cx.notify();
                                    }
                                }),
                            )
                            .child(plot)
                            .when_some(tooltip, |el, t| el.child(t)),
                    ),
            )
            .into_any_element()
    }

    fn render_whatif_pane(
        &self,
        snap: &StorageSnapshot,
        theme: Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(wi) = &snap.what_if else {
            return div()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_1()
                .w(px(INSPECTOR_W))
                .flex_shrink_0()
                .p_4()
                .bg(theme.canvas)
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.text_muted)
                        .child("Select snapshots to simulate"),
                )
                .child(
                    div()
                        .max_w(px(230.0))
                        .text_center()
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child("Tick rows or click the chart above to preview exact reclaim"),
                )
                .into_any_element();
        };

        let cfg = snap.snap_config.clone();
        let selected_nums = snap.selected_snap_nums.clone();

        div()
            .id("storage-whatif-scroll")
            .flex()
            .flex_col()
            .gap(px(14.0))
            .w(px(INSPECTOR_W))
            .flex_shrink_0()
            .h_full()
            .px(px(PAD_X))
            .py(px(14.0))
            .bg(theme.canvas)
            .overflow_y_scroll()
            // Flat typographic hero reclaim figure (no green boxed card)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .pb(px(12.0))
                    .border_b_1()
                    .border_color(theme.grid)
                    .child(section_header(
                        "SIMULATED RECLAIM",
                        Some(format!("{} selected", wi.selected_count)),
                        theme,
                    ))
                    .child(
                        div()
                            .text_xl()
                            .font_weight(FontWeight::BOLD)
                            .text_color(if wi.total_reclaimed_bytes > 0 {
                                theme.green
                            } else {
                                theme.text_muted
                            })
                            .child(format!("+{}", fmt_bytes(wi.total_reclaimed_bytes))),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(format!(
                                "{} exclusive · {} shared among selected in '{}'",
                                fmt_bytes(wi.individual_exclusive_sum),
                                fmt_bytes(wi.shared_among_selected_bytes),
                                snap.snap_config,
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(section_header("TOP FREED GHOSTS", None, theme))
                    .when(wi.top_freed_ghosts.is_empty(), |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(theme.text_muted)
                                .child("No ghosts fully freed by this selection alone"),
                        )
                    })
                    .children(wi.top_freed_ghosts.iter().map(|(p, sz)| {
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .py(px(3.0))
                            .border_b_1()
                            .border_color(theme.grid)
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_color(theme.text)
                                    .child(p.clone()),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.amber)
                                    .child(fmt_bytes(*sz)),
                            )
                    })),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .pt(px(12.0))
                    .border_t_1()
                    .border_color(theme.grid)
                    .child(
                        div()
                            .id("btn-delete-snapper")
                            .flex()
                            .items_center()
                            .justify_center()
                            .px_3()
                            .py(px(7.0))
                            .rounded(px(RADIUS_MD))
                            .cursor_pointer()
                            .bg(theme.red)
                            .hover(|s| s.bg(Theme::with_alpha(theme.red, 0.88)))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.surface)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.storage_confirm_trash = None;
                                this.storage.send(StorageCmd::RunPrivileged(
                                    PrivilegedAction::DeleteSnapshots {
                                        config: cfg.clone(),
                                        nums: selected_nums.clone(),
                                    },
                                ));
                                cx.notify();
                            }))
                            .child(format!(
                                "Delete {} Selected Snapshot(s)…",
                                wi.selected_count
                            )),
                    )
                    .when(snap.action_busy, |el| {
                        let msg = snap
                            .action_status_msg
                            .clone()
                            .unwrap_or_else(|| "Deleting snapshots…".to_string());
                        el.child(render_spinner_pill(msg, self.spinner_frame, theme.amber))
                    })
                    .when_some(snap.action_feedback.clone(), |el, fb| {
                        el.child(render_action_feedback(fb, theme, cx))
                    }),
            )
            .into_any_element()
    }
}

// ---------------------------------------------------------------------------
// Shared Small Visual Primitives
// ---------------------------------------------------------------------------

fn render_badge(label: String, color: Rgba) -> AnyElement {
    div()
        .flex_shrink_0()
        .px(px(6.0))
        .py(px(1.0))
        .rounded(px(RADIUS_SM))
        .bg(Theme::with_alpha(color, 0.12))
        .text_size(px(11.0))
        .font_weight(FontWeight::MEDIUM)
        .text_color(color)
        .child(label)
        .into_any_element()
}

fn render_spinner_pill(label: String, frame: usize, color: Rgba) -> AnyElement {
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .flex_shrink_0()
        .px_2()
        .py(px(2.0))
        .rounded(px(RADIUS_SM))
        .bg(Theme::with_alpha(color, 0.10))
        .border_1()
        .border_color(Theme::with_alpha(color, 0.30))
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .text_color(color)
        .child(spinner_glyph(frame))
        .child(label)
        .into_any_element()
}

fn render_composition_bar(space: &SpaceBreakdown, max_bytes: u64, theme: Theme) -> AnyElement {
    let scale = (space.total_bytes as f32 / max_bytes.max(1) as f32).clamp(0.0, 1.0);
    let total = space.total_bytes.max(1) as f32;
    let part = |bytes: u64, color: Hsla| {
        let f = (bytes as f32 / total).clamp(0.0, 1.0);
        div().h_full().w(gpui::relative(f)).bg(color)
    };
    div()
        .h(px(6.0))
        .w_full()
        .rounded_full()
        .overflow_hidden()
        .bg(Theme::with_alpha(theme.text, 0.06))
        .child(
            div()
                .flex()
                .h_full()
                .w(gpui::relative(scale))
                .rounded_full()
                .overflow_hidden()
                .child(part(space.unsnapshotted_bytes, theme.cache.into()))
                .child(part(space.live_only_bytes, theme.app_rss.into()))
                .child(part(space.shared_snap_bytes, theme.gtt.into()))
                .child(part(space.ghost_bytes, theme.amber.into()))
                .child(part(
                    space.shared_elsewhere_bytes,
                    Theme::with_alpha(theme.text_muted, 0.50),
                )),
        )
        .into_any_element()
}

fn render_lifespan_strip(ticks: &[SnapshotTick], theme: Theme) -> AnyElement {
    let present = ticks
        .iter()
        .filter(|t| t.shared_with_live_bytes + t.ghost_only_bytes > 0)
        .count();
    let first_lbl = ticks
        .first()
        .and_then(|t| t.snapper_num)
        .map(|n| format!("#{n}"))
        .unwrap_or_default();
    let last_lbl = ticks
        .last()
        .and_then(|t| t.snapper_num)
        .map(|n| format!("#{n}"))
        .unwrap_or_default();

    let colors: Vec<Hsla> = ticks
        .iter()
        .map(|t| match (t.shared_with_live_bytes > 0, t.ghost_only_bytes > 0) {
            (true, _) => theme.gtt.into(),
            (false, true) => theme.amber.into(),
            (false, false) => Theme::with_alpha(theme.text_muted, 0.16),
        })
        .collect();

    let strip = canvas(
        |bounds, _, _| bounds,
        move |bounds: Bounds<Pixels>, _, window, _| {
            let n = colors.len();
            if n == 0 {
                return;
            }
            let w = f32::from(bounds.size.width).max(1.0);
            let h = f32::from(bounds.size.height).max(1.0);
            let x0 = f32::from(bounds.origin.x);
            let y0 = f32::from(bounds.origin.y);
            let gap = if n > 40 { 1.0 } else { 2.0 };
            let bar_w = ((w - gap * (n.saturating_sub(1) as f32)) / n as f32).max(1.5);
            for (i, &c) in colors.iter().enumerate() {
                let x = x0 + i as f32 * (bar_w + gap);
                window.paint_quad(quad(
                    Bounds::new(point(px(x), px(y0)), size(px(bar_w), px(h))),
                    px(1.5),
                    c,
                    px(0.0),
                    gpui::transparent_black(),
                    BorderStyle::Solid,
                ));
            }
        },
    )
    .w_full()
    .h(px(12.0));

    div()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .pt(px(12.0))
        .border_t_1()
        .border_color(theme.grid)
        .child(section_header(
            "SNAPSHOT LIFESPAN",
            Some(format!("{present}/{} snaps", ticks.len())),
            theme,
        ))
        .child(strip)
        .child(
            div()
                .flex()
                .justify_between()
                .text_size(px(11.0))
                .text_color(theme.text_muted)
                .child(first_lbl)
                .child(last_lbl),
        )
        .into_any_element()
}

fn render_action_feedback(
    fb: ActionFeedback,
    theme: Theme,
    cx: &mut Context<FlockTop>,
) -> AnyElement {
    let (title, body, col) = match fb {
        ActionFeedback::CommandOutput { title, stdout, ok } => (
            format!("{title} ({})", if ok { "OK" } else { "exited non-zero" }),
            stdout,
            if ok { theme.green } else { theme.amber },
        ),
        ActionFeedback::Info(m) => ("Status".to_string(), m, theme.green),
        ActionFeedback::Error(m) => ("Error".to_string(), m, theme.red),
    };

    div()
        .flex()
        .flex_col()
        .gap_1()
        .p(px(10.0))
        .rounded(px(RADIUS_MD))
        .bg(theme.surface)
        .border_1()
        .border_color(theme.border)
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .text_xs()
                .child(div().font_weight(FontWeight::SEMIBOLD).text_color(col).child(title))
                .child(
                    div()
                        .id("clear-action-fb")
                        .cursor_pointer()
                        .text_color(theme.text_muted)
                        .hover(|s| s.text_color(theme.text))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.storage.send(StorageCmd::ClearActionFeedback);
                            cx.notify();
                        }))
                        .child("×"),
                ),
        )
        .child(
            div()
                .max_h(px(160.0))
                .id("action-fb-scroll")
                .overflow_y_scroll()
                .text_xs()
                .text_color(theme.text_muted)
                .child(body),
        )
        .into_any_element()
}

fn preset_btn(
    id: &'static str,
    label: &'static str,
    nums: Vec<u64>,
    theme: Theme,
    cx: &mut Context<FlockTop>,
) -> AnyElement {
    div()
        .id(id)
        .px_2()
        .py(px(3.0))
        .rounded(px(RADIUS_SM))
        .cursor_pointer()
        .bg(theme.canvas)
        .border_1()
        .border_color(theme.border)
        .hover(|s| s.bg(theme.surface_hover).text_color(theme.text))
        .text_xs()
        .text_color(theme.text_muted)
        .on_click(cx.listener(move |this, _, _, cx| {
            this.storage.send(StorageCmd::SelectSnapNums(nums.clone()));
            cx.notify();
        }))
        .child(label)
        .into_any_element()
}

fn build_breadcrumbs(path: Option<&str>) -> Vec<(String, Option<String>)> {
    let mut out = vec![("This Disk".to_string(), None)];
    let Some(p) = path else {
        return out;
    };
    if p == "/" {
        out.push(("/".to_string(), Some("/".to_string())));
        return out;
    }
    let trimmed = p.trim_start_matches('/');
    let mut acc = String::new();
    for part in trimmed.split('/').filter(|s| !s.is_empty()) {
        acc.push('/');
        acc.push_str(part);
        out.push((part.to_string(), Some(acc.clone())));
    }
    out
}

pub(crate) fn parent_of_path(path: Option<&str>) -> Option<String> {
    let p = path?;
    if p == "/" || !p.contains('/') {
        return None;
    }
    let trimmed = p.trim_end_matches('/');
    match trimmed.rfind('/') {
        Some(0) => None, // e.g. `/home` -> back to All Subvolumes
        Some(pos) => Some(trimmed[..pos].to_string()),
        None => None,
    }
}

pub(crate) fn fmt_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    for u in UNITS {
        if v < 1024.0 || u == "TiB" {
            if u == "B" {
                return format!("{n} B");
            }
            return format!("{v:.1} {u}");
        }
        v /= 1024.0;
    }
    format!("{v:.1} PiB")
}
