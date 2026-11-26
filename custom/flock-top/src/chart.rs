use std::{cell::Cell, rc::Rc};

use gpui::{
    AnyElement, App, BorderStyle, Bounds, FontWeight, Hsla, MouseMoveEvent, PathBuilder, Pixels,
    Rgba, Window, canvas, div, linear_color_stop, linear_gradient, point, prelude::*, px, quad,
    size,
};

use crate::theme::Theme;

#[derive(Clone, Copy)]
pub enum SeriesUnit {
    GiB,
    Percent,
    Celsius,
    /// Displays `plotted_value * scale` in Watts (e.g. scale=1.6 maps 0..160W onto 0..100 axis).
    Watts(f32),
}

impl SeriesUnit {
    fn format(self, value: f32) -> String {
        match self {
            Self::GiB => {
                if value < 0.001 {
                    "0 B".to_string()
                } else if value < 1.0 {
                    format!("{:.0} MiB", value * 1024.0)
                } else {
                    format!("{value:.1} GiB")
                }
            }
            Self::Percent => format!("{value:.1}%"),
            Self::Celsius => format!("{value:.1}°C"),
            Self::Watts(scale) => format!("{:.1} W", value * scale),
        }
    }
}

#[derive(Clone)]
pub struct ChartSeries {
    pub label: &'static str,
    pub color: Rgba,
    pub values: Vec<f32>,
    pub unit: SeriesUnit,
    pub fill: bool,
}

/// Renders a stacked or layered area time-series chart with dashed gridlines,
/// translucent vertical gradients, right-aligned partial history, and hover crosshair/tooltip.
#[allow(clippy::too_many_arguments)]
pub fn render_area_chart(
    plot_id: &'static str,
    series: Vec<ChartSeries>,
    timestamps_ms: Vec<u64>,
    max_y: f32,
    window_capacity: usize,
    stacked: bool,
    y_labels: Vec<String>,
    x_labels: Vec<String>,
    bounds_cell: Rc<Cell<Bounds<Pixels>>>,
    hover_frac: Option<f32>,
    on_hover_change: impl Fn(Option<f32>, &mut Window, &mut App) + Clone + 'static,
    theme: Theme,
) -> AnyElement {
    let max_y = max_y.max(1.0);
    let sample_count = series.first().map(|s| s.values.len()).unwrap_or(0);
    let capacity = window_capacity.max(sample_count).max(2);
    let start_slot = capacity - sample_count;

    // Resolve hovered sample index (only inside populated history range).
    let hovered_sample = hover_frac.and_then(|frac| {
        if sample_count < 2 {
            return None;
        }
        let slot = (frac.clamp(0.0, 1.0) * (capacity - 1) as f32).round() as usize;
        if slot < start_slot {
            return None;
        }
        let idx = (slot - start_slot).min(sample_count - 1);
        let snap_frac = (start_slot + idx) as f32 / (capacity - 1) as f32;
        Some((idx, snap_frac))
    });

    // Build floating tooltip before moving `series` into the canvas closure.
    let tooltip_el = hovered_sample.map(|(idx, snap_frac)| {
        let latest_ts = timestamps_ms.last().copied().unwrap_or(0);
        let sample_ts = timestamps_ms.get(idx).copied().unwrap_or(0);
        let time_str = format_local_hms(sample_ts);
        let age_secs = latest_ts.saturating_sub(sample_ts) / 1000;
        let rel_str = format_rel_age(age_secs);

        // For stacked series, display top-to-bottom matching the visual stack order.
        let ordered_rows: Vec<(&'static str, Rgba, String)> = if stacked {
            series
                .iter()
                .rev()
                .map(|s| {
                    let v = s.values.get(idx).copied().unwrap_or(0.0);
                    (s.label, s.color, s.unit.format(v))
                })
                .collect()
        } else {
            series
                .iter()
                .map(|s| {
                    let v = s.values.get(idx).copied().unwrap_or(0.0);
                    (s.label, s.color, s.unit.format(v))
                })
                .collect()
        };

        let plot_w = f32::from(bounds_cell.get().size.width).max(200.0);
        let flip_left = snap_frac > 0.56;

        let card = div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .min_w(px(148.0))
            .px_2()
            .py(px(5.0))
            .rounded(px(4.0))
            .bg(Theme::with_alpha(theme.surface, 0.96))
            .border_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .pb(px(2.0))
                    .border_b_1()
                    .border_color(theme.grid)
                    .text_xs()
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.text)
                            .child(time_str),
                    )
                    .child(div().text_color(theme.text_muted).child(rel_str)),
            )
            .children(ordered_rows.into_iter().map(|(label, color, val)| {
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .text_xs()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(div().size(px(7.0)).rounded_full().bg(color))
                            .child(div().text_color(theme.text_muted).child(label)),
                    )
                    .child(
                        div()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.text)
                            .child(val),
                    )
            }));

        if flip_left {
            let right_offset = ((1.0 - snap_frac) * plot_w + 10.0).max(6.0);
            div()
                .absolute()
                .top(px(6.0))
                .right(px(right_offset))
                .child(card)
        } else {
            let left_offset = (snap_frac * plot_w + 10.0).max(6.0);
            div()
                .absolute()
                .top(px(6.0))
                .left(px(left_offset))
                .child(card)
        }
    });

    let bounds_for_prepaint = bounds_cell.clone();
    let plot = canvas(
        move |bounds, _, _| {
            bounds_for_prepaint.set(bounds);
            bounds
        },
        move |bounds: Bounds<Pixels>, _, window, _| {
            let w = f32::from(bounds.size.width).max(1.0);
            let h = f32::from(bounds.size.height).max(1.0);
            let x0 = f32::from(bounds.origin.x);
            let y0 = f32::from(bounds.origin.y);

            let grid_lines = 4;
            for i in 0..=grid_lines {
                let fy = i as f32 / grid_lines as f32;
                let py = y0 + h * fy;
                let mut b = PathBuilder::stroke(px(1.0)).dash_array(&[px(4.0), px(4.0)]);
                b.move_to(point(px(x0), px(py)));
                b.line_to(point(px(x0 + w), px(py)));
                if let Ok(path) = b.build() {
                    window.paint_path(path, theme.grid);
                }
            }

            if sample_count < 2 {
                return;
            }

            // Right-align samples to "Now" so partial history maps truthfully onto the time axis.
            let step_x = w / (capacity - 1) as f32;
            let x_at = |i: usize| x0 + (start_slot + i) as f32 * step_x;

            let mut hover_dots: Vec<(f32, f32, Rgba)> = Vec::new();

            if stacked {
                let mut bottoms = vec![0.0f32; sample_count];
                let mut layers: Vec<(Vec<f32>, Vec<f32>, Rgba)> = Vec::new();
                for s in &series {
                    let mut tops = Vec::with_capacity(sample_count);
                    for i in 0..sample_count {
                        let v = s.values.get(i).copied().unwrap_or(0.0).max(0.0);
                        tops.push((bottoms[i] + v).min(max_y));
                    }
                    layers.push((bottoms.clone(), tops.clone(), s.color));
                    bottoms = tops;
                }

                for (bot, top, color) in layers {
                    let mut fill = PathBuilder::fill();
                    for i in 0..sample_count {
                        let px_x = x_at(i);
                        let px_y = y0 + h * (1.0 - (top[i] / max_y).clamp(0.0, 1.0));
                        if i == 0 {
                            fill.move_to(point(px(px_x), px(px_y)));
                        } else {
                            fill.line_to(point(px(px_x), px(px_y)));
                        }
                    }
                    for i in (0..sample_count).rev() {
                        let px_x = x_at(i);
                        let px_y = y0 + h * (1.0 - (bot[i] / max_y).clamp(0.0, 1.0));
                        fill.line_to(point(px(px_x), px(px_y)));
                    }
                    fill.close();
                    if let Ok(path) = fill.build() {
                        let top_c: Hsla = Theme::with_alpha(color, 0.34);
                        let bot_c: Hsla = Theme::with_alpha(color, 0.12);
                        let grad = linear_gradient(
                            180.0,
                            linear_color_stop(top_c, 0.0),
                            linear_color_stop(bot_c, 1.0),
                        );
                        window.paint_path(path, grad);
                    }

                    let mut stroke = PathBuilder::stroke(px(1.75));
                    for i in 0..sample_count {
                        let px_x = x_at(i);
                        let px_y = y0 + h * (1.0 - (top[i] / max_y).clamp(0.0, 1.0));
                        if i == 0 {
                            stroke.move_to(point(px(px_x), px(px_y)));
                        } else {
                            stroke.line_to(point(px(px_x), px(px_y)));
                        }
                    }
                    if let Ok(path) = stroke.build() {
                        window.paint_path(path, color);
                    }

                    if let Some((idx, _)) = hovered_sample {
                        let px_x = x_at(idx);
                        let px_y = y0 + h * (1.0 - (top[idx] / max_y).clamp(0.0, 1.0));
                        hover_dots.push((px_x, px_y, color));
                    }
                }
            } else {
                for s in &series {
                    let mut fill = PathBuilder::fill();
                    let mut stroke = PathBuilder::stroke(px(2.0));
                    for i in 0..sample_count {
                        let v = s.values.get(i).copied().unwrap_or(0.0).clamp(0.0, max_y);
                        let px_x = x_at(i);
                        let px_y = y0 + h * (1.0 - v / max_y);
                        if i == 0 {
                            fill.move_to(point(px(px_x), px(y0 + h)));
                            fill.line_to(point(px(px_x), px(px_y)));
                            stroke.move_to(point(px(px_x), px(px_y)));
                        } else {
                            fill.line_to(point(px(px_x), px(px_y)));
                            stroke.line_to(point(px(px_x), px(px_y)));
                        }
                    }
                    if s.fill {
                        fill.line_to(point(px(x_at(sample_count - 1)), px(y0 + h)));
                        fill.close();
                        if let Ok(path) = fill.build() {
                            let top_c = Theme::with_alpha(s.color, 0.24);
                            let bot_c = Theme::with_alpha(s.color, 0.02);
                            let grad = linear_gradient(
                                180.0,
                                linear_color_stop(top_c, 0.0),
                                linear_color_stop(bot_c, 1.0),
                            );
                            window.paint_path(path, grad);
                        }
                    }
                    if let Ok(path) = stroke.build() {
                        window.paint_path(path, s.color);
                    }

                    if let Some((idx, _)) = hovered_sample {
                        let v = s.values.get(idx).copied().unwrap_or(0.0).clamp(0.0, max_y);
                        let px_x = x_at(idx);
                        let px_y = y0 + h * (1.0 - v / max_y);
                        hover_dots.push((px_x, px_y, s.color));
                    }
                }
            }

            if let Some((idx, _)) = hovered_sample {
                let hx = x_at(idx);
                let mut line = PathBuilder::stroke(px(1.0));
                line.move_to(point(px(hx), px(y0)));
                line.line_to(point(px(hx), px(y0 + h)));
                if let Ok(path) = line.build() {
                    window.paint_path(path, Theme::with_alpha(theme.text_muted, 0.55));
                }

                let r = 3.5f32;
                for (dx, dy, color) in hover_dots {
                    window.paint_quad(quad(
                        Bounds::new(point(px(dx - r), px(dy - r)), size(px(2.0 * r), px(2.0 * r))),
                        px(r),
                        color,
                        px(1.5),
                        theme.surface,
                        BorderStyle::Solid,
                    ));
                }
            }
        },
    )
    .size_full();

    let bounds_for_move = bounds_cell;
    let on_move = on_hover_change.clone();
    let on_leave = on_hover_change;

    div()
        .flex()
        .flex_col()
        .size_full()
        .min_h(px(80.0))
        .overflow_hidden()
        .child(
            div()
                .flex()
                .flex_1()
                .min_h(px(56.0))
                .overflow_hidden()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .justify_between()
                        .pr_2()
                        .w(px(46.0))
                        .flex_shrink_0()
                        .text_xs()
                        .line_height(px(12.0))
                        .text_color(theme.text_muted)
                        .children(
                            y_labels
                                .into_iter()
                                .map(|lbl| div().flex().justify_end().child(lbl)),
                        ),
                )
                .child(
                    div()
                        .id(plot_id)
                        .relative()
                        .flex_1()
                        .h_full()
                        .overflow_hidden()
                        .on_mouse_move(move |event: &MouseMoveEvent, window, cx| {
                            let b = bounds_for_move.get();
                            let w = f32::from(b.size.width);
                            if w > 1.0 {
                                let frac =
                                    ((f32::from(event.position.x) - f32::from(b.origin.x)) / w)
                                        .clamp(0.0, 1.0);
                                on_move(Some(frac), window, cx);
                            }
                        })
                        .on_hover(move |hovered, window, cx| {
                            if !*hovered {
                                on_leave(None, window, cx);
                            }
                        })
                        .child(plot)
                        .when_some(tooltip_el, |el, tip| el.child(tip)),
                ),
        )
        .child(
            div()
                .flex()
                .justify_between()
                .pl(px(46.0))
                .pt_1()
                .h(px(16.0))
                .flex_shrink_0()
                .text_xs()
                .line_height(px(12.0))
                .text_color(theme.text_muted)
                .children(x_labels.into_iter().map(|lbl| div().child(lbl))),
        )
        .into_any_element()
}

fn format_rel_age(age_secs: u64) -> String {
    if age_secs == 0 {
        "Now".to_string()
    } else if age_secs < 60 {
        format!("-{age_secs}s")
    } else {
        format!("-{}m {:02}s", age_secs / 60, age_secs % 60)
    }
}

fn format_local_hms(timestamp_ms: u64) -> String {
    if timestamp_ms == 0 {
        return "--:--:--".to_string();
    }
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        _rest: [u64; 8],
    }
    unsafe extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }
    let secs = (timestamp_ms / 1000) as i64;
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        _rest: [0; 8],
    };
    let ok = unsafe { !localtime_r(&secs, &mut tm).is_null() };
    if ok {
        format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
    } else {
        let s = (secs.rem_euclid(86400)) as u64;
        format!("{:02}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    }
}
