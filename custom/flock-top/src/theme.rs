use gpui::{Hsla, Rgba, rgb};

#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub canvas: Rgba,
    pub sidebar: Rgba,
    pub sidebar_hover: Rgba,
    pub sidebar_selected: Rgba,
    pub toolbar: Rgba,
    pub surface: Rgba,
    pub surface_alt: Rgba,
    pub surface_hover: Rgba,
    pub border: Rgba,
    pub grid: Rgba,
    pub text: Rgba,
    pub text_muted: Rgba,
    // Semantic series accents (Zed One Light)
    pub gtt: Rgba,
    pub gtt_tint: Hsla,
    pub app_rss: Rgba,
    pub cache: Rgba,
    pub vram: Rgba,
    pub compute: Rgba,
    pub green: Rgba,
    pub amber: Rgba,
    pub red: Rgba,
}

impl Theme {
    pub fn one_light() -> Self {
        let mut gtt_tint: Hsla = rgb(0x8E44AD).into();
        gtt_tint.a = 0.08;
        Self {
            canvas: rgb(0xFAFAFA),
            sidebar: rgb(0xF2F2F4),
            sidebar_hover: rgb(0xEAECEF),
            sidebar_selected: rgb(0xE2E4EA),
            toolbar: rgb(0xEEEEF0),
            surface: rgb(0xFFFFFF),
            surface_alt: rgb(0xF6F6F8),
            surface_hover: rgb(0xECEEF2),
            border: rgb(0xDCDDE0),
            grid: rgb(0xE6E7EB),
            text: rgb(0x2E3038),
            text_muted: rgb(0x696C77),
            gtt: rgb(0x8E44AD),
            gtt_tint,
            app_rss: rgb(0x4078F2),
            cache: rgb(0x0184BC),
            vram: rgb(0xC18401),
            compute: rgb(0xE45649),
            green: rgb(0x50A14F),
            amber: rgb(0xC18401),
            red: rgb(0xE45649),
        }
    }

    pub fn with_alpha(color: Rgba, alpha: f32) -> Hsla {
        let mut h: Hsla = color.into();
        h.a = alpha;
        h
    }
}
