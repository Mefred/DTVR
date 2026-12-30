mod audio;
use audio::Live;
use dtvr::{Backend, Profile};
use gpui::{Context, prelude::*, *};
use std::{path::PathBuf, sync::atomic::Ordering::Relaxed, time::Duration};

const MINT: u32 = 0x70ebbc;
const DIM: u32 = 0xa1afbc;
const BG: u32 = 0x10151b;

struct Studio {
    backend: Backend,
    target: Option<(String, Profile)>,
    live: Option<Live>,
    busy: bool,
    error: Option<String>,
    peak: usize,
}

impl Studio {
    fn import(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.busy = true;
        self.target = None;
        self.error = None;
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let work = cx
            .background_executor()
            .spawn(async move { crate::load(&path) });
        cx.spawn(async move |this, cx| {
            let result = work.await;
            let _ = this.update(cx, |s, cx| {
                s.busy = false;
                match result {
                    Ok(profile) => s.target = Some((name, profile)),
                    Err(e) => s.error = Some(format!("{e:#}")),
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn choose(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.live.is_some() || self.busy {
            return;
        }
        let selection = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose target WAV".into()),
        });
        self.busy = true;
        cx.spawn(async move |this, cx| {
            let result = selection.await;
            let _ = this.update(cx, |s, cx| {
                s.busy = false;
                match result {
                    Ok(Ok(Some(paths))) => {
                        if let Some(path) = paths.into_iter().next() {
                            s.import(path, cx)
                        }
                    }
                    Ok(Err(e)) => s.error = Some(e.to_string()),
                    _ => {}
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn toggle(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.error = None;
        if self.live.take().is_none() && !self.busy {
            if let Some((_, profile)) = &self.target {
                match Live::start(profile.clone().with_backend(self.backend)) {
                    Ok(stream) => self.live = Some(stream),
                    Err(e) => self.error = Some(format!("{e:#}")),
                }
            }
        }
        self.peak = 0;
        cx.notify();
    }

    fn tick(&mut self, cx: &mut Context<Self>) {
        if let Some(live) = &self.live {
            self.peak = live
                .stats
                .peak
                .swap(0, Relaxed)
                .max(self.peak.saturating_sub(8));
            if live.stats.errors.load(Relaxed) {
                self.live = None;
                self.error = Some("Stream interrupted. Check audio devices and restart.".into());
            }
            cx.notify();
        }
    }
}
fn label(s: &'static str) -> Div {
    div().text_xs().text_color(rgb(DIM)).child(s)
}
fn metric(title: &'static str, value: String) -> Div {
    div()
        .flex_1()
        .flex()
        .flex_col()
        .gap_1()
        .child(label(title))
        .child(div().text_lg().child(value))
}
impl Render for Studio {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let live = self.live.is_some();
        let ready = self.target.is_some() && !self.busy;
        let name = if self.busy {
            "Analyzing…".to_owned()
        } else {
            self.target
                .as_ref()
                .map(|t| t.0.clone())
                .unwrap_or_else(|| "Select a clean speech recording".into())
        };
        let (time, gaps) = self
            .live
            .as_ref()
            .map(|s| {
                (
                    format!("{:.2} ms", s.stats.micros.load(Relaxed) as f32 / 1000.),
                    s.stats.gaps.load(Relaxed).to_string(),
                )
            })
            .unwrap_or(("—".into(), "—".into()));
        let pitch = self
            .target
            .as_ref()
            .map(|t| format!("{:.0} Hz", t.1.median_hz))
            .unwrap_or_else(|| "—".into());
        let bars = (0..48).map(|i| {
            div()
                .flex_1()
                .h(px(22.))
                .rounded_sm()
                .bg(rgb(if i * 100 >= self.peak * 48 {
                    0x313e4b
                } else if i > 42 {
                    0xffbd75
                } else {
                    MINT
                }))
        });
        div()
            .size_full()
            .bg(rgb(BG))
            .text_color(rgb(0xf0f4fa))
            .flex()
            .flex_col()
            .p_6()
            .gap_4()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_2xl().font_weight(FontWeight::BOLD).child("DTVR"))
                    .child(
                        div().flex().gap_1().children(
                            [
                                (Backend::Neural, "Neural"),
                                (Backend::Phonetic, "Phonetic"),
                                (Backend::Dsp, "DSP"),
                            ]
                            .into_iter()
                            .map(|(mode, name)| {
                                let active = self.backend == mode;
                                div()
                                    .id(name)
                                    .px_3()
                                    .py_1()
                                    .rounded_md()
                                    .text_sm()
                                    .bg(rgb(if active { 0x22483f } else { 0x1c2530 }))
                                    .text_color(rgb(if active { MINT } else { DIM }))
                                    .child(name)
                                    .when(!live && !active, |b| {
                                        b.cursor_pointer().hover(|b| b.bg(rgb(0x334155))).on_click(
                                            cx.listener(move |s, _, _, cx| {
                                                if s.live.is_none() {
                                                    s.backend = mode;
                                                    cx.notify();
                                                }
                                            }),
                                        )
                                    })
                            }),
                        ),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(if live { MINT } else { DIM }))
                            .child(if live {
                                "●  Live monitor"
                            } else {
                                "Monitor off"
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .p_4()
                    .rounded_lg()
                    .bg(rgb(0x1c2530))
                    .child(label("TARGET VOICE"))
                    .child(
                        div()
                            .flex()
                            .gap_3()
                            .items_center()
                            .justify_between()
                            .child(div().flex_1().truncate().child(name))
                            .child(
                                div()
                                    .id("choose")
                                    .rounded_md()
                                    .px_3()
                                    .py_2()
                                    .text_sm()
                                    .bg(rgb(0x334155))
                                    .when(!live && !self.busy, |b| {
                                        b.cursor_pointer()
                                            .hover(|b| b.bg(rgb(0x465973)))
                                            .on_click(cx.listener(Self::choose))
                                    })
                                    .when(live || self.busy, |b| b.opacity(0.45))
                                    .child("Choose WAV"),
                            ),
                    )
                    .child(label(
                        "Use 10–30 seconds of speech you have permission to use.",
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(label("MICROPHONE LEVEL"))
                    .child(div().flex().gap_1().children(bars)),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(metric("TARGET PITCH", pitch))
                    .child(metric("BLOCK", "5 ms".into()))
                    .child(metric("PROCESSING", time))
                    .child(metric("GAPS", gaps)),
            )
            .child(
                div()
                    .id("monitor")
                    .py_3()
                    .rounded_md()
                    .flex()
                    .justify_center()
                    .text_color(rgb(BG))
                    .font_weight(FontWeight::SEMIBOLD)
                    .bg(rgb(if live { 0xffac98 } else { MINT }))
                    .when(ready, |b| {
                        b.cursor_pointer()
                            .hover(|b| b.opacity(0.9))
                            .on_click(cx.listener(Self::toggle))
                    })
                    .when(!ready, |b| b.opacity(0.4))
                    .child(if live {
                        "Stop monitoring"
                    } else {
                        "Start monitoring"
                    }),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(if self.error.is_some() { 0xffac98 } else { DIM }))
                    .child(self.error.clone().unwrap_or_else(|| {
                        if self.backend == Backend::Phonetic {
                            "Experimental · Source voice may remain identifiable. Use headphones."
                                .into()
                        } else {
                            "Default input → default output. Use headphones to avoid feedback."
                                .into()
                        }
                    })),
            )
    }
}

pub fn run(path: Option<PathBuf>, backend: Backend) -> anyhow::Result<()> {
    Application::new().run(move |cx: &mut App| {
        cx.on_window_closed(|cx| cx.quit()).detach();
        let bounds = Bounds::centered(None, size(px(610.), px(454.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(590.), px(450.))),
                ..Default::default()
            },
            move |_, cx| {
                cx.new(move |cx| {
                    let mut studio = Studio {
                        backend,
                        target: None,
                        live: None,
                        busy: false,
                        error: None,
                        peak: 0,
                    };
                    if let Some(path) = path {
                        studio.import(path, cx);
                    }
                    cx.spawn(async move |this, cx| {
                        loop {
                            Timer::after(Duration::from_millis(60)).await;
                            if this.update(cx, |s: &mut Studio, cx| s.tick(cx)).is_err() {
                                break;
                            }
                        }
                    })
                    .detach();
                    studio
                })
            },
        )
        .expect("Could not create DTVR window");
        cx.activate(true);
    });
    Ok(())
}
