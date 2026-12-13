//! The window: greyscale, calm, everything in a centred column so the
//! clipped corners of an oval meniscus drop never hide a control.

use crate::devices::{self, Devices};
use crate::dsp::filters::lin_to_db;
use crate::dsp::intonation::PitchMode;
use crate::params::{self, Direction, Params};
use crate::pw::{Engine, SOURCE_DESCRIPTION};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, RichText, Sense, Stroke, Vec2,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

// Light greyscale, like the rest of Safyre: near-white page, black text.
const BG: Color32 = Color32::from_rgb(0xf7, 0xf7, 0xf6);
const PANEL: Color32 = Color32::from_gray(238);
const WIDGET: Color32 = Color32::from_gray(226);
const HOVER: Color32 = Color32::from_gray(212);
const ACTIVE: Color32 = Color32::from_gray(194);
const TEXT: Color32 = Color32::from_gray(24);
const DIM: Color32 = Color32::from_gray(105);
/// Usable fraction of the window's half-width/height inside a drop's rim.
const RIM_X: f32 = 0.86;
const RIM_Y: f32 = 0.91;
/// Width the title line needs.
const TITLE_W: f32 = 170.0;
/// Width of the footer (latency line, messages).
const FOOTER_W: f32 = 210.0;
const STRONG: Color32 = Color32::from_gray(8);
/// Text on a STRONG (black) fill.
const ON_STRONG: Color32 = Color32::from_gray(250);

pub fn run() -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Safyre Voice")
            .with_app_id("safyre-voice")
            .with_inner_size([440.0, 720.0])
            .with_min_inner_size([320.0, 420.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Safyre Voice",
        options,
        Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx)))),
    )
    .map_err(|e| e.to_string())
}

struct App {
    params: Params,
    engine: Option<Engine>,
    error: Option<String>,
    devices: Devices,
    changed_at: Option<Instant>,
    advanced: bool,
    f0_in: f32,
    f0_out: f32,
    meter_in: f32,
    meter_out: f32,
    health: Health,
    /// One-off message (e.g. settings file was unreadable).
    notice: Option<String>,
    /// "Tune to my voice" recording in progress: start time and audio.
    calib: Option<(Instant, Vec<f32>)>,
    /// Result of the last calibration, shown under its button.
    calib_msg: Option<String>,
    /// Calibration analysis running off the UI thread.
    calib_job: Option<std::thread::JoinHandle<Result<crate::calib::Calibration, String>>>,
    /// Neural model download running off the UI thread (one at a time).
    download: Option<Download>,
    /// Why the last download failed.
    download_err: Option<String>,
    /// Selected model and whether its file was there at the last check.
    model_seen: (String, bool),
    /// Bluetooth headset mic profile switch (after `engine`: restores the
    /// card's profile once the engine is gone).
    bt: crate::bt::BtMic,
}

struct Download {
    bytes: Arc<AtomicU64>,
    job: std::thread::JoinHandle<Result<PathBuf, String>>,
}

/// What the neural part of the window allows right now.
#[derive(Debug, PartialEq, Eq)]
struct NeuralUi {
    /// Presets, voice sliders and *Tune to my voice* are usable.
    voice_enabled: bool,
    /// Offer the download button for the chosen model.
    offer_download: bool,
    /// Say that the neural voice is loading.
    loading: bool,
    /// Masculine: the switch is greyed with [`NEURAL_FEMININE_ONLY`].
    feminine_only: bool,
}

pub const NEURAL_FEMININE_ONLY: &str = "Neural voice is feminine only";

/// The tone sliders' ranges (both directions).
const MELODY: std::ops::RangeInclusive<f32> = 0.0..=0.6;
const BREATH: std::ops::RangeInclusive<f32> = 0.0..=1.0;
const BRIGHTNESS: std::ops::RangeInclusive<f32> = -3.0..=8.0;
const CHEST: std::ops::RangeInclusive<f32> = -10.0..=6.0;
const DEESS: std::ops::RangeInclusive<f32> = 0.0..=1.0;

/// The pitch slider's range: up for Feminine, down for Masculine.
fn pitch_range(d: Direction, mode: PitchMode) -> std::ops::RangeInclusive<f32> {
    match (d, mode) {
        (Direction::Feminine, PitchMode::Target) => 150.0..=260.0,
        (Direction::Feminine, PitchMode::Semitones) => 0.0..=14.0,
        (Direction::Masculine, PitchMode::Target) => 80.0..=150.0,
        (Direction::Masculine, PitchMode::Semitones) => -14.0..=0.0,
    }
}

fn formant_range(d: Direction) -> std::ops::RangeInclusive<f32> {
    match d {
        Direction::Feminine => 1.0..=1.3,
        Direction::Masculine => 0.80..=1.0,
    }
}

fn low_formant_range(d: Direction) -> std::ops::RangeInclusive<f32> {
    match d {
        Direction::Feminine => 1.0..=1.3,
        Direction::Masculine => 0.85..=1.0,
    }
}

/// A model file just appeared: load it if the neural voice can run (on, and
/// Feminine; in Masculine it would load and never be heard).
fn reload_on_model(appeared: bool, p: &Params) -> bool {
    appeared && p.neural_on()
}

/// A formant ratio as the change it makes: "+15 %", "−13 %".
fn formant_text(v: f32) -> String {
    let pct = ((v - 1.0) * 100.0).round();
    if pct < 0.0 {
        format!("\u{2212}{:.0} %", -pct)
    } else {
        format!("+{pct:.0} %")
    }
}

/// `in_use`: the engine has a neural model running or the neural output is
/// heard; `loading`: a model load is pending. With Neural on but no model
/// yet, the Natural controls stay usable.
fn neural_ui(
    direction: Direction,
    neural: bool,
    model_present: bool,
    downloading: bool,
    in_use: bool,
    loading: bool,
) -> NeuralUi {
    if direction == Direction::Masculine {
        return NeuralUi {
            voice_enabled: true,
            offer_download: false,
            loading: false,
            feminine_only: true,
        };
    }
    NeuralUi {
        voice_enabled: !(neural && in_use),
        offer_download: neural && !model_present && !downloading,
        loading: neural && loading,
        feminine_only: false,
    }
}

const LOADING: &str = "Loading neural voice…";

fn download_progress(bytes: u64) -> String {
    format!("Downloading… {:.1} / 39 MB", bytes as f64 / 1e6)
}

/// Length of the "Tune to my voice" recording.
const CALIB_LEN: Duration = Duration::from_secs(6);

/// Watches the running engine: stream errors or a capture stream that has
/// stopped cycling (PipeWire restarted, device gone) lead to a restart with
/// growing back-off, and the user is told what happened.
struct Health {
    cycles: u64,
    last_progress: Instant,
    restart_at: Option<Instant>,
    backoff: Duration,
}

const STALL: Duration = Duration::from_secs(2);
const BACKOFF_MIN: Duration = Duration::from_secs(1);
const BACKOFF_MAX: Duration = Duration::from_secs(30);

impl Health {
    fn new() -> Self {
        Health {
            cycles: 0,
            last_progress: Instant::now(),
            restart_at: None,
            backoff: BACKOFF_MIN,
        }
    }
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::light();
    v.override_text_color = Some(TEXT);
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.extreme_bg_color = Color32::WHITE;
    v.faint_bg_color = PANEL;
    v.code_bg_color = PANEL;
    v.hyperlink_color = STRONG;
    v.warn_fg_color = STRONG;
    v.error_fg_color = STRONG;
    v.selection.bg_fill = Color32::from_gray(180);
    v.selection.stroke = Stroke::new(1.0_f32, STRONG);
    v.window_corner_radius = CornerRadius::same(16);
    v.menu_corner_radius = CornerRadius::same(12);
    v.window_stroke = Stroke::new(1.0_f32, WIDGET);
    v.slider_trailing_fill = true;
    let r = CornerRadius::same(12);
    for (w, fill) in [
        (&mut v.widgets.noninteractive, PANEL),
        (&mut v.widgets.inactive, WIDGET),
        (&mut v.widgets.hovered, HOVER),
        (&mut v.widgets.active, ACTIVE),
        (&mut v.widgets.open, HOVER),
    ] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.corner_radius = r;
        w.bg_stroke = Stroke::NONE;
        w.fg_stroke = Stroke::new(1.0_f32, TEXT);
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, WIDGET);
    v.widgets.hovered.fg_stroke = Stroke::new(1.5_f32, STRONG);
    v.widgets.active.fg_stroke = Stroke::new(2.0_f32, STRONG);
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        use egui::TextStyle::*;
        s.text_styles.insert(Body, FontId::proportional(15.0));
        s.text_styles.insert(Button, FontId::proportional(15.0));
        s.text_styles.insert(Small, FontId::proportional(12.5));
        s.text_styles.insert(Heading, FontId::proportional(22.0));
        s.text_styles.insert(Monospace, FontId::monospace(14.0));
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(14.0, 6.0);
        s.spacing.interact_size.y = 26.0;
    });
}

impl App {
    fn new(ctx: &egui::Context) -> Self {
        style(ctx);
        let (params, notice) = params::load_checked();
        let mut app = App {
            params,
            engine: None,
            error: None,
            devices: devices::list(),
            changed_at: None,
            advanced: false,
            f0_in: 0.0,
            f0_out: 0.0,
            meter_in: 0.0,
            meter_out: 0.0,
            health: Health::new(),
            notice,
            calib: None,
            calib_msg: None,
            calib_job: None,
            download: None,
            download_err: None,
            model_seen: (String::new(), false),
            bt: Default::default(),
        };
        app.model_seen = (
            app.params.neural_model.clone(),
            crate::neural::model_path(&app.params.neural_model).exists(),
        );
        app.start();
        app
    }

    fn start(&mut self) {
        self.engine = None;
        // a Bluetooth headset may have (re)connected in its music profile
        if let Err(e) = self.bt.track(self.params.input_device.as_deref()) {
            eprintln!("bluetooth: {e}");
        }
        self.health.cycles = 0;
        self.health.last_progress = Instant::now();
        self.health.restart_at = None;
        match Engine::start(&self.params) {
            Ok(e) => {
                self.engine = Some(e);
                self.error = None;
            }
            Err(e) => self.fail(e),
        }
    }

    /// Stop the engine, show why, and schedule a restart.
    fn fail(&mut self, why: String) {
        self.engine = None;
        let wait = self.health.backoff;
        self.error = Some(format!("{why} — retrying in {} s", wait.as_secs()));
        self.health.restart_at = Some(Instant::now() + wait);
        self.health.backoff = (wait * 2).min(BACKOFF_MAX);
    }

    fn check_health(&mut self) {
        if let Some(t) = self.health.restart_at {
            if Instant::now() >= t {
                self.start();
            }
            return;
        }
        let Some(e) = &self.engine else { return };
        let s = &e.shared;
        let err = s.last_error.lock().map(|m| m.clone()).unwrap_or_default();
        let broken = [&s.capture_state, &s.source_state, &s.monitor_state]
            .iter()
            .any(|st| st.load(Relaxed) == crate::pw::ffi::PW_STREAM_STATE_ERROR);
        let cycles = s.capture_cycles.load(Relaxed);
        let now = Instant::now();
        if cycles != self.health.cycles {
            self.health.cycles = cycles;
            self.health.last_progress = now;
            // running smoothly for a while: forget earlier failures
            if cycles > 48000 / 128 * 10 {
                self.health.backoff = BACKOFF_MIN;
            }
        }
        if broken || !err.is_empty() {
            let why = if err.is_empty() {
                "Audio stream error".to_string()
            } else {
                format!("Audio error: {err}")
            };
            self.fail(why);
        } else if now - self.health.last_progress > STALL {
            self.fail("No sound from the microphone".into());
        }
    }

    fn changed(&mut self) {
        self.changed_at = Some(Instant::now());
        // the quantum is baked into the streams: restart to apply it
        if self
            .engine
            .as_ref()
            .is_some_and(|e| e.quantum() != self.params.quantum)
        {
            self.start();
            return;
        }
        if !self.bt.tracks(self.params.input_device.as_deref())
            && let Err(e) = self.bt.track(self.params.input_device.as_deref())
        {
            eprintln!("bluetooth: {e}");
        }
        if let Some(e) = &mut self.engine
            && let Err(err) = e.update(&self.params)
        {
            self.fail(err);
        }
    }

    fn save_if_due(&mut self, force: bool) {
        if let Some(t) = self.changed_at
            && (force || t.elapsed() > Duration::from_millis(800))
        {
            self.changed_at = None;
            if let Err(e) = params::save(&self.params) {
                self.error = Some(format!("cannot save settings: {e}"));
            }
        }
    }

    /// Start or finish the voice calibration recording.
    fn toggle_calib(&mut self) {
        let Some(e) = &mut self.engine else {
            self.calib_msg = Some("The engine is not running".into());
            return;
        };
        if self.calib.is_some() {
            self.finish_calib();
        } else if self.calib_job.is_some() {
            self.calib_msg = Some("Still analysing…".into());
        } else {
            e.set_tap(true);
            self.calib = Some((Instant::now(), Vec::with_capacity(48000 * 7)));
            self.calib_msg = None;
        }
    }

    fn poll_calib(&mut self) {
        if self.calib_job.as_ref().is_some_and(|j| j.is_finished()) {
            let r = self.calib_job.take().unwrap().join();
            match r.unwrap_or_else(|_| Err("Voice analysis failed".into())) {
                Ok(c) => self.apply_calib(c),
                Err(m) => self.calib_msg = Some(m),
            }
        }
        let Some((t0, buf)) = &mut self.calib else {
            return;
        };
        // a restarted engine (new streams) is not recording any more
        let Some(e) = self.engine.as_mut().filter(|e| e.tap_ok()) else {
            self.calib = None;
            let mut msg = "Recording interrupted (audio restarted), try again";
            if let Some(e) = &mut self.engine {
                if e.tap_overflowed() {
                    msg = "Recording lost sound (the window was too slow), try again";
                }
                e.set_tap(false);
            }
            self.calib_msg = Some(msg.into());
            return;
        };
        e.read_tap(buf);
        if t0.elapsed() >= CALIB_LEN {
            self.finish_calib();
        }
    }

    fn finish_calib(&mut self) {
        let Some((t0, mut buf)) = self.calib.take() else {
            return;
        };
        if let Some(e) = &mut self.engine {
            e.read_tap(&mut buf);
            e.set_tap(false);
        }
        // a stalled microphone delivers less than the elapsed time
        let expected = t0.elapsed().as_secs_f32().min(CALIB_LEN.as_secs_f32()) * crate::SR;
        if (buf.len() as f32) < 0.8 * expected {
            self.calib_msg = Some("The microphone stopped sending sound, try again".into());
            return;
        }
        self.calib_msg = Some("Analysing…".into());
        let d = self.params.direction;
        self.calib_job = Some(std::thread::spawn(move || {
            crate::calib::calibrate_for(d, crate::SR, &buf)
        }));
    }

    fn apply_calib(&mut self, c: crate::calib::Calibration) {
        self.params.pitch_mode = PitchMode::Target;
        self.params.target_hz = c.target_hz.round();
        self.params.formant = (c.formant * 100.0).round() / 100.0;
        self.params.preset = "Custom".into();
        self.calib_msg = Some(format!(
            "Your voice ≈ {:.0} Hz → {:.0} Hz, formants {}",
            c.f0,
            self.params.target_hz,
            formant_text(self.params.formant)
        ));
        self.changed();
    }

    fn poll_meters(&mut self) {
        let Some(e) = &self.engine else { return };
        let s = &e.shared;
        let k = 0.25;
        let fi = s.f0_in.get();
        let fo = s.f0_out.get();
        if fi > 0.0 {
            self.f0_in = if self.f0_in > 0.0 {
                self.f0_in + k * (fi - self.f0_in)
            } else {
                fi
            };
            self.f0_out = if self.f0_out > 0.0 {
                self.f0_out + k * (fo - self.f0_out)
            } else {
                fo
            };
        } else {
            self.f0_in *= 0.0;
            self.f0_out *= 0.0;
        }
        let to_unit = |x: f32| ((lin_to_db(x) + 60.0) / 60.0).clamp(0.0, 1.0);
        let mi = to_unit(s.in_peak.get());
        let mo = to_unit(s.out_peak.get());
        self.meter_in = if mi > self.meter_in {
            mi
        } else {
            self.meter_in * 0.9 + mi * 0.1
        };
        self.meter_out = if mo > self.meter_out {
            mo
        } else {
            self.meter_out * 0.9 + mo * 0.1
        };
    }
}

impl App {
    fn start_download(&mut self) {
        if self.download.is_some() {
            return;
        }
        let n = self.params.neural_model.clone();
        let bytes = Arc::new(AtomicU64::new(0));
        let b = bytes.clone();
        let job = std::thread::spawn(move || {
            crate::neural::fetch::fetch(&n, &mut |got, _total| b.store(got, Relaxed))
        });
        self.download_err = None;
        self.download = Some(Download { bytes, job });
    }

    fn poll_download(&mut self) {
        if !self.download.as_ref().is_some_and(|d| d.job.is_finished()) {
            return;
        }
        let d = self.download.take().unwrap();
        match d
            .job
            .join()
            .unwrap_or_else(|_| Err("the download crashed".into()))
        {
            // loads it unless the window already saw the file appear (a
            // model switched away from meanwhile loads when chosen)
            Ok(_) => {
                self.watch_model();
            }
            Err(err) => self.download_err = Some(format!("Download failed: {err}")),
        }
    }
}

/// The selected model's file was missing at the last check and is there
/// now (a different selection is not an appearance: switching models loads
/// through the engine's settings update).
fn model_appeared(seen: &(String, bool), name: &str, present: bool) -> bool {
    present && seen.0 == name && !seen.1
}

impl App {
    /// Loads the selected model when its file appears (a download in this
    /// window, or `--fetch-model` while it runs). Returns whether the file
    /// is there.
    fn watch_model(&mut self) -> bool {
        let name = &self.params.neural_model;
        let present = crate::neural::model_path(name).exists();
        if reload_on_model(
            model_appeared(&self.model_seen, name, present),
            &self.params,
        ) && let Some(e) = &self.engine
        {
            e.reload_neural();
        }
        self.model_seen = (name.clone(), present);
        present
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.save_if_due(true);
    }
}

fn power_button(ui: &mut egui::Ui, on: bool) -> egui::Response {
    let d = 88.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(d), Sense::click());
    let p = ui.painter();
    let c = rect.center();
    let hover = resp.hovered();
    if on {
        p.circle_filled(
            c,
            d / 2.0,
            if hover {
                Color32::from_gray(45)
            } else {
                STRONG
            },
        );
        p.circle_stroke(
            c,
            d / 2.0 - 7.0,
            Stroke::new(1.5_f32, Color32::from_gray(90)),
        );
        p.text(
            c,
            Align2::CENTER_CENTER,
            "On",
            FontId::proportional(22.0),
            ON_STRONG,
        );
    } else {
        p.circle_filled(c, d / 2.0, if hover { HOVER } else { WIDGET });
        p.circle_stroke(
            c,
            d / 2.0 - 7.0,
            Stroke::new(1.5_f32, Color32::from_gray(175)),
        );
        p.text(
            c,
            Align2::CENTER_CENTER,
            "Off",
            FontId::proportional(22.0),
            DIM,
        );
    }
    resp
}

fn meter(ui: &mut egui::Ui, width: f32, label: &str, value: f32) {
    ui.horizontal(|ui| {
        ui.add_sized(
            [30.0, 14.0],
            egui::Label::new(RichText::new(label).small().color(DIM)),
        );
        let w = width - 38.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 8.0), Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(4), WIDGET);
        let mut fill = rect;
        fill.set_width((w * value).max(0.0));
        if value > 0.01 {
            let shade = if value > 0.95 { 0 } else { 70 };
            p.rect_filled(fill, CornerRadius::same(4), Color32::from_gray(shade));
        }
    });
}

/// Label + value on one line, full-width slider below.
fn slider(
    ui: &mut egui::Ui,
    width: f32,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    show: impl Fn(f32) -> String,
) -> bool {
    ui.horizontal(|ui| {
        ui.set_width(width);
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(show(*value)).color(DIM));
        });
    });
    ui.spacing_mut().slider_width = width - 4.0;
    ui.add(egui::Slider::new(value, range).show_value(false))
        .changed()
}

/// Small on/off switch with a label to its right.
fn switch(ui: &mut egui::Ui, width: f32, on: bool, label: &str) -> egui::Response {
    ui.horizontal(|ui| {
        let w = 36.0 + 8.0 + 92.0;
        ui.add_space(((width - w) / 2.0).max(0.0));
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(36.0, 20.0), Sense::click());
        let hover = resp.hovered();
        let p = ui.painter();
        let fill = match (on, hover) {
            (true, false) => STRONG,
            (true, true) => Color32::from_gray(45),
            (false, false) => WIDGET,
            (false, true) => HOVER,
        };
        p.rect_filled(rect, CornerRadius::same(10), fill);
        let r = rect.height() / 2.0;
        let x = if on {
            rect.right() - r
        } else {
            rect.left() + r
        };
        p.circle_filled(
            egui::pos2(x, rect.center().y),
            r - 3.0,
            if on { ON_STRONG } else { Color32::WHITE },
        );
        let l = ui.add(egui::Label::new(label).sense(Sense::click()));
        resp | l
    })
    .inner
}

fn pill(ui: &mut egui::Ui, selected: bool, text: &str, width: f32) -> egui::Response {
    let t = if selected {
        RichText::new(text).color(ON_STRONG)
    } else {
        RichText::new(text)
    };
    let b = egui::Button::new(t)
        .corner_radius(CornerRadius::same(14))
        .fill(if selected { STRONG } else { WIDGET });
    ui.add_sized([width, 28.0], b)
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(title).small().color(DIM));
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.check_health();
        self.poll_meters();
        self.poll_calib();
        self.poll_download();
        self.save_if_due(false);
        ctx.request_repaint_after(Duration::from_millis(50));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG).inner_margin(Margin::same(0)))
            .show(ctx, |ui| {
                let full = ui.available_rect_before_wrap();
                // The window may be shown in an oval drop (worst case an
                // ellipse inscribed in the window, inside its rim). A row
                // of width w fits where |y - centre| <= band(w): narrow
                // header items go high, the wide controls scroll in the
                // middle, a narrow footer sits just below them.
                let (a, b) = (full.width() * 0.5 * RIM_X, full.height() * 0.5 * RIM_Y);
                let cy = full.center().y;
                let band = |w: f32| b * (1.0 - (w * 0.5 / a).min(1.0).powi(2)).sqrt();
                let width = (full.width() * 0.62).clamp(220.0, 330.0);
                let top = cy - band(TITLE_W) + 4.0;
                let controls_bottom = cy + band(width) - 4.0;
                ui.vertical_centered(|ui| {
                    ui.add_space((top - full.top()).max(8.0));
                    ui.set_max_width(width);
                    self.header(ui, width);
                    let rest = controls_bottom - ui.cursor().top();
                    egui::ScrollArea::vertical()
                        .max_height(rest.max(60.0))
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.set_max_width(width);
                                self.controls(ui, width);
                            });
                        });
                    self.footer(ui);
                });
            });
    }
}

impl App {
    fn header(&mut self, ui: &mut egui::Ui, width: f32) {
        ui.label(RichText::new("Safyre Voice").heading().color(STRONG));
        ui.add_space(6.0);
        if power_button(ui, self.params.enabled).clicked() {
            self.params.enabled = !self.params.enabled;
            self.changed();
        }
        let status = match (&self.engine, self.params.enabled) {
            (None, _) if self.health.restart_at.is_some() => "Reconnecting…",
            (None, _) => "Not running",
            (Some(_), true) => "Your voice is live",
            (Some(_), false) => "Bypass — your own voice",
        };
        ui.label(RichText::new(status).color(DIM));
        ui.add_space(4.0);
        // the neural voice has no pitch target: its pitch is not shown
        let neural_heard = self
            .engine
            .as_ref()
            .is_some_and(|e| e.shared.neural.load(Relaxed));
        if !neural_heard {
            let pitch = if self.f0_in > 0.0 {
                format!("{:.0} Hz  →  {:.0} Hz", self.f0_in, self.f0_out)
            } else {
                "—  →  —".to_string()
            };
            ui.label(
                RichText::new(pitch)
                    .font(FontId::monospace(17.0))
                    .color(STRONG),
            );
        }
        ui.add_space(2.0);
        let mw = width * 0.85;
        meter(ui, mw, "in", self.meter_in);
        meter(ui, mw, "out", self.meter_out);
        ui.add_space(2.0);
    }

    fn controls(&mut self, ui: &mut egui::Ui, width: f32) {
        let present = self.watch_model();
        let (in_use, loading) = self.engine.as_ref().map_or((false, false), |e| {
            (
                e.neural_in_use(),
                e.neural_status().0 == crate::neural::worker::NeuralState::Loading,
            )
        });
        let state = neural_ui(
            self.params.direction,
            self.params.neural,
            present,
            self.download.is_some(),
            in_use,
            loading,
        );
        self.neural_switch(ui, width, &state);

        // Feminine | Masculine: each side keeps its own voice settings
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let w: f32 = 2.0 * 104.0 + 8.0;
            ui.add_space(((width - w) / 2.0).max(0.0));
            for (d, name) in [
                (Direction::Feminine, "Feminine"),
                (Direction::Masculine, "Masculine"),
            ] {
                if pill(ui, self.params.direction == d, name, 104.0).clicked()
                    && self.params.direction != d
                {
                    self.params.switch_direction(d);
                    // a tuning under way was for the other side
                    self.calib = None;
                    self.calib_job = None;
                    self.calib_msg = None;
                    self.changed();
                }
            }
        });

        section(ui, "PRESET");
        let mut ch = false;
        ui.add_enabled_ui(state.voice_enabled, |ui| {
            if !state.voice_enabled {
                ui.label(
                    RichText::new("The neural voice sets pitch and formants")
                        .small()
                        .color(DIM),
                );
            }
            // two centred rows (three + two) so the pills keep their width
            let pw = ((width - 2.0 * 6.0) / 3.0).min(84.0);
            for row in params::presets(self.params.direction).chunks(3) {
                ui.horizontal(|ui| {
                    let n = row.len() as f32;
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.add_space(((width - (n * pw + (n - 1.0) * 6.0)) / 2.0).max(0.0));
                    for &name in row {
                        if pill(ui, self.params.preset == name, name, pw).clicked() {
                            self.params.apply_preset(name);
                            self.changed();
                        }
                    }
                });
            }

            section(ui, "VOICE");
            ui.horizontal(|ui| {
                let w: f32 = 2.0 * 104.0 + 8.0;
                ui.add_space(((width - w) / 2.0).max(0.0));
                if pill(
                    ui,
                    self.params.pitch_mode == PitchMode::Target,
                    "Target pitch",
                    104.0,
                )
                .clicked()
                {
                    self.params.pitch_mode = PitchMode::Target;
                    ch = true;
                }
                if pill(
                    ui,
                    self.params.pitch_mode == PitchMode::Semitones,
                    "Semitones",
                    104.0,
                )
                .clicked()
                {
                    self.params.pitch_mode = PitchMode::Semitones;
                    ch = true;
                }
            });
            ui.add_space(2.0);
            let label = match &self.calib {
                Some((t0, _)) => format!(
                    "Listening… read a sentence ({} s)",
                    CALIB_LEN.saturating_sub(t0.elapsed()).as_secs() + 1
                ),
                None if self.calib_job.is_some() => "Analysing…".to_string(),
                None => "Tune to my voice".to_string(),
            };
            if pill(
                ui,
                self.calib.is_some(),
                &label,
                (2.0 * 104.0 + 8.0f32).max(width * 0.8),
            )
            .on_hover_text("Speak for a few seconds: sets pitch and formants for your voice")
            .clicked()
            {
                self.toggle_calib();
            }
            if let Some(m) = &self.calib_msg {
                ui.label(RichText::new(m).small().color(DIM));
            }
            let p = &mut self.params;
            let range = pitch_range(p.direction, p.pitch_mode);
            ch |= match p.pitch_mode {
                PitchMode::Target => slider(ui, width, "Pitch", &mut p.target_hz, range, |v| {
                    format!("{v:.0} Hz")
                }),
                PitchMode::Semitones => slider(ui, width, "Pitch", &mut p.semitones, range, |v| {
                    format!("{v:+.1} st")
                }),
            };
            let range = formant_range(p.direction);
            ch |= slider(ui, width, "Formants", &mut p.formant, range, formant_text);
            ch |= slider(ui, width, "Melody", &mut p.intonation, MELODY, |v| {
                format!("+{:.0} %", v * 100.0)
            });
        });
        let p = &mut self.params;
        ch |= slider(ui, width, "Breath", &mut p.breath, BREATH, |v| {
            format!("{:.0} %", v * 100.0)
        });
        ch |= slider(
            ui,
            width,
            "Brightness",
            &mut p.brightness_db,
            BRIGHTNESS,
            |v| format!("{v:+.1} dB"),
        );

        ui.add_space(4.0);
        let label = if self.advanced {
            "Fewer settings"
        } else {
            "More settings"
        };
        if ui
            .add(egui::Button::new(RichText::new(label).small()).frame(false))
            .clicked()
        {
            self.advanced = !self.advanced;
        }
        if self.advanced {
            let p = &mut self.params;
            ch |= ui
                .add_enabled_ui(state.voice_enabled, |ui| {
                    let range = low_formant_range(p.direction);
                    slider(
                        ui,
                        width,
                        "Low formants",
                        &mut p.low_boost,
                        range,
                        formant_text,
                    )
                })
                .inner;
            ch |= slider(ui, width, "Chest", &mut p.body_db, CHEST, |v| {
                format!("{v:+.1} dB")
            });
            ch |= slider(ui, width, "De-ess", &mut p.deess, DEESS, |v| {
                format!("{:.0} %", v * 100.0)
            });
            ch |= slider(
                ui,
                width,
                "Noise gate",
                &mut p.gate_db,
                -80.0..=-30.0,
                |v| {
                    if v <= -79.9 {
                        "off".into()
                    } else {
                        format!("{v:.0} dB")
                    }
                },
            );
            ch |= slider(ui, width, "Output", &mut p.output_db, -12.0..=12.0, |v| {
                format!("{v:+.1} dB")
            });
            ch |= ui
                .checkbox(
                    &mut p.auto_level,
                    "Auto level (quiet mics up to call volume)",
                )
                .changed();
            self.model_choice(ui, width);
        }
        if ch {
            self.params.preset = "Custom".into();
            self.changed();
        }

        section(ui, "DEVICES");
        self.devices_ui(ui, width);

        section(ui, "IN YOUR APPS");
        ui.label(
            RichText::new(format!(
                "Choose “{SOURCE_DESCRIPTION}” as the microphone\nin Discord, OBS or your browser."
            ))
            .small()
            .color(DIM),
        );
        ui.add_space(8.0);
    }

    /// The Neural voice switch with its download offer / progress /
    /// error lines.
    fn neural_switch(&mut self, ui: &mut egui::Ui, width: f32, state: &NeuralUi) {
        ui.add_space(4.0);
        if state.feminine_only {
            ui.add_enabled_ui(false, |ui| switch(ui, width, false, "Neural voice"));
            ui.label(RichText::new(NEURAL_FEMININE_ONLY).small().color(DIM));
            return;
        }
        if switch(ui, width, self.params.neural, "Neural voice").clicked() {
            self.params.neural = !self.params.neural;
            self.changed();
        }
        if !self.params.neural {
            return;
        }
        if state.loading {
            ui.label(RichText::new(LOADING).small().color(DIM));
        }
        if let Some(d) = &self.download {
            ui.label(
                RichText::new(download_progress(d.bytes.load(Relaxed)))
                    .small()
                    .color(DIM),
            );
        } else if state.offer_download
            && pill(
                ui,
                false,
                "Download neural voice (39 MB from Hugging Face)",
                width,
            )
            .clicked()
        {
            self.start_download();
        }
        if let Some(err) = &self.download_err {
            ui.label(RichText::new(err).small().color(STRONG));
        }
        // a failed swap can leave the old model playing: show the error
        // whatever the state says
        if let Some(e) = &self.engine {
            let (_, _, _, err) = e.neural_status();
            if !err.is_empty() {
                ui.label(
                    RichText::new(format!("Neural voice could not load: {err}"))
                        .small()
                        .color(STRONG),
                );
            }
        }
    }

    /// "Neural model" row in More settings: Full (llvc) / Light (llvc_nc).
    fn model_choice(&mut self, ui: &mut egui::Ui, width: f32) {
        ui.horizontal(|ui| {
            ui.set_width(width);
            ui.label("Neural model");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // right-to-left: Light first so Full ends up on the left
                for (name, label) in [("llvc_nc", "Light"), ("llvc", "Full")] {
                    if pill(ui, self.params.neural_model == name, label, 64.0).clicked()
                        && self.params.neural_model != name
                    {
                        self.params.neural_model = name.into();
                        self.download_err = None;
                        self.changed();
                    }
                }
            });
        });
    }

    fn footer(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        // the oval narrows quickly below the controls
        ui.set_max_width(FOOTER_W);
        if let Some(n) = self.notice.clone()
            && ui
                .add(egui::Label::new(RichText::new(n).small().color(DIM)).sense(Sense::click()))
                .on_hover_text("Click to dismiss")
                .clicked()
        {
            self.notice = None;
        }
        if let Some(err) = self.error.clone() {
            ui.label(RichText::new(err).small().color(STRONG));
            if ui.button("Try again").clicked() {
                self.health.backoff = BACKOFF_MIN;
                self.start();
            }
        } else if let Some(e) = &self.engine {
            let s = &e.shared;
            ui.label(
                RichText::new(format!(
                    "≈ {:.0} ms  ·  {} frames",
                    s.latency_ms(),
                    s.quantum.load(Relaxed)
                ))
                .small()
                .color(DIM),
            );
            let nq = e.neural_quantum();
            if self.params.neural_on() && nq > e.quantum() {
                ui.label(
                    RichText::new(format!(
                        "Neural voice: the audio system runs {nq} frames (asked {}), more delay",
                        e.quantum()
                    ))
                    .small()
                    .color(DIM),
                );
            }
            let (_, late, _, _) = e.neural_status();
            if late > 0 {
                ui.label(
                    RichText::new(format!("Neural voice fell behind {late}× (computer busy)"))
                        .small()
                        .color(DIM),
                );
            }
        }
    }

    fn devices_ui(&mut self, ui: &mut egui::Ui, width: f32) {
        let mut ch = false;
        let name_of = |list: &[devices::Device], n: &Option<String>, default: &str| -> String {
            match n {
                None => default.to_string(),
                Some(n) => list
                    .iter()
                    .find(|d| &d.name == n)
                    .map(|d| d.description.clone())
                    .unwrap_or_else(|| n.clone()),
            }
        };
        let cur = name_of(
            &self.devices.sources,
            &self.params.input_device,
            "Default microphone",
        );
        let resp = egui::ComboBox::from_id_salt("input")
            .width(width - 8.0)
            .selected_text(cur)
            .show_ui(ui, |ui| {
                ch |= ui
                    .selectable_value(&mut self.params.input_device, None, "Default microphone")
                    .changed();
                for d in &self.devices.sources {
                    ch |= ui
                        .selectable_value(
                            &mut self.params.input_device,
                            Some(d.name.clone()),
                            &d.description,
                        )
                        .changed();
                }
            });
        if resp.response.clicked() {
            self.devices = devices::list();
        }
        if ui
            .checkbox(&mut self.params.monitor, "Hear myself")
            .changed()
        {
            ch = true;
        }
        if self.params.monitor {
            let cur = name_of(
                &self.devices.sinks,
                &self.params.monitor_device,
                "Default output",
            );
            let resp = egui::ComboBox::from_id_salt("monitor")
                .width(width - 8.0)
                .selected_text(cur)
                .show_ui(ui, |ui| {
                    ch |= ui
                        .selectable_value(&mut self.params.monitor_device, None, "Default output")
                        .changed();
                    for d in &self.devices.sinks {
                        ch |= ui
                            .selectable_value(
                                &mut self.params.monitor_device,
                                Some(d.name.clone()),
                                &d.description,
                            )
                            .changed();
                    }
                });
            if resp.response.clicked() {
                self.devices = devices::list();
            }
            ch |= slider(
                ui,
                width,
                "Monitor volume",
                &mut self.params.monitor_db,
                -40.0..=6.0,
                |v| format!("{v:+.0} dB"),
            );
            ui.label(
                RichText::new("Use headphones to avoid feedback.")
                    .small()
                    .color(DIM),
            );
        }
        if ch {
            self.changed();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Direction;

    /// Masculine: the neural voice can't run, so nothing about it is
    /// offered and the voice controls stay usable, with the note.
    #[test]
    fn masculine_neural_is_feminine_only() {
        for neural in [false, true] {
            for present in [false, true] {
                let s = neural_ui(Direction::Masculine, neural, present, false, false, true);
                assert_eq!(
                    s,
                    NeuralUi {
                        voice_enabled: true,
                        offer_download: false,
                        loading: false,
                        feminine_only: true,
                    }
                );
            }
        }
        assert_eq!(NEURAL_FEMININE_ONLY, "Neural voice is feminine only");
    }

    #[test]
    fn slider_ranges_follow_the_direction() {
        use Direction::*;
        assert_eq!(pitch_range(Feminine, PitchMode::Target), 150.0..=260.0);
        assert_eq!(pitch_range(Feminine, PitchMode::Semitones), 0.0..=14.0);
        assert_eq!(formant_range(Feminine), 1.0..=1.3);
        assert_eq!(low_formant_range(Feminine), 1.0..=1.3);
        assert_eq!(pitch_range(Masculine, PitchMode::Target), 80.0..=150.0);
        assert_eq!(pitch_range(Masculine, PitchMode::Semitones), -14.0..=0.0);
        assert_eq!(formant_range(Masculine), 0.80..=1.0);
        assert_eq!(low_formant_range(Masculine), 0.85..=1.0);
        // every masculine preset sits inside its sliders
        for n in crate::params::PRESETS_MASC {
            let q = crate::params::preset_for(Masculine, n).unwrap();
            assert!(
                pitch_range(Masculine, PitchMode::Target).contains(&q.target_hz),
                "{n}"
            );
            assert!(
                pitch_range(Masculine, PitchMode::Semitones).contains(&q.semitones),
                "{n}"
            );
            assert!(formant_range(Masculine).contains(&q.formant), "{n}");
            assert!(low_formant_range(Masculine).contains(&q.low_boost), "{n}");
        }
    }

    /// Every preset of both directions sits inside every slider: a value
    /// outside is clamped by the slider the moment it is shown, which
    /// changes the preset and marks it Custom.
    #[test]
    fn every_preset_fits_every_slider() {
        for d in [Direction::Feminine, Direction::Masculine] {
            for n in crate::params::presets(d) {
                let q = crate::params::preset_for(d, n).unwrap();
                let fits = |r: std::ops::RangeInclusive<f32>, v: f32, what: &str| {
                    assert!(r.contains(&v), "{d:?} {n}: {what} {v} not in {r:?}")
                };
                fits(pitch_range(d, PitchMode::Target), q.target_hz, "pitch");
                fits(
                    pitch_range(d, PitchMode::Semitones),
                    q.semitones,
                    "semitones",
                );
                fits(formant_range(d), q.formant, "formants");
                fits(low_formant_range(d), q.low_boost, "low formants");
                fits(MELODY, q.intonation, "melody");
                fits(BREATH, q.breath, "breath");
                fits(BRIGHTNESS, q.brightness_db, "brightness");
                fits(CHEST, q.body_db, "chest");
                fits(DEESS, q.deess, "de-ess");
            }
        }
    }

    /// A model file appearing loads the neural voice only where it can run.
    #[test]
    fn appearing_model_loads_only_in_feminine() {
        let mut p = Params {
            neural: true,
            ..Params::default()
        };
        assert!(reload_on_model(true, &p));
        assert!(!reload_on_model(false, &p));
        p.switch_direction(Direction::Masculine);
        assert!(!reload_on_model(true, &p));
    }

    #[test]
    fn calibration_message_says_down_in_masculine() {
        assert_eq!(formant_text(0.87), "−13 %");
        assert_eq!(formant_text(1.15), "+15 %");
    }

    #[test]
    fn neural_off_keeps_voice_controls_and_offers_nothing() {
        for present in [false, true] {
            for downloading in [false, true] {
                for in_use in [false, true] {
                    for loading in [false, true] {
                        assert_eq!(
                            neural_ui(
                                Direction::Feminine,
                                false,
                                present,
                                downloading,
                                in_use,
                                loading
                            ),
                            NeuralUi {
                                voice_enabled: true,
                                offer_download: false,
                                loading: false,
                                feminine_only: false,
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn neural_on_grays_voice_only_in_use_and_offers_missing_model_once() {
        // no model yet: Natural controls usable, download offered
        let s = neural_ui(Direction::Feminine, true, false, false, false, false);
        assert!(s.voice_enabled);
        assert!(s.offer_download);
        // model running: voice controls grayed
        assert!(!neural_ui(Direction::Feminine, true, true, false, true, false).voice_enabled);
        // present model: nothing to download
        assert!(!neural_ui(Direction::Feminine, true, true, false, false, false).offer_download);
        // a download already running: no second button
        assert!(!neural_ui(Direction::Feminine, true, false, true, false, false).offer_download);
        // loading is said
        assert!(neural_ui(Direction::Feminine, true, true, false, false, true).loading);
    }

    fn test_app(p: Params) -> App {
        App {
            params: p,
            engine: None,
            error: None,
            devices: Devices::default(),
            changed_at: None,
            advanced: true,
            f0_in: 0.0,
            f0_out: 0.0,
            meter_in: 0.0,
            meter_out: 0.0,
            health: Health::new(),
            notice: None,
            calib: None,
            calib_msg: None,
            calib_job: None,
            download: None,
            download_err: None,
            model_seen: (String::new(), false),
            bt: Default::default(),
        }
    }

    /// Lay the controls out offscreen; returns every text drawn.
    fn drawn(app: &mut App) -> Vec<String> {
        let ctx = egui::Context::default();
        style(&ctx);
        let mut out = Vec::new();
        // two passes: egui sizes some widgets on the first
        for _ in 0..2 {
            let full = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.controls(ui, 300.0));
            });
            out = full
                .shapes
                .iter()
                .filter_map(|c| match &c.shape {
                    egui::Shape::Text(t) => Some(t.galley.job.text.clone()),
                    _ => None,
                })
                .collect();
        }
        out
    }

    const NOTE: &str = "The neural voice sets pitch and formants";
    const BUTTON: &str = "Download neural voice (39 MB from Hugging Face)";

    #[test]
    fn window_states_render() {
        // off: switch and model row, no note, no download offer
        let mut app = test_app(Params::default());
        let t = drawn(&mut app);
        for want in [
            "Neural voice",
            "Neural model",
            "Full",
            "Light",
            "Tune to my voice",
        ] {
            assert!(t.iter().any(|s| s == want), "{want} missing: {t:?}");
        }
        assert!(!t.iter().any(|s| s == NOTE || s == BUTTON));

        // on with a model that is not on disk: download offer, and the
        // Natural controls stay usable (no note)
        let mut app = test_app(Params {
            neural: true,
            neural_model: "no-such-model".into(),
            ..Params::default()
        });
        let t = drawn(&mut app);
        assert!(!t.iter().any(|s| s == NOTE));
        assert!(t.iter().any(|s| s == BUTTON));
        assert!(!t.iter().any(|s| s == LOADING));

        // downloading: progress instead of the button
        app.download = Some(Download {
            bytes: Arc::new(AtomicU64::new(5_000_000)),
            job: std::thread::spawn(|| Err("test".into())),
        });
        let t = drawn(&mut app);
        assert!(t.iter().any(|s| s == "Downloading… 5.0 / 39 MB"), "{t:?}");
        assert!(!t.iter().any(|s| s == BUTTON));

        // the download failed: error shown, button back
        while !app.download.as_ref().unwrap().job.is_finished() {
            std::thread::yield_now();
        }
        app.poll_download();
        let t = drawn(&mut app);
        assert!(t.iter().any(|s| s == "Download failed: test"), "{t:?}");
        assert!(t.iter().any(|s| s == BUTTON));
    }

    #[test]
    fn model_appearance() {
        let missing = ("llvc".to_string(), false);
        assert!(model_appeared(&missing, "llvc", true));
        assert!(!model_appeared(&missing, "llvc", false));
        // already there: no reload every frame
        assert!(!model_appeared(&("llvc".into(), true), "llvc", true));
        // another model chosen: the settings update loads it
        assert!(!model_appeared(&missing, "llvc_nc", true));
    }

    #[test]
    fn progress_text() {
        assert_eq!(download_progress(0), "Downloading… 0.0 / 39 MB");
        assert_eq!(download_progress(12_345_678), "Downloading… 12.3 / 39 MB");
    }
}
