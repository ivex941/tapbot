//! Clickpack maker: turns a raw recording of clicking (a keyboard, a mouse, ...)
//! into a ready-to-use clickpack.
//!
//! Pipeline:
//! 1. downmix + high-pass + pre-emphasis, so clicks stand out from rumble,
//! 2. short-time energy envelope (1 ms hops) in dB,
//! 3. adaptive noise floor (percentile) and onset detection with hysteresis
//!    plus a "sudden jump" rule, so fast spam on top of a decaying tail is still found,
//! 4. every onset is cut into a clip (pre-roll, decay-based end, never into the next click),
//! 5. clips are split into presses and releases (2-means clustering on loudness / brightness /
//!    length, cross-checked against the usual press-release-press-release alternation),
//! 6. clips are graded hard / regular / soft / micro (by timing, exactly like the clickbot
//!    picks sounds while playing, or by loudness),
//! 7. export as 16-bit WAV files in the folder layout the clickbot loads.
//!
//! This module has no dependencies on the game so it can be unit-tested on its own.

use std::{
    io::Write,
    path::{Path, PathBuf},
};

pub type Frame = [f32; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassifyMode {
    /// Cluster by sound, cross-checked with press/release alternation.
    Auto,
    /// 1st sound is a press, 2nd is a release, 3rd is a press, ...
    Alternating,
    /// Every sound is a click (recording of presses only).
    AllClicks,
    /// Every sound is a release (recording of releases only).
    AllReleases,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradeMode {
    /// Same rules the clickbot uses to pick sounds: by the time since the previous click.
    Timing,
    /// By loudness relative to the loudest clip.
    Loudness,
    /// Everything is a regular click/release.
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grade {
    Hard,
    Regular,
    Soft,
    Micro,
}

impl Grade {
    const fn prefix(self) -> &'static str {
        match self {
            Self::Hard => "hard",
            Self::Regular => "",
            Self::Soft => "soft",
            Self::Micro => "micro",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    /// How far above the noise floor a sound has to be to count as a click (dB).
    pub sensitivity_db: f32,
    /// Sounds closer together than this are merged (ms).
    pub min_gap_ms: f32,
    /// Audio kept before the detected onset (ms).
    pub pre_roll_ms: f32,
    /// Hard cap for the length of one clip (ms).
    pub max_len_ms: f32,
    /// Fade-out at the end of each clip (ms).
    pub fade_out_ms: f32,
    pub classify: ClassifyMode,
    pub grade: GradeMode,
    /// Scale everything so the loudest clip peaks at -1 dBFS.
    pub normalize: bool,
    /// Drop clips shorter than this (ms), usually cut-off by the next click.
    pub min_clip_ms: f32,
    /// Timing thresholds (seconds) used by `GradeMode::Timing`: hard, regular, soft.
    pub timings: (f64, f64, f64),
    /// Also extract a stretch of background noise as `noise.wav`.
    pub extract_noise: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            sensitivity_db: 14.0,
            min_gap_ms: 30.0,
            pre_roll_ms: 3.0,
            max_len_ms: 250.0,
            fade_out_ms: 10.0,
            classify: ClassifyMode::Auto,
            grade: GradeMode::Timing,
            normalize: true,
            min_clip_ms: 12.0,
            // same defaults as the clickbot (Timings::default)
            timings: (2.0, 0.15, 0.025),
            extract_noise: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Clip {
    /// First sample of the clip (including pre-roll).
    pub start: usize,
    /// One past the last sample of the clip.
    pub end: usize,
    /// Sample where the click starts.
    pub onset: usize,
    /// Peak amplitude in dBFS.
    pub peak_db: f32,
    /// `true` for a press (click), `false` for a release.
    pub is_press: bool,
    pub grade: Grade,
    /// The clip was cut short by the next click.
    pub truncated: bool,
    /// Included in the export.
    pub enabled: bool,
    // classification features
    duration_ms: f32,
    brightness: f32,
}

impl Clip {
    pub fn time_secs(&self, sample_rate: u32) -> f64 {
        self.onset as f64 / sample_rate as f64
    }

    pub fn len_ms(&self, sample_rate: u32) -> f32 {
        (self.end - self.start) as f32 * 1000.0 / sample_rate as f32
    }

    /// Folder name used inside the clickpack ("hardclicks", "releases", ...).
    pub fn folder(&self) -> String {
        format!(
            "{}{}",
            self.grade.prefix(),
            if self.is_press { "clicks" } else { "releases" }
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub sample_rate: u32,
    pub clips: Vec<Clip>,
    pub noise_floor_db: f32,
    pub threshold_db: f32,
    /// Quiet stretch (start, end) in samples usable as background noise.
    pub noise_range: Option<(usize, usize)>,
}

impl Analysis {
    pub fn presses(&self) -> usize {
        self.clips.iter().filter(|c| c.is_press).count()
    }
    pub fn releases(&self) -> usize {
        self.clips.len() - self.presses()
    }
}

#[inline]
fn to_db(amp: f32) -> f32 {
    20.0 * amp.max(1e-9).log10()
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return -120.0;
    }
    let idx = ((sorted.len() - 1) as f32 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Analyzes a recording: finds, cuts, classifies and grades the clicks.
pub fn analyze(frames: &[Frame], sample_rate: u32, p: &Params) -> Analysis {
    let sr = sample_rate.max(8000) as f32;
    let n = frames.len();
    let mut out = Analysis {
        sample_rate,
        noise_floor_db: -120.0,
        threshold_db: -120.0,
        ..Default::default()
    };
    if n < (sr * 0.05) as usize {
        return out;
    }

    // --- 1. mono, high-pass at 80 Hz, pre-emphasis --------------------------------------
    let rc = 1.0 / (2.0 * std::f32::consts::PI * 80.0);
    let a = rc / (rc + 1.0 / sr);
    let mut z = vec![0.0f32; n];
    let (mut hp_prev_y, mut hp_prev_x, mut pe_prev) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let x = 0.5 * (frames[i][0] + frames[i][1]);
        let y = a * (hp_prev_y + x - hp_prev_x);
        hp_prev_x = x;
        hp_prev_y = y;
        z[i] = y - 0.9 * pe_prev;
        pe_prev = y;
    }

    // --- 2. energy envelope, 1 ms hops with a 3 ms window ---------------------------------
    let hop = ((sr / 1000.0) as usize).max(1);
    let hops = n / hop;
    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + (z[i] as f64) * (z[i] as f64);
    }
    let win = hop * 3;
    let mut env = vec![-120.0f32; hops];
    for (k, e) in env.iter_mut().enumerate() {
        let end = (k + 1) * hop;
        let start = end.saturating_sub(win);
        let ms = (prefix[end] - prefix[start]) / (end - start) as f64;
        *e = 10.0 * (ms as f32 + 1e-12).log10();
    }

    // --- 3. noise floor + threshold -------------------------------------------------------
    let mut sorted = env.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // never let digital silence pull the floor to -infinity
    let floor = percentile(&sorted, 0.2).max(-75.0);
    let thr = (floor + p.sensitivity_db).max(-55.0);
    out.noise_floor_db = floor;
    out.threshold_db = thr;

    // --- 4. onset detection -----------------------------------------------------------------
    let min_gap = ((p.min_gap_ms / 1000.0 * sr) as usize / hop).max(1);
    let peak_win = (20 * hop.max(1)) / hop; // 20 hops = 20 ms
    let mut onsets: Vec<usize> = vec![]; // in hops
    let mut armed = true;
    let mut last_onset: Option<usize> = None;
    for k in 1..hops {
        if env[k] < thr - 3.0 {
            armed = true;
        }
        if env[k] <= thr {
            continue;
        }
        let gap_ok = last_onset.map_or(true, |l| k >= l + min_gap);
        let jump = env[k] - env[k.saturating_sub(4)];
        if gap_ok && (armed || jump > 10.0) {
            // find the loudest point soon after, then walk back to the start of the attack
            let hi = (k + peak_win).min(hops - 1);
            let mut kp = k;
            for j in k..=hi {
                if env[j] > env[kp] {
                    kp = j;
                }
            }
            let mut ks = k;
            let lo = k.saturating_sub(8);
            while ks > lo && env[ks - 1] < env[ks] && env[ks - 1] > floor + 3.0 {
                ks -= 1;
            }
            if last_onset.map_or(true, |l| ks >= l + min_gap) {
                onsets.push(ks);
                last_onset = Some(ks);
                armed = false;
            }
        }
    }

    // --- 5. cut clips -------------------------------------------------------------------------
    let pre = (p.pre_roll_ms / 1000.0 * sr) as usize;
    let max_len = (p.max_len_ms / 1000.0 * sr) as usize;
    let min_len = (p.min_clip_ms / 1000.0 * sr) as usize;
    let mut clips: Vec<Clip> = vec![];
    for (i, &kh) in onsets.iter().enumerate() {
        let onset = (kh * hop).min(n - 1);
        let start = onset.saturating_sub(pre);
        let next_start = onsets
            .get(i + 1)
            .map(|&nk| (nk * hop).saturating_sub(pre).max(start + 1));

        // decay-based end: first hop (after the peak) below the tail threshold
        let hi = (kh + (max_len / hop).max(1)).min(hops.saturating_sub(1));
        let mut kp = kh;
        for j in kh..=(kh + peak_win).min(hi) {
            if env[j] > env[kp] {
                kp = j;
            }
        }
        let tail_thr = (floor + 6.0).max(env[kp] - 35.0);
        let mut ke = hi;
        for j in kp..=hi {
            if env[j] < tail_thr {
                ke = j;
                break;
            }
        }
        let mut end = ((ke + 1) * hop).min(n).min(start + max_len.max(1));
        let mut truncated = false;
        if let Some(ns) = next_start {
            if end > ns {
                end = ns;
                truncated = true;
            }
        }
        if end <= start + min_len {
            continue; // too short to be useful
        }

        let mut peak = 0.0f32;
        for f in &frames[start..end] {
            peak = peak.max(f[0].abs()).max(f[1].abs());
        }

        // brightness: zero-crossing rate over the first 20 ms (crude spectral centroid)
        let bw = (0.02 * sr) as usize;
        let seg_end = (onset + bw).min(end);
        let mut zc = 0usize;
        let mut prev = z[onset];
        for &s in &z[onset..seg_end] {
            if (s >= 0.0) != (prev >= 0.0) {
                zc += 1;
            }
            prev = s;
        }
        let brightness = zc as f32 / ((seg_end - onset).max(1) as f32 / sr);

        clips.push(Clip {
            start,
            end,
            onset,
            peak_db: to_db(peak),
            is_press: true,
            grade: Grade::Regular,
            truncated,
            enabled: true,
            duration_ms: (end - start) as f32 * 1000.0 / sr,
            brightness,
        });
    }

    classify(&mut clips, p.classify);
    grade(&mut clips, sample_rate, p);

    // --- 6. background noise ---------------------------------------------------------------
    if p.extract_noise {
        out.noise_range = find_noise_range(&env, &clips, hop, floor, hops, sr);
    }
    out.clips = clips;
    out
}

/// Longest stretch of near-silence (at least 1 s), away from any click.
fn find_noise_range(
    env: &[f32],
    clips: &[Clip],
    hop: usize,
    floor: f32,
    hops: usize,
    sr: f32,
) -> Option<(usize, usize)> {
    let margin = hop * 150; // keep 150 ms away from every click
    let mut busy = vec![false; hops];
    for c in clips {
        let lo = c.start.saturating_sub(margin) / hop;
        let hi = ((c.end + margin) / hop).min(hops);
        for b in busy.iter_mut().take(hi).skip(lo) {
            *b = true;
        }
    }
    let quiet = |k: usize| !busy[k] && env[k] < floor + 4.0;
    let (mut best, mut cur_start) = ((0usize, 0usize), None::<usize>);
    for k in 0..=hops {
        if k < hops && quiet(k) {
            cur_start.get_or_insert(k);
        } else if let Some(s) = cur_start.take() {
            if k - s > best.1 - best.0 {
                best = (s, k);
            }
        }
    }
    let min_hops = (sr / 1000.0 * 1000.0) as usize / hop; // 1 s
    if best.1 - best.0 >= min_hops {
        let len = (best.1 - best.0).min(10_000 / 1); // at most 10 s (hops are 1 ms)
        Some((best.0 * hop, (best.0 + len) * hop))
    } else {
        None
    }
}

fn classify(clips: &mut [Clip], mode: ClassifyMode) {
    match mode {
        ClassifyMode::AllClicks => clips.iter_mut().for_each(|c| c.is_press = true),
        ClassifyMode::AllReleases => clips.iter_mut().for_each(|c| c.is_press = false),
        ClassifyMode::Alternating => {
            for (i, c) in clips.iter_mut().enumerate() {
                c.is_press = i % 2 == 0;
            }
        }
        ClassifyMode::Auto => classify_auto(clips),
    }
}

/// 2-means clustering on [peak dB, brightness, log length], then cross-checked against the
/// press-release-press-release pattern that real recordings almost always have.
fn classify_auto(clips: &mut [Clip]) {
    let n = clips.len();
    if n < 2 {
        clips.iter_mut().for_each(|c| c.is_press = true);
        return;
    }
    // features, z-score normalized
    let raw: Vec<[f32; 3]> = clips
        .iter()
        .map(|c| [c.peak_db, c.brightness, c.duration_ms.max(1.0).ln()])
        .collect();
    let mut mean = [0.0f32; 3];
    for r in &raw {
        for d in 0..3 {
            mean[d] += r[d] / n as f32;
        }
    }
    let mut sd = [0.0f32; 3];
    for r in &raw {
        for d in 0..3 {
            sd[d] += (r[d] - mean[d]).powi(2) / n as f32;
        }
    }
    let feats: Vec<[f32; 3]> = raw
        .iter()
        .map(|r| {
            let mut f = [0.0; 3];
            for d in 0..3 {
                f[d] = (r[d] - mean[d]) / sd[d].sqrt().max(1e-6);
            }
            f
        })
        .collect();

    // deterministic init: quietest and loudest clip
    let (mut lo, mut hi) = (0usize, 0usize);
    for i in 0..n {
        if clips[i].peak_db < clips[lo].peak_db {
            lo = i;
        }
        if clips[i].peak_db > clips[hi].peak_db {
            hi = i;
        }
    }
    let mut cent = [feats[hi], feats[lo]]; // 0 = loud (press), 1 = quiet (release)
    let dist = |a: &[f32; 3], b: &[f32; 3]| -> f32 { (0..3).map(|d| (a[d] - b[d]).powi(2)).sum() };
    let mut label = vec![0usize; n];
    for _ in 0..25 {
        for i in 0..n {
            label[i] = if dist(&feats[i], &cent[0]) <= dist(&feats[i], &cent[1]) {
                0
            } else {
                1
            };
        }
        for c in 0..2 {
            let members: Vec<&[f32; 3]> = (0..n).filter(|&i| label[i] == c).map(|i| &feats[i]).collect();
            if members.is_empty() {
                continue;
            }
            for d in 0..3 {
                cent[c][d] = members.iter().map(|m| m[d]).sum::<f32>() / members.len() as f32;
            }
        }
    }
    let press_label: Vec<bool> = label.iter().map(|&l| l == 0).collect();

    // Are the two clusters really different sounds, or just the natural variation of one kind?
    // (z-scoring blows tiny differences up, so judge separation in real units.)
    let mean_of = |want: bool, f: &dyn Fn(&Clip) -> f32| -> f32 {
        let v: Vec<f32> = clips
            .iter()
            .zip(&press_label)
            .filter(|(_, &l)| l == want)
            .map(|(c, _)| f(c))
            .collect();
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f32>() / v.len() as f32
        }
    };
    let ratio = |a: f32, b: f32| -> f32 {
        let (hi, lo) = (a.max(b), a.min(b).max(1e-3));
        hi / lo
    };
    let n_press = press_label.iter().filter(|&&b| b).count();
    let both_present = n_press > 0 && n_press < n;
    let separated = both_present
        && ((mean_of(true, &|c| c.peak_db) - mean_of(false, &|c| c.peak_db)).abs() >= 6.0
            || ratio(mean_of(true, &|c| c.brightness), mean_of(false, &|c| c.brightness)) >= 1.4
            || ratio(mean_of(true, &|c| c.duration_ms), mean_of(false, &|c| c.duration_ms)) >= 1.6);

    if separated {
        // The loud cluster is the press. A missing release or an extra click doesn't matter,
        // because every sound is judged on its own.
        for (c, &is_press) in clips.iter_mut().zip(&press_label) {
            c.is_press = is_press;
        }
    } else {
        // Everything sounds alike: a recording of one kind of sound (use the "alternating"
        // mode if presses and releases really do sound the same).
        clips.iter_mut().for_each(|c| c.is_press = true);
    }
}

fn grade(clips: &mut [Clip], sample_rate: u32, p: &Params) {
    match p.grade {
        GradeMode::None => clips.iter_mut().for_each(|c| c.grade = Grade::Regular),
        GradeMode::Timing => {
            let (hard, regular, soft) = p.timings;
            for kind in [true, false] {
                let mut prev: Option<f64> = None;
                for c in clips.iter_mut().filter(|c| c.is_press == kind) {
                    let t = c.time_secs(sample_rate);
                    let gap = prev.map_or(f64::INFINITY, |pt| t - pt);
                    prev = Some(t);
                    // identical to ClickType::from_time
                    c.grade = if gap > hard {
                        Grade::Hard
                    } else if gap > regular {
                        Grade::Regular
                    } else if gap > soft {
                        Grade::Soft
                    } else {
                        Grade::Micro
                    };
                }
            }
        }
        GradeMode::Loudness => {
            for kind in [true, false] {
                let max = clips
                    .iter()
                    .filter(|c| c.is_press == kind)
                    .map(|c| c.peak_db)
                    .fold(f32::MIN, f32::max);
                for c in clips.iter_mut().filter(|c| c.is_press == kind) {
                    let below = max - c.peak_db;
                    c.grade = if below < 3.0 {
                        Grade::Hard
                    } else if below < 8.0 {
                        Grade::Regular
                    } else if below < 14.0 {
                        Grade::Soft
                    } else {
                        Grade::Micro
                    };
                }
            }
        }
    }
}

/// Re-applies grading after the user flipped a clip between click and release.
pub fn regrade(analysis: &mut Analysis, p: &Params) {
    grade(&mut analysis.clips, analysis.sample_rate, p);
}

/// Gain that makes the loudest enabled clip peak at -1 dBFS (or 1.0 when disabled).
pub fn export_gain(analysis: &Analysis, p: &Params) -> f32 {
    if !p.normalize {
        return 1.0;
    }
    let max = analysis
        .clips
        .iter()
        .filter(|c| c.enabled)
        .map(|c| c.peak_db)
        .fold(f32::MIN, f32::max);
    if max <= -90.0 || max == f32::MIN {
        1.0
    } else {
        10f32.powf((-1.0 - max) / 20.0)
    }
}

/// Cuts a clip out of the recording and applies gain and fades.
pub fn render_clip(
    frames: &[Frame],
    clip: &Clip,
    sample_rate: u32,
    p: &Params,
    gain: f32,
) -> Vec<Frame> {
    let mut v: Vec<Frame> = frames[clip.start..clip.end.min(frames.len())].to_vec();
    let sr = sample_rate as f32;
    let fade_in = ((0.001 * sr) as usize).min(v.len() / 4);
    let fade_out = ((p.fade_out_ms / 1000.0 * sr) as usize).min(v.len() / 2);
    let len = v.len();
    for (i, f) in v.iter_mut().enumerate() {
        let mut g = gain;
        if i < fade_in {
            g *= i as f32 / fade_in as f32;
        }
        if fade_out > 0 && i >= len - fade_out {
            let t = (len - i) as f32 / fade_out as f32; // 1 -> 0
            g *= 0.5 - 0.5 * (std::f32::consts::PI * (1.0 - t)).cos();
        }
        f[0] = (f[0] * g).clamp(-1.0, 1.0);
        f[1] = (f[1] * g).clamp(-1.0, 1.0);
    }
    v
}

/// Writes a 16-bit stereo PCM WAV file.
pub fn write_wav(path: &Path, frames: &[Frame], sample_rate: u32) -> std::io::Result<()> {
    let data_len = (frames.len() * 4) as u32;
    let mut buf: Vec<u8> = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&2u16.to_le_bytes()); // channels
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 4).to_le_bytes()); // byte rate
    buf.extend_from_slice(&4u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for f in frames {
        for s in f {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::File::create(path)?.write_all(&buf)
}

#[derive(Debug, Default)]
pub struct ExportSummary {
    pub dir: PathBuf,
    pub files: usize,
    pub wrote_noise: bool,
}

/// Writes the clickpack to `<out_dir>/player1/<folder>/<n>.wav`
/// (plus `player1/noise.wav` when a quiet stretch was found).
pub fn export(
    frames: &[Frame],
    analysis: &Analysis,
    out_dir: &Path,
    p: &Params,
) -> std::io::Result<ExportSummary> {
    let player = out_dir.join("player1");
    std::fs::create_dir_all(&player)?;
    let gain = export_gain(analysis, p);
    let mut counters: std::collections::HashMap<String, usize> = Default::default();
    let mut summary = ExportSummary {
        dir: out_dir.to_path_buf(),
        ..Default::default()
    };
    for clip in analysis.clips.iter().filter(|c| c.enabled) {
        let folder = clip.folder();
        let dir = player.join(&folder);
        std::fs::create_dir_all(&dir)?;
        let idx = counters.entry(folder).or_insert(0);
        *idx += 1;
        let data = render_clip(frames, clip, analysis.sample_rate, p, gain);
        write_wav(&dir.join(format!("{idx:03}.wav")), &data, analysis.sample_rate)?;
        summary.files += 1;
    }
    if p.extract_noise {
        if let Some((s, e)) = analysis.noise_range {
            // short fades so the loop doesn't pop
            let mut noise: Vec<Frame> = frames[s..e.min(frames.len())].to_vec();
            let fade = (analysis.sample_rate as usize / 100).min(noise.len() / 4);
            let len = noise.len();
            for i in 0..fade {
                let g = i as f32 / fade as f32;
                noise[i][0] *= g;
                noise[i][1] *= g;
                noise[len - 1 - i][0] *= g;
                noise[len - 1 - i][1] *= g;
            }
            write_wav(&player.join("noise.wav"), &noise, analysis.sample_rate)?;
            summary.wrote_noise = true;
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        }
    }

    const SR: u32 = 44100;

    /// background noise + damped sine "clicks" at the given (time, amp, freq, decay_ms)
    fn synth(secs: f32, noise_db: f32, hits: &[(f32, f32, f32, f32)]) -> Vec<Frame> {
        let n = (secs * SR as f32) as usize;
        let mut rng = Lcg(1234);
        let na = 10f32.powf(noise_db / 20.0);
        let mut v: Vec<Frame> = (0..n)
            .map(|_| {
                let s = rng.next() * na;
                [s, s]
            })
            .collect();
        for &(t, amp, freq, decay_ms) in hits {
            let start = (t * SR as f32) as usize;
            let len = (decay_ms * 6.0 / 1000.0 * SR as f32) as usize;
            for i in 0..len {
                if start + i >= n {
                    break;
                }
                let tt = i as f32 / SR as f32;
                let env = (-tt / (decay_ms / 1000.0)).exp();
                let s = amp * env * (2.0 * std::f32::consts::PI * freq * tt).sin();
                v[start + i][0] += s;
                v[start + i][1] += s;
            }
        }
        v
    }

    fn press(t: f32) -> (f32, f32, f32, f32) {
        (t, 0.7, 1800.0, 9.0)
    }
    fn release(t: f32) -> (f32, f32, f32, f32) {
        (t, 0.2, 4200.0, 4.0)
    }

    #[test]
    fn finds_press_release_pairs() {
        // 6 presses, each followed by a release 90 ms later, spaced irregularly
        let times = [0.5f32, 1.2, 1.9, 3.5, 3.9, 5.5];
        let mut hits = vec![];
        for &t in &times {
            hits.push(press(t));
            hits.push(release(t + 0.09));
        }
        let rec = synth(7.0, -60.0, &hits);
        let a = analyze(&rec, SR, &Params::default());
        assert_eq!(a.clips.len(), 12, "clips: {:?}", a.clips.iter().map(|c| c.onset as f32 / SR as f32).collect::<Vec<_>>());
        assert_eq!(a.presses(), 6);
        assert_eq!(a.releases(), 6);
        // order must be press, release, press, release, ...
        for (i, c) in a.clips.iter().enumerate() {
            assert_eq!(c.is_press, i % 2 == 0, "clip {i}");
        }
        // onsets within 5 ms of the truth
        for (i, c) in a.clips.iter().enumerate() {
            let truth = times[i / 2] + if i % 2 == 1 { 0.09 } else { 0.0 };
            assert!((c.time_secs(SR) as f32 - truth).abs() < 0.005, "clip {i}: {} vs {truth}", c.time_secs(SR));
        }
    }

    #[test]
    fn grades_by_timing() {
        // gaps: first (hard), 3 s (hard), 0.5 s (regular), 0.08 s (soft), 0.02 s -> merged by min gap
        let hits = [press(0.5), press(3.5), press(4.0), press(4.08)];
        let rec = synth(6.0, -60.0, &hits);
        let p = Params { classify: ClassifyMode::AllClicks, ..Default::default() };
        let a = analyze(&rec, SR, &p);
        let grades: Vec<Grade> = a.clips.iter().map(|c| c.grade).collect();
        assert_eq!(grades, vec![Grade::Hard, Grade::Hard, Grade::Regular, Grade::Soft]);
        assert_eq!(a.clips[0].folder(), "hardclicks");
        assert_eq!(a.clips[2].folder(), "clicks");
        assert_eq!(a.clips[3].folder(), "softclicks");
    }

    #[test]
    fn fast_spam_is_separated() {
        // 12 clicks 45 ms apart: each click's tail overlaps the next
        let hits: Vec<_> = (0..12).map(|i| press(0.5 + i as f32 * 0.045)).collect();
        let rec = synth(2.5, -60.0, &hits);
        let p = Params { classify: ClassifyMode::AllClicks, ..Default::default() };
        let a = analyze(&rec, SR, &p);
        assert_eq!(a.clips.len(), 12);
        // clips never overlap the next click
        for w in a.clips.windows(2) {
            assert!(w[0].end <= w[1].start + 1, "{} > {}", w[0].end, w[1].start);
        }
    }

    #[test]
    fn ignores_pure_noise_and_silence() {
        let rec = synth(3.0, -50.0, &[]);
        assert!(analyze(&rec, SR, &Params::default()).clips.is_empty());
        let silent = vec![[0.0f32; 2]; SR as usize * 2];
        assert!(analyze(&silent, SR, &Params::default()).clips.is_empty());
    }

    #[test]
    fn finds_background_noise_stretch() {
        let hits = [press(0.3), release(0.4), press(0.6), release(0.7)];
        let rec = synth(5.0, -60.0, &hits);
        let a = analyze(&rec, SR, &Params::default());
        let (s, e) = a.noise_range.expect("noise range");
        assert!(s as f32 / SR as f32 > 0.8, "starts at {}", s as f32 / SR as f32);
        assert!((e - s) as f32 / SR as f32 >= 1.0);
    }

    #[test]
    fn export_writes_loadable_layout() {
        let hits = [press(0.5), release(0.6), press(2.8), release(2.9)];
        let rec = synth(5.0, -60.0, &hits);
        let a = analyze(&rec, SR, &Params::default());
        let dir = std::env::temp_dir().join("tapbot_export_test");
        let _ = std::fs::remove_dir_all(&dir);
        let s = export(&rec, &a, &dir, &Params::default()).unwrap();
        assert_eq!(s.files, 4);
        assert!(s.wrote_noise);
        assert!(dir.join("player1/hardclicks/001.wav").exists());
        assert!(dir.join("player1/hardreleases/001.wav").exists());
        assert!(dir.join("player1/noise.wav").exists());
        // valid WAV header
        let bytes = std::fs::read(dir.join("player1/hardclicks/001.wav")).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let data_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        assert_eq!(bytes.len(), 44 + data_len);
        // normalized: the loudest sample is close to -1 dBFS (32767 * 0.891)
        let mut peak = 0i16;
        for ch in bytes[44..].chunks_exact(2) {
            peak = peak.max(i16::from_le_bytes([ch[0], ch[1]]).abs());
        }
        assert!(peak > 28000 && peak < 30500, "peak {peak}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loudness_grading_and_flip() {
        let hits = [(0.5, 0.8, 1800.0, 9.0), (1.0, 0.4, 1800.0, 9.0), (1.5, 0.2, 1800.0, 9.0), (2.0, 0.05, 1800.0, 9.0)];
        let rec = synth(3.0, -60.0, &hits);
        let p = Params { classify: ClassifyMode::AllClicks, grade: GradeMode::Loudness, ..Default::default() };
        let a = analyze(&rec, SR, &p);
        let g: Vec<Grade> = a.clips.iter().map(|c| c.grade).collect();
        assert_eq!(g, vec![Grade::Hard, Grade::Regular, Grade::Soft, Grade::Micro]);
    }

    #[test]
    fn auto_without_releases_is_all_clicks() {
        let hits: Vec<_> = [0.5f32, 1.4, 2.2, 3.3, 4.0].iter().map(|&t| press(t)).collect();
        let rec = synth(5.0, -60.0, &hits);
        let a = analyze(&rec, SR, &Params::default());
        assert_eq!(a.clips.len(), 5);
        assert!(a.clips.iter().all(|c| c.is_press));
    }

    #[test]
    fn auto_survives_a_missing_release() {
        // P R P P R P R : the second press has no release, alternation is broken
        let hits = [press(0.5), release(0.6), press(1.5), press(2.5), release(2.6), press(3.5), release(3.6)];
        let rec = synth(5.0, -60.0, &hits);
        let a = analyze(&rec, SR, &Params::default());
        let kinds: Vec<bool> = a.clips.iter().map(|c| c.is_press).collect();
        assert_eq!(kinds, vec![true, false, true, true, false, true, false]);
    }

    #[test]
    fn noisy_recording() {
        let times = [0.5f32, 1.3, 2.4, 3.1, 4.2, 5.0, 5.9, 6.6];
        let mut hits = vec![];
        for &t in &times {
            hits.push(press(t));
            hits.push(release(t + 0.11));
        }
        let rec = synth(8.0, -42.0, &hits);
        let a = analyze(&rec, SR, &Params::default());
        assert_eq!(a.clips.len(), 16);
        assert_eq!(a.presses(), 8);
    }
}
