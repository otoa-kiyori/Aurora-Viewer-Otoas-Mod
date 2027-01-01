//! The sea's height set by hand (local patch set), on the wind's sea
//! (water_sea.rs): how high its crests stand and how deep its troughs go, in
//! metres, whatever wind the region blows; how wide its waves are for that
//! height; and how it calms towards the land and what stands in it.
//!
//! Nothing here draws a wave of its own. The sea stays the wind's
//! (`SeaDriver`): its spectrum, its swell, its sets, its speed, its
//! shoaling, its whitecaps. The hand only chooses which sea is raised and
//! places it:
//!
//! - The heights choose the wind speed the sea is worked out for
//!   (`SeaHand::wind`): the wind that raises a sea that high. A higher sea
//!   is then longer and faster and breaks whiter by itself, as a real one.
//!   The wind keeps its own direction.
//! - `wide` makes that sea of a wind a little stronger or weaker, so its
//!   waves are longer or shorter for the same height.
//! - The sea drawn is scaled to the heights asked (`SeaHand::scale`, on the
//!   trains' amplitudes and the spectrum's scale, as the Sea panel's swell
//!   and chop are), and moved up or down by the difference between crests
//!   and troughs (`SeaHand::skew`, `Sea::home`'s z): a crest height of 0
//!   keeps the water under the still level, as the swell of the earlier
//!   local patch did. The shader and the CPU's `Sea::open` add the same
//!   shift, so what floats meets the water drawn.
//! - Near the land and what stands still in the water, the sea gives way
//!   from `calm_reach` metres out down to `calm_edge` of itself at the
//!   contact (`SeaHand::calm`, baked into the sea grid's shelter and swell
//!   reach, the viewer's scene/water_calm.rs).
//!
//! All of it off (`SeaHand::default`), the sea is upstream's to the bit.
// aurora-local-patch: sea-local-ideas-hand-file

use glam::Vec2;

/// The sliders' ranges: the heights (m), the width, the calm's distance (m)
/// and what is left at the contact.
pub const HEIGHT_RANGE: std::ops::RangeInclusive<f32> = 0.0..=10.0;
pub const WIDE_RANGE: std::ops::RangeInclusive<f32> = 0.5..=3.0;
pub const CALM_REACH_RANGE: std::ops::RangeInclusive<f32> = 0.0..=100.0;
pub const CALM_EDGE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;
pub const SPLASH_RANGE: std::ops::RangeInclusive<f32> = 0.0..=2.0;

/// The open sea's height from trough to crest over the square of the wind
/// that raises it (s²/m): its main swell in its highest set and the wind
/// sea's own height on it, as `SeaDriver::advance` builds them (some 3 m at
/// 10 m/s, 12 m at 20 m/s).
const HEIGHT_PER_WIND2: f32 = 0.03;
/// The strongest wind the hand raises a sea with (m/s).
const WIND_MAX: f32 = 45.0;
/// The most the main swell worked out is scaled up to reach the heights
/// (while the wind still eases in, or with the waves at their shortest).
/// The wind chop is never scaled up (`SeaHand::chop_scale`): what the sea
/// still lacks is the swell's (`SeaHand::swell_for`).
const SCALE_MAX: f32 = 3.0;
/// The steepest the main swell stands: its wavenumber times its amplitude
/// (π/7: a height of a seventh of its length, where water breaks), and the
/// longest it is lengthened to carry a height (m: three times the longest
/// the wind alone raises).
pub const WAVE_STEEPEST: f32 = std::f32::consts::TAU / 14.0;
pub const SWELL_LENGTHENED: f32 = 1200.0;

/// The main swell that carries amplitude `a` (m) asked of a wave of
/// wavenumber `k` (rad/m): itself while it is no steeper than a wave
/// stands; a longer one of the same height past that ("higher waves are
/// longer", as on a real sea); and at the longest, the highest that one
/// carries. Returns (k, a).
pub fn carried(k: f32, a: f32) -> (f32, f32) {
    if !k.is_finite() || !a.is_finite() || k <= 0.0 || a <= 0.0 || k * a <= WAVE_STEEPEST {
        return (k, a);
    }
    let k = (WAVE_STEEPEST / a).max(std::f32::consts::TAU / SWELL_LENGTHENED).min(k);
    (k, a.min(WAVE_STEEPEST / k))
}
/// How much higher than its mean the main swell's highest set stands
/// (`wave_set`).
pub const SET_HIGH: f32 = 1.35;
/// How long the sea takes to follow a change made by hand (s), unless the
/// "Transition time" says otherwise (`SeaHand::shift`): a slider is no
/// gust. And that time's range.
pub const SHIFT_DEFAULT: f32 = 4.0;
pub const SHIFT_RANGE: std::ops::RangeInclusive<f32> = 0.0..=10.0;

/// The sea's height set by hand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeaHand {
    /// The highest the crests stand over the still water and the deepest
    /// the troughs go under it (m). Both 0: off, the wind decides.
    pub up: f32,
    pub down: f32,
    /// How wide the waves are for their height (1: as a real sea's).
    pub wide: f32,
    /// How far from the land and from what stands in the water the sea
    /// begins to calm (m; 0: no calm of the hand's), and how much of it is
    /// left at the contact (0..1). Only with the heights set: the wind's
    /// own sea keeps its own shelter and shoaling.
    pub calm_reach: f32,
    pub calm_edge: f32,
    /// The "Transition time" (s; 0: at once): how long the sea takes to
    /// follow a change made by hand, to sink flat when it is switched off
    /// and to rise again (`Fades`). Read with the hand off too.
    pub shift: f32,
    /// The sea is switched off: it sinks to still water (`Fades`).
    pub still: bool,
    /// The switches whose change the sea crosses over smoothly instead of
    /// jumping (any value: only a change counts; the hand going on or off
    /// is one by itself).
    pub switches: u32,
}

impl Default for SeaHand {
    fn default() -> Self {
        Self::OFF
    }
}

fn within(value: f32, range: &std::ops::RangeInclusive<f32>, or: f32) -> f32 {
    if value.is_finite() {
        value.clamp(*range.start(), *range.end())
    } else {
        or
    }
}

impl SeaHand {
    /// The hand off: the wind decides, and nothing calms but the sea's own
    /// shelter (the calm waits with the values the earlier local patch
    /// saved: from 100 m out, down to still water).
    pub const OFF: Self = Self {
        up: 0.0,
        down: 0.0,
        wide: 1.0,
        calm_reach: 100.0,
        calm_edge: 0.0,
        shift: SHIFT_DEFAULT,
        still: false,
        switches: 0,
    };

    /// The values within their ranges (a bad one: its default).
    pub fn checked(self) -> Self {
        Self {
            up: within(self.up, &HEIGHT_RANGE, 0.0),
            down: within(self.down, &HEIGHT_RANGE, 0.0),
            wide: within(self.wide, &WIDE_RANGE, 1.0),
            calm_reach: within(self.calm_reach, &CALM_REACH_RANGE, 100.0),
            calm_edge: within(self.calm_edge, &CALM_EDGE_RANGE, 0.0),
            shift: within(self.shift, &SHIFT_RANGE, SHIFT_DEFAULT),
            still: self.still,
            switches: self.switches,
        }
    }

    /// The heights under the Sea panel's height `limit` (m from trough to
    /// crest; infinite: none): both scaled down together, so the sea asked
    /// is the lower one, with the wind, the lengths and the speeds of a sea
    /// that high (limited afterwards, small waves ran as fast as the big
    /// ones asked). Itself where the limit does not bind.
    pub fn under(self, limit: f32) -> Self {
        let height = self.height();
        if !limit.is_finite() || height <= limit.max(0.05) {
            return self;
        }
        let s = self.checked();
        let by = limit.max(0.05) / height;
        Self {
            up: s.up * by,
            down: s.down * by,
            ..s
        }
    }

    /// Whether the heights are set by hand.
    pub fn on(&self) -> bool {
        self.height() > 0.0
    }

    /// The height asked from trough to crest (m).
    pub fn height(&self) -> f32 {
        let s = self.checked();
        s.up + s.down
    }

    /// The wind the sea is worked out for (m/s, toward): `wind` itself with
    /// the hand off; with it on, the wind that raises a sea as high as
    /// asked, wider or narrower by `wide`, blowing the way `wind` does (or
    /// `heading`, the sea's own way, in a dead calm).
    pub fn wind(&self, wind: Vec2, heading: Vec2) -> Vec2 {
        if !self.on() {
            return wind;
        }
        let toward = wind.try_normalize().or(heading.try_normalize()).unwrap_or(Vec2::X);
        let speed = (self.height() / HEIGHT_PER_WIND2 * self.checked().wide).sqrt().min(WIND_MAX);
        toward * speed
    }

    /// How long the swell takes to follow the wind's speed (s): `natural`
    /// with the hand off.
    pub fn swell_ease(&self, natural: f32) -> f32 {
        if self.on() {
            self.checked().shift.max(0.05).min(natural)
        } else {
            natural
        }
    }

    /// What the sea worked out is scaled by, its highest crest standing
    /// `reference` m over the still water (the main swell's highest set and
    /// half the wind sea's height): 1 with the hand off.
    pub fn scale(&self, reference: f32) -> f32 {
        if !self.on() || !reference.is_finite() {
            return 1.0;
        }
        (0.5 * self.height() / reference.max(1e-3)).clamp(0.0, SCALE_MAX)
    }

    /// What the wind chop is scaled by, the whole sea being scaled by
    /// `scale`: down with it, never up. The chop's waves are short (a few
    /// metres over a short fetch): scaled up to reach a height by hand they
    /// stood metres high on a few metres' length, a field of needles (the
    /// owner's sea of 2026-12-08: three times a Chop of 573 % over 0.5 km).
    /// The Sea panel's own Chop is theirs to set, and stays.
    pub fn chop_scale(scale: f32) -> f32 {
        scale.min(1.0)
    }

    /// The main swell's amplitude (m), `swell` as scaled, the wind chop
    /// standing `chop` m over the still water: what the chop does not take
    /// of the height asked is the swell's, a long wave that carries it
    /// (and grows longer if it must: `carried`). Never lower than `swell`;
    /// `swell` itself with the hand off, or where the sea already stands
    /// as high as asked.
    pub fn swell_for(&self, swell: f32, chop: f32) -> f32 {
        if !self.on() || !chop.is_finite() || !swell.is_finite() {
            return swell;
        }
        let needed = (0.5 * self.height() - chop.max(0.0)) / SET_HIGH;
        if needed > swell * 1.001 { needed } else { swell }
    }

    /// How far the sea is moved up (down below 0), as a share of its
    /// amplitude where it is read: (up − down) / (up + down), 0 with the
    /// hand off. At −1 the crests just reach the still water.
    pub fn skew(&self) -> f32 {
        if !self.on() {
            return 0.0;
        }
        let s = self.checked();
        ((s.up - s.down) / (s.up + s.down)).clamp(-1.0, 1.0)
    }

    /// How much of the sea is left `distance` m from the nearest land or
    /// thing standing in the water: `calm_edge` at the contact, all of it
    /// from `calm_reach` out; all of it everywhere with no reach or with
    /// the heights left to the wind.
    pub fn calm(&self, distance: f32) -> f32 {
        let s = self.checked();
        if !self.on() || s.calm_reach <= 0.0 || !distance.is_finite() {
            return 1.0;
        }
        let t = (distance.max(0.0) / s.calm_reach).clamp(0.0, 1.0);
        s.calm_edge + (1.0 - s.calm_edge) * t * t * (3.0 - 2.0 * t)
    }

    /// Whether the hand calms the sea anywhere.
    pub fn calms(&self) -> bool {
        let s = self.checked();
        self.on() && s.calm_reach > 0.0 && s.calm_edge < 1.0
    }
}

/// The smooth pace of a change: 0 at 0, 1 at 1, slow at both ends (a
/// cosine, as the sky's changes).
pub fn paced(t: f32) -> f32 {
    0.5 - 0.5 * (std::f32::consts::PI * t.clamp(0.0, 1.0)).cos()
}

/// How many of the sea's values a change crosses over, and which of them
/// the sea's rise scales (its heights and its foam; not the hand's shift
/// and hold, `Sea::home`'s z and w).
const LANES: usize = 11;
const RISES: [bool; LANES] = [true, true, true, true, true, true, true, true, true, false, false];

fn lanes(sea: &crate::water_sea::Sea) -> [f32; LANES] {
    [
        sea.trains[0][3],
        sea.trains[1][3],
        sea.trains[2][3],
        sea.trains[3][3],
        sea.look[1],
        sea.look[0],
        sea.wind[3],
        sea.shore[3],
        sea.lake[1],
        sea.home[2],
        sea.home[3],
    ]
}

/// The sea's changes made smooth (`SeaDriver::advance` ends with `apply`).
/// - Switched off (`SeaHand::still`) the sea sinks to still water over the
///   transition time and rises again when switched on: `gain`, which scales
///   its heights and its foam.
/// - When a switch flips (`SeaHand::switches`, the hand going on or off),
///   the heights cross over from what they were to what they are now, over
///   the same time, instead of jumping.
///
/// Both paced by `paced`; a time of 0: at once. Sliders are not its
/// business: the sea already follows them (the wind's ease).
#[derive(Debug, Clone, Copy, Default)]
pub struct Fades {
    /// How far the sea has risen (0 flat, 1 all of it; none: not seen yet,
    /// it starts as it is asked).
    risen: Option<f32>,
    /// The switches as last seen, and the clock.
    seen: Option<(u32, bool)>,
    last: Option<f32>,
    /// The values as last given (before the rise), and the crossing under
    /// way: what it started from and how far it has gone (0..1).
    given: [f32; LANES],
    crossing: Option<([f32; LANES], f32)>,
    /// The sea as last made.
    shown: Option<crate::water_sea::Sea>,
}

impl Fades {
    /// How much of the sea stands (0..1).
    pub fn gain(&self) -> f32 {
        paced(self.risen.unwrap_or(1.0))
    }

    /// Whether a sea stands that takes time to sink: switched off, it is
    /// drawn until it is flat.
    pub fn standing(&self, hand: SeaHand) -> bool {
        hand.checked().shift > 0.0 && self.risen.is_some_and(|r| r > 0.0)
    }

    /// The sea as last made.
    pub fn shown(&self) -> Option<crate::water_sea::Sea> {
        self.shown
    }

    /// The sea is not worked out (the viewer's enhanced water is off): the
    /// next one rises from still water.
    pub fn rested(&mut self) {
        if self.risen.is_some() {
            self.risen = Some(0.0);
        }
        self.last = None;
        self.crossing = None;
    }

    /// `sea`, worked out at `time` for `hand`, following smoothly.
    pub fn apply(&mut self, time: f32, hand: SeaHand, sea: crate::water_sea::Sea) -> crate::water_sea::Sea {
        let seconds = hand.checked().shift;
        let dt = self.last.map_or(0.0, |last| (time - last).clamp(0.0, 1.0));
        let step = if seconds > 0.0 { dt / seconds } else { 1.0 };
        let fresh = self.last.is_none();
        self.last = Some(time);
        let mut now = lanes(&sea);
        // a switch flipped: from what the sea was
        let switches = (hand.switches, hand.on());
        if self.seen.is_some_and(|seen| seen != switches) && !fresh && seconds > 0.0 {
            self.crossing = Some((self.given, 0.0));
        }
        self.seen = Some(switches);
        if let Some((from, gone)) = self.crossing {
            let gone = if fresh { 1.0 } else { gone + step };
            if gone >= 1.0 {
                self.crossing = None;
            } else {
                let w = paced(gone);
                for (lane, from) in now.iter_mut().zip(from) {
                    *lane = from + (*lane - from) * w;
                }
                self.crossing = Some((from, gone));
            }
        }
        self.given = now;
        // switched off: sinking; on: rising
        let aim = if hand.still { 0.0 } else { 1.0 };
        let risen = match self.risen {
            None => aim,
            Some(r) if aim > r => (r + step).min(aim),
            Some(r) => (r - step).max(aim),
        };
        self.risen = Some(risen);
        // (nothing under way: the sea as it is, to the bit)
        if risen >= 1.0 && self.crossing.is_none() {
            self.shown = Some(sea);
            return sea;
        }
        let gain = paced(risen);
        for (lane, rises) in now.iter_mut().zip(RISES) {
            if rises {
                *lane *= gain;
            }
        }
        let mut out = sea;
        for (train, a) in out.trains.iter_mut().zip(now) {
            train[3] = a;
        }
        out.look[1] = now[4];
        out.look[0] = now[5];
        out.wind[3] = now[6];
        out.shore[3] = if sea.shore[3] > 0.0 { now[7].max(1e-4) } else { now[7] };
        out.lake[1] = now[8];
        out.home[2] = now[9];
        out.home[3] = now[10];
        self.shown = Some(out);
        out
    }
}

/// The steepest the wind chop stands as a whole: its significant height over
/// the length of its peak's waves, a seventh, where a wave breaks.
pub const CHOP_STEEPEST: f32 = 1.0 / 7.0;

/// How much of the wind chop is kept (0..1) so that no setting makes it
/// steeper than water stands: `height` its significant height as asked (m),
/// under a wind of `speed` m/s over `fetch` m, whose peak's waves are as
/// long as that wind and fetch raise them (JONSWAP,
/// `water_fft::jonswap_peak`). A short fetch raises short waves: scaled
/// high (the Sea page's chop, a strong wind) they stood as needles, each
/// popping up on its own, where a sea's short waves break and stay low.
/// 1 for every sea the wind raises by itself (theirs is a third of this).
pub fn chop_held(speed: f32, fetch: f32, height: f32) -> f32 {
    if !(height.is_finite() && speed.is_finite() && fetch.is_finite()) || height <= 0.0 {
        return 1.0;
    }
    let peak = crate::water_fft::jonswap_peak(speed, fetch);
    let length = std::f32::consts::TAU * 9.81 / (peak * peak);
    (CHOP_STEEPEST * length / height).min(1.0)
}

/// The "wave attack" of the Sea panel's hand card: `splash` (1: as the sea
/// makes it) on the foam, the spray and the crests' sharpness the Sea panel
/// already shapes (`SeaTune`): more water thrown and whiter, sharper crests
/// above 1, a softer sea below.
pub fn splash(tune: crate::water_sea::SeaTune, splash: f32) -> crate::water_sea::SeaTune {
    let s = within(splash, &SPLASH_RANGE, 1.0);
    crate::water_sea::SeaTune {
        spray: tune.spray * s,
        foam: tune.foam * (0.5 + 0.5 * s),
        choppiness: tune.choppiness * (0.85 + 0.15 * s),
        ..tune
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water_sea::{Sea, SeaDriver, SeaPoint, SeaTune};
    use std::f32::consts::TAU;

    fn hand(up: f32, down: f32) -> SeaHand {
        SeaHand {
            up,
            down,
            ..SeaHand::default()
        }
    }

    /// A sea run to rest under `wind` with `tune`.
    fn rested(tune: SeaTune, wind: Vec2) -> Sea {
        let mut driver = SeaDriver::default();
        driver.set_tune(tune);
        let mut sea = driver.advance(0.0, wind, Vec2::ZERO);
        for i in 1..=600 {
            sea = driver.advance(i as f32 * 0.1, wind, Vec2::ZERO);
        }
        sea
    }

    fn trains_only(hand: SeaHand) -> SeaTune {
        SeaTune {
            spectrum: None,
            hand,
            ..SeaTune::default()
        }
    }

    /// The highest and the lowest the open sea stands over `seconds` at a
    /// few points.
    fn extremes(sea: &Sea, seconds: usize) -> (f32, f32) {
        let at = SeaPoint::open(20.0);
        let (mut high, mut low) = (f32::MIN, f32::MAX);
        for i in 0..seconds * 10 {
            for j in 0..12 {
                let xy = Vec2::new(j as f32 * 37.0, j as f32 * 11.0);
                let z = sea.surface(xy, sea.frame[2] + i as f32 * 0.1, 4, 0.0, &at);
                high = high.max(z);
                low = low.min(z);
            }
        }
        (high, low)
    }

    #[test]
    fn off_it_leaves_the_wind_and_the_sea_alone() {
        let off = SeaHand::default();
        let wind = Vec2::new(3.0, 4.0);
        assert!(!off.on());
        assert_eq!(off.wind(wind, Vec2::X), wind);
        assert_eq!(off.scale(0.7), 1.0);
        assert_eq!(off.swell_for(0.7, 0.3), 0.7);
        // on: a chop held back leaves its height to the swell; a sea that
        // already stands as high as asked keeps its swell
        assert!((SET_HIGH * hand(2.0, 2.0).swell_for(0.2, 0.5) + 0.5 - 2.0).abs() < 1e-5);
        assert_eq!(hand(2.0, 2.0).swell_for(1.5 / SET_HIGH, 0.5), 1.5 / SET_HIGH);
        assert_eq!(hand(2.0, 2.0).swell_for(3.0, 0.5), 3.0);
        assert_eq!((SeaHand::chop_scale(0.64), SeaHand::chop_scale(3.0)), (0.64, 1.0));
        // a swell too steep for its length grows longer, then gives
        assert_eq!(carried(TAU / 400.0, 10.0), (TAU / 400.0, 10.0));
        let (k, a) = carried(TAU / 400.0, 30.0);
        assert!(a == 30.0 && k < TAU / 400.0 && k * a <= WAVE_STEEPEST + 1e-5);
        let (k, a) = carried(TAU / 60.0, 400.0);
        assert!((TAU / k - SWELL_LENGTHENED).abs() < 0.5 && a < 140.0);
        assert_eq!(off.skew(), 0.0);
        assert_eq!(off.swell_ease(90.0), 90.0);
        assert_eq!(off.calm(0.0), 1.0);
        assert_eq!(hand(1.0, 1.0).calm(0.0), 0.0);
        assert!(!off.calms());
        // the sea itself, to the bit: with the hand off the driver gives
        // what it gave before the hand
        let plain = rested(
            SeaTune {
                spectrum: None,
                ..SeaTune::default()
            },
            wind,
        );
        let with = rested(trains_only(off), wind);
        assert_eq!(bytemuck::bytes_of(&plain), bytemuck::bytes_of(&with));
        assert_eq!(with.home[2], 0.0);
        // and the tune's splash at 1 changes nothing
        assert_eq!(splash(SeaTune::default(), 1.0), SeaTune::default());
    }

    #[test]
    fn the_heights_choose_the_wind_and_keep_its_way() {
        let wind = Vec2::new(0.0, 2.0);
        let low = hand(0.5, 0.5).wind(wind, Vec2::X);
        let high = hand(3.0, 3.0).wind(wind, Vec2::X);
        assert!(high.length() > low.length() && low.length() > 2.0, "{low} {high}");
        assert!(low.normalize().abs_diff_eq(Vec2::Y, 1e-5) && high.normalize().abs_diff_eq(Vec2::Y, 1e-5));
        // a dead calm: the sea's own way
        assert!(hand(1.0, 1.0).wind(Vec2::ZERO, Vec2::X).normalize().abs_diff_eq(Vec2::X, 1e-5));
        // wider waves: a stronger wind for the same height
        let wide = SeaHand {
            wide: 2.0,
            ..hand(3.0, 3.0)
        };
        assert!(wide.wind(wind, Vec2::X).length() > high.length());
        // never a wind past the strongest
        assert!(hand(10.0, 10.0).wind(wind, Vec2::X).length() <= WIND_MAX + 1e-3);
        // under the Sea panel's height limit: the lower sea, its wind and all
        let limited = hand(10.0, 10.0).under(2.0);
        assert!((limited.height() - 2.0).abs() < 1e-5 && limited.skew() == 0.0);
        assert!(limited.wind(wind, Vec2::X).length() < high.length());
        assert_eq!(hand(1.0, 0.5).under(f32::INFINITY), hand(1.0, 0.5));
        assert_eq!(hand(1.0, 0.5).under(3.0), hand(1.0, 0.5));
        // bad values are the defaults'
        let bad = SeaHand {
            up: f32::NAN,
            down: f32::INFINITY,
            wide: f32::NAN,
            calm_reach: f32::NAN,
            calm_edge: 7.0,
            shift: f32::NAN,
            ..SeaHand::OFF
        };
        assert_eq!(bad.checked().shift, SHIFT_DEFAULT);
        assert_eq!(bad.checked().up, 0.0);
        assert_eq!(bad.checked().wide, 1.0);
        assert_eq!(bad.checked().calm_edge, 1.0);
    }

    /// The sea drawn stands as high and goes as deep as asked: the crests'
    /// highest near `up`, the troughs' lowest near `down`, each on its own.
    #[test]
    fn the_sea_reaches_the_heights_asked_each_on_its_own() {
        for (up, down) in [(1.0, 1.0), (0.5, 2.0), (2.5, 1.0), (0.0, 2.0)] {
            let sea = rested(trains_only(hand(up, down)), Vec2::new(2.0, 0.5));
            let (high, low) = extremes(&sea, 240);
            let total = up + down;
            assert!(
                (high - up).abs() < 0.3 * total && (-low - down).abs() < 0.3 * total,
                "asked {up} up {down} down, drawn {high:.2} up {:.2} down",
                -low
            );
            assert!(
                high - low > 0.6 * total && high - low < 1.3 * total,
                "{up} {down}: {:.2}",
                high - low
            );
        }
        // no crest height: the water stays under the still level (but for
        // the chop's odd crest)
        let sea = rested(trains_only(hand(0.0, 2.0)), Vec2::new(2.0, 0.5));
        assert!(extremes(&sea, 240).0 < 0.25);
        assert!((sea.home[2] + 1.0).abs() < 1e-6);
    }

    /// A higher sea is a longer one: its waves widen as the gap between
    /// crest and trough grows, and `wide` widens them further, their height
    /// staying the one asked.
    #[test]
    fn a_higher_sea_is_wider_and_wide_widens_it() {
        let wind = Vec2::new(2.0, 0.0);
        let length = |sea: &Sea| std::f32::consts::TAU / sea.trains[0][2];
        let low = rested(trains_only(hand(0.5, 0.5)), wind);
        let high = rested(trains_only(hand(2.0, 2.0)), wind);
        assert!(length(&high) > 2.0 * length(&low), "{} {}", length(&low), length(&high));
        let wider = rested(
            trains_only(SeaHand {
                wide: 2.0,
                ..hand(2.0, 2.0)
            }),
            wind,
        );
        assert!(length(&wider) > 1.5 * length(&high), "{} {}", length(&high), length(&wider));
        let (a, b) = (extremes(&high, 120), extremes(&wider, 120));
        assert!(((a.0 - a.1) - (b.0 - b.1)).abs() < 1.2, "{a:?} {b:?}");
        // and never so steep that the surface folds: k·a of the main swell
        // stays a wave's
        for sea in [&low, &high, &wider] {
            assert!(sea.trains[0][2] * sea.trains[0][3] < 0.6, "{}", sea.trains[0][2] * sea.trains[0][3]);
        }
    }

    /// Nothing drawn moves faster than a wave of its length does: every
    /// train's frequency is deep water's for its final wavenumber
    /// (ω² = g·k), at every corner of the hand's and the Sea panel's
    /// ranges, the height limit at its lowest included (limited after the
    /// wind was chosen, small waves shook at the big ones' pace: "water on
    /// top of a speaker", the owner, 2026-12-08).
    #[test]
    fn every_wave_keeps_the_pace_of_its_length() {
        for (up, down) in [(0.0, 0.0), (0.1, 0.0), (10.0, 10.0), (0.5, 3.0)] {
            for wide in [0.5, 1.0, 3.0] {
                for (swell, chop, limit) in [
                    (1.0, 1.0, f32::INFINITY),
                    (0.02, 6.0, f32::INFINITY),
                    (6.0, 6.0, 0.1),
                    (1.0, 1.0, 0.1),
                ] {
                    let set = SeaHand { wide, ..hand(up, down) }.under(limit);
                    let tune = SeaTune {
                        swell,
                        chop,
                        max_height: limit,
                        ..trains_only(set)
                    };
                    let sea = rested(tune, Vec2::new(4.0, 1.0));
                    for i in 0..sea.trains.len() {
                        let k = sea.trains[i][2];
                        assert!(
                            (sea.omega[i] * sea.omega[i] - 9.81 * k).abs() <= 1e-3 * 9.81 * k,
                            "train {i} of {up} {down} {wide} {swell} {chop} {limit}: ω {} k {k}",
                            sea.omega[i]
                        );
                    }
                    // and a sea held low is a slow, short one: its main wave
                    // no longer than the height asked makes it
                    if limit < 1.0 && up + down > 1.0 {
                        let free = rested(trains_only(SeaHand { wide, ..hand(up, down) }), Vec2::new(4.0, 1.0));
                        assert!(
                            sea.trains[0][2] > 2.0 * free.trains[0][2],
                            "{} {}",
                            sea.trains[0][2],
                            free.trains[0][2]
                        );
                    }
                }
            }
        }
    }

    /// Whatever is asked, on the hand's card or on the Sea panel, the hand
    /// adds no needles: the main swell is no steeper than a wave stands,
    /// and the chop is no higher than the Sea panel alone makes it in the
    /// same wind.
    #[test]
    fn no_setting_makes_the_hands_sea_steeper_than_water_stands() {
        let wind = Vec2::new(4.0, 1.0);
        for (up, down) in [(0.1, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0)] {
            for wide in [0.5, 1.0, 3.0] {
                for (swell, chop) in [(0.02, 6.0), (6.0, 6.0), (1.0, 1.0), (0.0, 0.0), (6.0, 0.02)] {
                    let hand = SeaHand { wide, ..hand(up, down) };
                    let tune = SeaTune {
                        swell,
                        chop,
                        ..trains_only(hand)
                    };
                    let sea = rested(tune, wind);
                    let steep = sea.trains[0][2] * sea.trains[0][3];
                    assert!(steep <= WAVE_STEEPEST * 1.001, "{up} {down} {wide} {swell} {chop}: {steep}");
                    // the same wind's sea without the hand's heights
                    let alone = rested(
                        SeaTune {
                            hand: SeaHand::OFF,
                            ..tune
                        },
                        hand.wind(wind, Vec2::X),
                    );
                    for i in 1..sea.trains.len() {
                        assert!(
                            sea.trains[i][3] <= alone.trains[i][3] * 1.001 + 1e-6,
                            "{up} {down} {wide} {swell} {chop} train {i}"
                        );
                    }
                    assert!(sea.look[1] <= alone.look[1] * 1.001 + 1e-6);
                }
            }
        }
    }

    #[test]
    fn it_calms_from_the_reach_down_to_the_edge() {
        let calm = SeaHand {
            calm_reach: 40.0,
            calm_edge: 0.25,
            ..hand(1.0, 1.0)
        };
        assert!(calm.calms());
        // the heights left to the wind: its own sea, no calm of the hand's
        let idle = SeaHand {
            up: 0.0,
            down: 0.0,
            ..calm
        };
        assert!(!idle.calms() && idle.calm(0.0) == 1.0);
        assert_eq!(calm.calm(0.0), 0.25);
        assert_eq!(calm.calm(40.0), 1.0);
        assert_eq!(calm.calm(400.0), 1.0);
        let mut last = 0.0;
        for d in 0..=40 {
            let c = calm.calm(d as f32);
            assert!(c >= last && (0.25..=1.0).contains(&c));
            last = c;
        }
        // all of it left at the edge: no calm
        assert!(!SeaHand { calm_edge: 1.0, ..calm }.calms());
    }

    #[test]
    fn the_splash_shapes_the_foam_the_spray_and_the_crests() {
        let tune = SeaTune::default();
        let more = splash(tune, 2.0);
        let less = splash(tune, 0.0);
        assert!(more.spray > tune.spray && more.foam > tune.foam && more.choppiness > tune.choppiness);
        assert!(less.spray == 0.0 && less.foam < tune.foam && less.choppiness < tune.choppiness);
        assert_eq!(splash(tune, f32::NAN), tune);
    }

    #[test]
    fn the_hands_sea_keeps_its_height_up_to_the_land_and_the_winds_does_not() {
        let wind = Vec2::new(4.0, 1.0);
        let deep = SeaPoint::open(crate::water_effects::OPEN_DEPTH);
        let shore = SeaPoint::open(0.4);
        let sea = rested(trains_only(hand(2.0, 2.0)), wind);
        assert_eq!(sea.home[3], 1.0);
        let (open, held) = (sea.local(&deep, 1.0, 1.0), sea.local(&shore, 1.0, 1.0));
        assert!(open.main > 0.5, "{}", open.main);
        assert!((held.main - open.main).abs() < 1e-4 * open.main, "{} {}", held.main, open.main);
        assert!((held.chop - open.chop).abs() < 1e-4, "{} {}", held.chop, open.chop);
        // what the sea grid leaves of it is all that holds it: half the
        // reach's shelter (a quarter, its square) leaves half the chop
        let half = sea.local(
            &SeaPoint {
                shelter: 0.25,
                ..shore.clone()
            },
            1.0,
            1.0,
        );
        assert!((half.chop - 0.5 * open.chop).abs() < 1e-4, "{} {}", half.chop, open.chop);
        // the wind's own sea: the shallows hold it, as upstream's
        let winds = rested(trains_only(SeaHand::OFF), Vec2::new(12.0, 3.0));
        assert_eq!(winds.home[3], 0.0);
        let (open, held) = (winds.local(&deep, 1.0, 1.0), winds.local(&shore, 1.0, 1.0));
        assert!(
            held.main <= 0.28 * 0.4 + 1e-5 && held.main < 0.5 * open.main,
            "{} {}",
            held.main,
            open.main
        );
    }

    #[test]
    fn no_setting_makes_the_chop_steeper_than_water_stands() {
        // every corner of the Sea page and of the hand, with the spectrum
        let wind = Vec2::new(4.0, 1.0);
        for (set, speed) in [
            (hand(10.0, 10.0), 6.0),
            (
                SeaHand {
                    wide: 3.0,
                    ..hand(10.0, 10.0)
                },
                6.0,
            ),
            (hand(0.1, 0.0), 6.0),
            (SeaHand::OFF, 24.0),
            (SeaHand::OFF, 6.0),
        ] {
            for (swell, chop) in [(0.02, 6.0), (6.0, 6.0), (1.0, 1.0), (0.02, 5.73)] {
                for fetch in [500.0, 4300.0, 50_000.0] {
                    let tune = SeaTune {
                        swell,
                        chop,
                        fetch,
                        hand: set,
                        ..SeaTune::default()
                    };
                    let mut driver = SeaDriver::default();
                    driver.set_tune(tune);
                    let toward = wind.normalize() * speed;
                    let mut sea = driver.advance(0.0, toward, Vec2::ZERO);
                    for i in 1..=40 {
                        sea = driver.advance(i as f32 * 0.5, toward, Vec2::ZERO);
                    }
                    assert!(sea.shore[3] > 0.0, "the spectrum's sea");
                    let peak = crate::water_fft::jonswap_peak(sea.wind[2], fetch);
                    let length = TAU * 9.81 / (peak * peak);
                    // (the height drawn: `Sea::shore`'s w has the scale in)
                    let height = sea.shore[3];
                    assert!(
                        height <= CHOP_STEEPEST * length * 1.02,
                        "{set:?} {speed} {swell} {chop} {fetch}: {height} m on {length} m"
                    );
                }
            }
        }
        // the wind's own seas are far under it: nothing is taken from them
        for (speed, fetch, height) in [(6.0, 50_000.0, 0.6), (24.0, 500.0, 0.3), (24.0, 50_000.0, 4.0), (45.0, 500.0, 0.5)] {
            assert_eq!(chop_held(speed, fetch, height), 1.0, "{speed} {fetch} {height}");
        }
        assert!(chop_held(24.0, 500.0, 1.6) < 0.4);
        assert_eq!(chop_held(24.0, 500.0, f32::NAN), 1.0);
    }

    /// The open sea's highest crest, each step of `seconds` at 60 a second,
    /// the hand as `at(time)` says.
    fn heights(seconds: f32, at: impl Fn(f32) -> SeaHand) -> Vec<f32> {
        let wind = Vec2::new(8.0, 2.0);
        let mut driver = SeaDriver::default();
        (0..(seconds * 60.0) as usize)
            .map(|i| {
                let t = i as f32 / 60.0;
                driver.set_tune(trains_only(at(t)));
                driver.advance(t, wind, Vec2::ZERO).wind[3]
            })
            .collect()
    }

    #[test]
    fn the_sea_sinks_flat_and_rises_again_over_the_transition_time_without_a_jump() {
        for shift in [0.5, 5.0, 10.0] {
            // off from 20 s to 40 s
            let run = heights(60.0, |t| SeaHand {
                shift,
                still: (20.0..40.0).contains(&t),
                ..SeaHand::OFF
            });
            let full = run[19 * 60];
            assert!(full > 0.05, "{full}");
            // no step is more than the pace's steepest (π/2 of the height
            // over the time), with a little for the wind's own easing
            let most = full * (std::f32::consts::FRAC_PI_2 / (shift * 60.0)) * 1.2 + 2e-3;
            for (i, pair) in run.windows(2).enumerate().skip(60) {
                assert!(
                    (pair[1] - pair[0]).abs() <= most,
                    "{shift} s: {} to {} at step {i}",
                    pair[0],
                    pair[1]
                );
            }
            // half way down at half the time, flat at its end, and back
            let at = |t: f32| run[(t * 60.0) as usize];
            assert!((at(20.0 + shift * 0.5) - 0.5 * full).abs() < 0.06 * full, "{shift}");
            assert!(at(20.0 + shift + 0.1) < 1e-4 && at(39.9) < 1e-4, "{shift}");
            assert!((at(40.0 + shift * 0.5) - 0.5 * full).abs() < 0.06 * full, "{shift}");
            assert!((at(40.0 + shift + 0.1) - full).abs() < 0.03 * full);
        }
        // a time of 0: at once
        let run = heights(30.0, |t| SeaHand {
            shift: 0.0,
            still: (10.0..20.0).contains(&t),
            ..SeaHand::OFF
        });
        assert!(
            run[10 * 60 - 1] > 0.05 && run[10 * 60] == 0.0 && run[20 * 60] > 0.05,
            "{:?}",
            &run[598..602]
        );
    }

    #[test]
    fn a_switch_crosses_over_from_the_sea_it_leaves() {
        // the hand's heights switched on at 20 s and off at 40 s: the sea
        // jumped by its scale and its shift
        for shift in [2.0, 8.0] {
            let run = heights(60.0, |t| SeaHand {
                shift,
                ..if (20.0..40.0).contains(&t) { hand(3.0, 1.0) } else { SeaHand::OFF }
            });
            let top = run.iter().copied().fold(0.0, f32::max);
            let most = top * (std::f32::consts::FRAC_PI_2 / (shift * 60.0)) * 1.5 + 0.02;
            for (i, pair) in run.windows(2).enumerate().skip(60) {
                assert!(
                    (pair[1] - pair[0]).abs() <= most,
                    "{shift} s: {} to {} at step {i}",
                    pair[0],
                    pair[1]
                );
            }
        }
        // any other switch the viewer names
        let mut fades = Fades::default();
        let sea = |a: f32| {
            let mut sea = Sea::default();
            sea.trains[0][3] = a;
            sea
        };
        for i in 0..=2 {
            assert_eq!(fades.apply(i as f32 * 0.1, SeaHand::OFF, sea(1.0)).trains[0][3], 1.0);
        }
        let flipped = SeaHand {
            switches: 1,
            ..SeaHand::OFF
        };
        let seen: Vec<f32> = (3..=50)
            .map(|i| fades.apply(i as f32 * 0.1, flipped, sea(3.0)).trains[0][3])
            .collect();
        assert!(seen[0] < 1.1, "{}", seen[0]);
        assert!(seen.windows(2).all(|p| p[1] >= p[0] && p[1] - p[0] < 0.1), "{seen:?}");
        assert!((seen[19] - 2.0).abs() < 0.1, "half way after 2 s: {}", seen[19]);
        assert_eq!(seen[47], 3.0);
        // not worked out for a while (enhanced water off): it rises from flat
        assert!(fades.standing(flipped) && !fades.standing(SeaHand { shift: 0.0, ..flipped }));
        fades.rested();
        assert_eq!(fades.apply(50.0, flipped, sea(3.0)).trains[0][3], 0.0);
        assert!(!fades.standing(flipped));
        assert_eq!(paced(0.0), 0.0);
        assert!((paced(0.5) - 0.5).abs() < 1e-6 && (paced(1.0) - 1.0).abs() < 1e-6);
    }
}
