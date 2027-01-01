// aurora-local-patch: steady-own-motion
//! "Steady" movement of our avatar, for a link whose delay and loss change
//! quickly: the third choice of Preferences › Aurora › Movement.
//!
//! The keys draw a path as they are held. A report of the simulator is matched
//! to the nearest point of that path, never earlier than the last one matched:
//! near the path the report is only late, so nothing is corrected and its time
//! on the path tells the real delay. Away from it (a push, a wall, a script)
//! the path is moved onto the report, keeping what the keys asked since, and
//! the drawn avatar goes there at a bounded speed.
//!
//! Pure: the caller gives the keys' velocity (own_motion.rs's calibration),
//! the walls ahead and the simulator's extrapolated place, and adds the floor.

use glam::Vec3;
use std::collections::VecDeque;
use std::time::Instant;

/// The drawn avatar is never further ahead of the simulator's place (m).
pub const MAX_LEAD: f32 = 6.0;
/// With a key held and the circuit silent for this long, the lead grows no
/// more (s): the simulator may leave out avatar reports while the trajectory
/// holds (`AgentState::predict`), but not every packet.
pub const SILENCE: f32 = 1.5;
/// A report this near the keys' path is only late (m).
const ON_PATH: f32 = 0.6;
/// How far back of the last matched time a report may still match (s).
const BACK: f32 = 0.15;
/// The path kept: more than the longest delay (s).
const HISTORY: f32 = 5.0;
/// The longest delay believed (s).
const MAX_DELAY: f32 = 3.0;
/// Weight of one report's delay, and of its small error.
const DELAY_GAIN: f32 = 0.3;
const ERROR_GAIN: f32 = 0.5;
/// A correction longer than this is a move: drawn there at once
/// (agent.rs's CORRECTION_MAX).
const SNAP: f32 = 10.0;
/// A correction fades with this half-life (s), between these speeds (m/s).
const EASE_HALF_LIFE: f32 = 0.1;
const EASE_MIN: f32 = 0.3;
const EASE_MAX: f32 = 8.0;
/// Seconds past twice the delay before a rest report is believed without a
/// match at the end of the path.
const REST_WAIT: f32 = 0.5;
/// The simulator had the keys this long before it is said not to follow (s).
const HAD_KEYS: f32 = 0.3;
/// Below this a velocity is rest (m/s).
const STILL: f32 = 0.2;

/// One frame.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub now: Instant,
    pub dt: f32,
    /// The velocity the keys ask for, zero with none.
    pub keys: Vec3,
    /// Seconds the simulator takes to reach 90 % of it.
    pub ramp: f32,
    /// The delay to start from, until reports tell the real one (s).
    pub delay: f32,
    pub flying: bool,
    /// Seconds since the circuit last brought a packet.
    pub packet_age: f32,
    /// Something solid stands right ahead (`ahead`).
    pub blocked: bool,
    /// The simulator's place now, as extrapolated.
    pub server: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct Point {
    at: Instant,
    pos: Vec3,
    /// The velocity of the keys up to here.
    keys: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct Report {
    pos: Vec3,
    velocity: Vec3,
    at: Instant,
}

/// The drawn avatar of the Steady movement.
#[derive(Debug, Clone)]
pub struct Steady {
    /// Where the keys' path is now.
    head: Vec3,
    /// What is drawn beyond the head: a correction fading out.
    offset: Vec3,
    velocity: Vec3,
    path: VecDeque<Point>,
    /// Seconds from a key to the report that shows it.
    delay: f32,
    /// The time on the path of the last report matched.
    matched: Option<Instant>,
    report: Option<Report>,
    /// The keys of the last frame, and since when they ask that.
    keys: Vec3,
    since: Option<Instant>,
    released: Option<Instant>,
    /// When the path started, from rest.
    began: Option<Instant>,
    /// At rest with the simulator: its place is drawn.
    idle: bool,
    /// The simulator does not follow the keys (a wall, a push): its place is
    /// drawn until they change or it follows again.
    alone: bool,
    /// Where a wall stopped the path, and whether the simulator then walked
    /// past it: no walls until the keys change (a shape the viewer cannot
    /// know has no physics).
    stopped: Option<Vec3>,
    through: bool,
    server: Vec3,
    flying: bool,
}

impl Steady {
    /// At rest where the simulator has it, drawn at `drawn`.
    pub fn new(server: Vec3, drawn: Vec3) -> Self {
        let offset = drawn - server;
        Steady {
            head: server,
            offset: if offset.is_finite() && offset.length() <= SNAP {
                offset
            } else {
                Vec3::ZERO
            },
            velocity: Vec3::ZERO,
            path: VecDeque::new(),
            delay: 0.0,
            matched: None,
            report: None,
            keys: Vec3::ZERO,
            since: None,
            released: None,
            began: None,
            idle: true,
            alone: false,
            stopped: None,
            through: false,
            server,
            flying: false,
        }
    }

    /// Where to draw our avatar (before the floor under it).
    pub fn drawn(&self) -> Vec3 {
        self.head + self.offset
    }

    /// The delay measured, for the log (s).
    pub fn delay(&self) -> f32 {
        self.delay
    }

    /// Where to look for a wall while a key is held: from the drawn avatar, along
    /// the way the keys take it, this far (the body and the next steps).
    pub fn ahead(&self) -> Option<(Vec3, Vec3, f32)> {
        let way = flat(self.keys);
        let speed = way.length();
        if self.idle || self.alone || self.through || speed < STILL {
            return None;
        }
        Some((self.drawn(), way / speed, 0.35 + 0.05 * speed))
    }

    /// The region positions are relative to changed.
    pub fn shift(&mut self, delta: Vec3) {
        self.move_path(delta);
        self.server += delta;
        if let Some(stopped) = &mut self.stopped {
            *stopped += delta;
        }
        if let Some(r) = &mut self.report {
            r.pos += delta;
        }
    }

    fn move_path(&mut self, delta: Vec3) {
        self.head += delta;
        for p in &mut self.path {
            p.pos += delta;
        }
    }

    pub fn step(&mut self, f: Frame) {
        let dt = f.dt.clamp(0.0, 0.25);
        if self.delay <= 0.0 {
            self.delay = f.delay.clamp(0.05, MAX_DELAY);
        }
        self.flying = f.flying;
        let moved = f.server - self.server;
        self.server = f.server;
        let keys = if f.flying { f.keys } else { flat(f.keys) };
        if !same_way(keys, self.keys) || self.since.is_none() {
            if keys.length() < STILL {
                self.released = Some(f.now);
            } else {
                self.released = None;
                if self.idle {
                    // a new path, from where the simulator has us
                    self.idle = false;
                    self.path.clear();
                    self.path.push_back(Point {
                        at: f.now,
                        pos: self.head,
                        keys: Vec3::ZERO,
                    });
                    self.matched = Some(f.now);
                    self.began = Some(f.now);
                }
            }
            self.since = Some(f.now);
            (self.alone, self.through, self.stopped) = (false, false, None);
        }
        self.keys = keys;
        // the simulator's ramp, as a first order reaching 90 % in `ramp`
        let tau = f.ramp / std::f32::consts::LN_10;
        let k = if tau > 1e-3 { 1.0 - (-dt / tau).exp() } else { 1.0 };
        self.velocity += (keys - self.velocity) * k.clamp(0.0, 1.0);

        self.ease(dt);
        self.settle(f.now);
        if self.idle || self.alone {
            self.follow(f.server);
            return;
        }
        let mut head = self.head;
        if f.blocked {
            self.stopped.get_or_insert(head);
        } else {
            if !self.through {
                self.stopped = None;
            }
            // (a silent circuit: only as the simulator's place is carried on)
            let silent = keys.length() >= STILL && f.packet_age > SILENCE;
            head += if silent { moved } else { self.velocity * dt };
        }
        if !f.flying {
            self.offset.z += head.z - f.server.z;
            head.z = f.server.z;
        }
        let (lead, before) = (flat(head - f.server), flat(self.head - f.server));
        if lead.length() > MAX_LEAD && lead.length() > before.length() {
            let kept = f.server + lead.normalize_or_zero() * before.length().max(MAX_LEAD);
            (head.x, head.y) = (kept.x, kept.y);
        }
        self.head = head;
        self.path.push_back(Point {
            at: f.now,
            pos: head,
            keys: if f.blocked { Vec3::ZERO } else { self.velocity },
        });
        while self.path.len() > 2 && seconds(self.path[0].at, f.now) > HISTORY {
            self.path.pop_front();
        }
    }

    /// Draw the simulator's place, what differs fading out.
    fn follow(&mut self, server: Vec3) {
        self.offset += self.head - server;
        self.head = server;
        if !self.offset.is_finite() {
            self.offset = Vec3::ZERO;
        }
    }

    fn ease(&mut self, dt: f32) {
        let left = self.offset.length();
        // (a teleport by a script, a llSetPos: there at once)
        if left <= 0.0 || left > SNAP || !left.is_finite() {
            self.offset = Vec3::ZERO;
            return;
        }
        let step = (left * (1.0 - 0.5_f32.powf(dt / EASE_HALF_LIFE)))
            .max(EASE_MIN * dt)
            .min(EASE_MAX * dt);
        self.offset *= (left - step).max(0.0) / left;
    }

    /// Keys released and the simulator at rest: its place is the true one.
    fn settle(&mut self, now: Instant) {
        let Some(released) = self.released.filter(|_| !self.idle) else {
            return;
        };
        let since = seconds(released, now);
        // Only a report at rest: with the stop report lost, the extrapolation
        // runs on and the path's end is the nearer guess.
        // (at rest since the release at the end of the path; or part of the way
        // along it, once the delay is past; or wherever, after twice that: a
        // report sent before the simulator had the keys says the same)
        let moved = self.matched.zip(self.began).is_some_and(|(t, b)| seconds(b, t) > REST_WAIT);
        let stopped = self.report.is_some_and(|r| {
            r.velocity.length() < STILL
                && (since > 2.0 * self.delay + REST_WAIT
                    || r.at > released
                        && (self.matched.is_some_and(|t| t + secs(BACK) >= released) || (moved && since > self.delay + REST_WAIT)))
        });
        if stopped {
            self.idle = true;
            self.path.clear();
            self.velocity = Vec3::ZERO;
        }
    }

    /// A report of the simulator, read at `at`.
    pub fn on_report(&mut self, pos: Vec3, velocity: Vec3, at: Instant) {
        if !pos.is_finite() || !velocity.is_finite() {
            return;
        }
        self.report = Some(Report { pos, velocity, at });
        if self.idle {
            return;
        }
        if let Some(stopped) = self.stopped
            && flat(pos - stopped).dot(flat(self.keys).normalize_or_zero()) > ON_PATH
        {
            self.through = true;
        }
        if self.alone {
            let speed = self.keys.length();
            if speed >= STILL && velocity.dot(self.keys) > 0.5 * speed * speed {
                // it follows again: a new path from here
                self.alone = false;
                self.path.clear();
                self.path.push_back(Point {
                    at,
                    pos: self.head,
                    keys: self.velocity,
                });
                self.matched = Some(at);
            }
            return;
        }
        let Some(last) = self.path.back().map(|p| p.at) else {
            return;
        };
        let expected = at.checked_sub(secs(self.delay)).unwrap_or(at);
        let found = self.nearest(pos, velocity, expected);
        let time = match found {
            Some(t) => t,
            None => expected.max(self.matched.unwrap_or(expected)).min(last),
        };
        let (on_path, keys) = self.at(time);
        let mut error = pos - on_path;
        if !self.flying {
            error.z = 0.0;
        }
        // did the simulator have these keys, and not follow them?
        let before = time.checked_sub(secs(HAD_KEYS)).map_or(Vec3::ZERO, |t| self.at(t).1);
        let speed = keys.length();
        // (standing or crawling: moving another way is a turn or a push, which
        // the path is moved onto below)
        if speed > 1.0 && before.length() > 1.0 && same_way(keys, before) && velocity.length() < 0.35 * speed {
            self.alone = true;
            return;
        }
        let gain = if found.is_some() {
            if velocity.length() > 0.5 {
                let sample = seconds(time, at).clamp(0.0, MAX_DELAY);
                self.delay += DELAY_GAIN * (sample - self.delay);
            }
            ERROR_GAIN
        } else {
            1.0
        };
        self.matched = Some(time);
        let delta = error * gain;
        self.move_path(delta);
        self.offset -= delta;
        // what is before the match is done with
        while self.path.len() > 2 && self.path[1].at + secs(BACK + HAD_KEYS) < time {
            self.path.pop_front();
        }
    }

    /// The time of the path's point that best explains a report: near it, not
    /// before the last one, going the same way, and about when expected (a
    /// path that turns back or circles passes the same place twice).
    fn nearest(&self, pos: Vec3, velocity: Vec3, expected: Instant) -> Option<Instant> {
        let earliest = self.matched.and_then(|t| t.checked_sub(secs(BACK)));
        let mut best: Option<(f32, Instant)> = None;
        for (a, b) in self.path.iter().zip(self.path.iter().skip(1)) {
            if earliest.is_some_and(|t| b.at < t) {
                continue;
            }
            let (mut from, mut to, mut p) = (a.pos, b.pos, pos);
            if !self.flying {
                (from.z, to.z, p.z) = (0.0, 0.0, 0.0);
            }
            let along = to - from;
            let f = if along.length_squared() > 1e-10 {
                ((p - from).dot(along) / along.length_squared()).clamp(0.0, 1.0)
            } else {
                // standing: any of its times, the expected one
                let span = seconds(a.at, b.at);
                if span > 0.0 {
                    (signed(a.at, expected) / span).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            };
            let distance = p.distance(from + along * f);
            if distance > ON_PATH {
                continue;
            }
            let time = a.at + secs(seconds(a.at, b.at) * f);
            // never a leg walked the other way
            let way = (velocity.length() > 0.5 && b.keys.length() > 0.5).then(|| velocity.normalize().dot(b.keys.normalize()));
            if way.is_some_and(|d| d < -0.3) {
                continue;
            }
            let score = distance + 0.5 * signed(expected, time).abs() + if way.is_some_and(|d| d < 0.3) { 0.5 } else { 0.0 };
            if best.is_none_or(|(s, _)| score < s) {
                best = Some((score, time));
            }
        }
        best.map(|(_, t)| t)
    }

    /// The path's place and the keys' velocity at a time.
    fn at(&self, time: Instant) -> (Vec3, Vec3) {
        let mut previous: Option<&Point> = None;
        for p in &self.path {
            if p.at >= time {
                return match previous {
                    Some(a) => {
                        let span = seconds(a.at, p.at);
                        let f = if span > 0.0 { seconds(a.at, time) / span } else { 1.0 };
                        (a.pos.lerp(p.pos, f.clamp(0.0, 1.0)), p.keys)
                    }
                    None => (p.pos, Vec3::ZERO),
                };
            }
            previous = Some(p);
        }
        previous.map_or((self.head, Vec3::ZERO), |p| (p.pos, p.keys))
    }
}

fn flat(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, 0.0)
}

/// The same request of the keys: a speed within 25 % and a way within 25°.
fn same_way(a: Vec3, b: Vec3) -> bool {
    let (la, lb) = (a.length(), b.length());
    if la < STILL || lb < STILL {
        return la < STILL && lb < STILL;
    }
    (la - lb).abs() < 0.25 * la.max(lb) && a.dot(b) > 0.9 * la * lb
}

fn seconds(from: Instant, to: Instant) -> f32 {
    to.saturating_duration_since(from).as_secs_f32()
}

/// `to - from` in seconds, negative when `to` is the earlier.
fn signed(from: Instant, to: Instant) -> f32 {
    seconds(from, to) - seconds(to, from)
}

fn secs(s: f32) -> std::time::Duration {
    std::time::Duration::from_secs_f32(s.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn at(start: Instant, seconds: f32) -> Instant {
        start + Duration::from_secs_f32(seconds)
    }

    fn frame(now: Instant, keys: Vec3, server: Vec3) -> Frame {
        Frame {
            now,
            dt: 0.01,
            keys,
            ramp: 0.0,
            delay: 0.3,
            flying: false,
            packet_age: 0.0,
            blocked: false,
            server,
        }
    }

    #[test]
    fn a_late_report_on_the_path_corrects_nothing() {
        let start = Instant::now();
        let walk = Vec3::X * 3.2;
        let mut steady = Steady::new(Vec3::ZERO, Vec3::ZERO);
        let (mut server, mut before) = (Vec3::ZERO, 0.0);
        for n in 1..=300 {
            let t = n as f32 * 0.01;
            // a report every 0.25 s, 0.3 s late, then later and later: 1.1 s
            if n % 25 == 0 {
                let seen = if t < 2.0 { t - 0.3 } else { 1.7 + 0.2 * (t - 2.0) }.max(0.0);
                server = walk * seen;
                let velocity = if seen > 0.0 { walk } else { Vec3::ZERO };
                steady.on_report(server, velocity, at(start, t));
            }
            steady.step(frame(at(start, t), walk, server));
            let moved = steady.drawn().x - before;
            assert!((moved - 0.032).abs() < 1e-3, "t {t:.2}: moved {moved}");
            before = steady.drawn().x;
        }
        assert!(steady.delay() > 0.6, "the delay follows: {}", steady.delay());
    }

    #[test]
    fn a_push_ends_at_the_simulators_place_without_a_jump() {
        let start = Instant::now();
        let mut steady = Steady::new(Vec3::ZERO, Vec3::ZERO);
        let (mut server, mut before) = (Vec3::ZERO, Vec3::ZERO);
        for n in 1..=300 {
            let now = at(start, n as f32 * 0.01);
            if n == 50 {
                server = Vec3::Y * 4.0;
                steady.on_report(server, Vec3::ZERO, now);
            }
            steady.step(frame(now, Vec3::ZERO, server));
            assert!(steady.drawn().distance(before) <= EASE_MAX * 0.01 + 1e-4, "frame {n}: a jump");
            before = steady.drawn();
        }
        assert!(steady.drawn().distance(server) < 1e-3, "{:?}", steady.drawn());
    }
}
