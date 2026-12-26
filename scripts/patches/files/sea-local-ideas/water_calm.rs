//! The hand's sea on the sea grid (local patch set): how much of the open
//! sea is left in each cell by its distance to the nearest land or thing
//! that rises out of the waves (`aurora_render::water_sea_hand::SeaHand`).
//!
//! The sea grid (water_shelter.rs) holds what the waves read: the shelter of
//! what crosses the water and how much of the open sea's swell reaches a
//! cell. While the heights are set by hand, those two are the hand's alone:
//! the swell's reach is the share left, the shelter its square (the wind sea
//! keeps the shelter's square root, so the share itself), and `Sea::local`
//! gives the wave back what the shallows took (`Sea::home`'s w). So the
//! waves asked for reach the land and what stands in the water, climb over
//! them and fall back, as much as "Waves left at the edge" says: all of the
//! open sea's at 100%, flat at 0%.
//!
//! Only what rises out of the waves calms them. A rock, a sandbar or a
//! floor the crests go over does not: it is under the sea, which waves over
//! it as over open water. In between (its top between the calmed sea's
//! crests and the open sea's) it calms in part, so nothing switches as a
//! slider moves. On the land the sea stops a run-up's length from the
//! water, so a hollow behind the shore is not flooded.
//!
//! What stops the sea is a wall on its way (`blocked`): the waves reach the
//! land and what stands low in the water, and run over them; behind
//! something that stands from the water up to over the crests, across their
//! way, the water lies calm, and so inside a room whose walls do. A roof on
//! posts, a low wall, a deck: the sea goes through, under or over them.
//!
//! What stands in the water holds the short waves only (the wind's chop, a
//! swell under 40 m long, less of one up to 160 m: the shelter's own rule,
//! upstream's). A long swell is the whole water rising and falling, and it
//! does so up to every wall: only the land takes its height, by the share
//! left at the edge, and at the shore it still rises over the sand and
//! draws back under the still water's line (the bake reads `shares` twice:
//! with what stands in the water for the shelter, without it for the
//! swell's reach). Held near walls, the water stood as a collar round them
//! while the sea fell into its trough.
//!
//! With the heights left to the wind nothing is worked out and the grid is
//! upstream's.
// aurora-local-patch: sea-local-ideas-calm-file

use super::water_shelter::ShelterBox;
use aurora_render::water_sea_hand::SeaHand;
use glam::{Vec2, Vec3};

/// How far onto the land the sea runs (m): further for higher crests (12 m
/// for each metre of them, within these). The slope does the rest: the
/// water stops where the land is higher than what is left of the wave.
const RUNUP_PER_CREST: f32 = 12.0;
const RUNUP_RANGE: std::ops::RangeInclusive<f32> = 12.0..=48.0;

/// The run-up of the hand's sea (m).
pub fn runup(hand: SeaHand) -> f32 {
    (hand.checked().up * RUNUP_PER_CREST).clamp(*RUNUP_RANGE.start(), *RUNUP_RANGE.end())
}
/// No contact.
const FAR: f32 = 1.0e6;

/// How much of a contact something rising `rise` m over the still water
/// is (0: the sea goes over it, 1: it stands out of every wave), for the
/// hand's crests: from the crests the calmed sea leaves at a contact
/// (`calm_edge` of them) up to the open sea's.
pub fn stands_out(hand: SeaHand, rise: f32) -> f32 {
    let crest = hand.up.max(0.3);
    let low = hand.calm_edge.clamp(0.0, 1.0) * crest;
    if !rise.is_finite() {
        return 1.0;
    }
    let t = ((rise - low) / (crest - low).max(1.0e-3)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A wall narrower than this across (m) blocks nothing: the waves pass
/// round a post or a piling.
const WALL_WIDE: f32 = 2.5;
/// How far behind a wall the water lies calm, in the wall's widths, within
/// these lengths (m): the sea closes in again behind what it passes round.
const LEE_WIDTHS: f32 = 4.0;
const LEE_RANGE: std::ops::RangeInclusive<f32> = 8.0..=60.0;
/// The share of that length that lies calm in full.
const LEE_CALM: f32 = 0.4;
/// How much of a mesh's box, across, stands as a wall (its box is wider
/// than its shape).
const MESH_CORE: f32 = 0.6;

/// A mesh wider than this (m) is no wall and no room: its box says nothing
/// of its shape (a landscape, a harbour in one piece).
const MESH_WIDEST: f32 = 32.0;
/// How far a room's walls may stand from a point inside it (m).
const ROOM: f32 = 24.0;

/// The half sizes a box stands in the sea with: a prim's own, the core of a
/// mesh's; none for a mesh too wide to stand for its shape.
fn standing(b: &ShelterBox) -> Option<Vec3> {
    if !b.mesh {
        return Some(b.half);
    }
    (b.half.x.max(b.half.y) * 2.0 <= MESH_WIDEST).then(|| Vec3::new(b.half.x * MESH_CORE, b.half.y * MESH_CORE, b.half.z))
}

/// How far along the ray from `from` toward `way` (unit), within `length`,
/// the box begins (0 inside it), if it is met.
fn met(b: &ShelterBox, half: Vec3, from: Vec3, way: Vec3, length: f32) -> Option<f32> {
    let inv = b.rotation.inverse();
    let (o, d) = (inv * (from - b.center), inv * way);
    let (mut near, mut far) = (0.0f32, length);
    for axis in 0..3 {
        let (o, d, h) = (o[axis], d[axis], half[axis]);
        if d.abs() < 1e-6 {
            if o.abs() > h {
                return None;
            }
            continue;
        }
        let (a, b) = ((-h - o) / d, (h - o) / d);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    (near <= far).then_some(near)
}

/// How much of the hand's sea each of the `size`×`size` cells (`cell` m a
/// side, from `origin`) is left by the walls on its way, the sea going
/// toward `toward`: 1 in the open, 0 right behind a wall and inside a room.
/// A wall is a box at least `WALL_WIDE` across that stands, on the line
/// the sea comes along, from just over the cell's water or ground
/// (`levels`, `ground`) up to over the open sea's crests. Its calm reaches
/// some widths behind it and gives way to the sea again.
pub fn blocked(
    hand: SeaHand,
    boxes: &[ShelterBox],
    toward: Vec2,
    (origin, cell, size): (Vec2, f32, usize),
    levels: &[f32],
    ground: impl Fn(usize) -> f32,
) -> Vec<f32> {
    let mut open = vec![1.0f32; size * size];
    let Some(toward) = toward.try_normalize() else {
        return open;
    };
    if !hand.on() || levels.len() != size * size || !cell.is_finite() || cell <= 0.0 {
        return open;
    }
    let crest = hand.checked().up.max(0.3);
    let back = (-toward).extend(0.0);
    for b in boxes {
        let Some(half) = standing(b) else {
            continue;
        };
        let reach = |axis: Vec3| (0..3).map(|k| (b.rotation * Vec3::AXES[k]).dot(axis).abs() * half[k]).sum::<f32>();
        let side = Vec2::new(reach(Vec3::X), reach(Vec3::Y));
        // (across the sea's way)
        let wide = 2.0 * reach(Vec3::new(-toward.y, toward.x, 0.0));
        if !side.is_finite() || wide < WALL_WIDE {
            continue;
        }
        let lee = (wide * LEE_WIDTHS).clamp(*LEE_RANGE.start(), *LEE_RANGE.end());
        let centre = b.center.truncate();
        let (a, z) = (centre - side, centre + side);
        let lo = ((a.min(a + toward * lee) - origin) / cell).floor().max(Vec2::ZERO);
        let hi = ((z.max(z + toward * lee) - origin) / cell)
            .floor()
            .min(Vec2::splat(size as f32 - 1.0));
        if !lo.is_finite() || !hi.is_finite() || hi.cmplt(lo).any() {
            continue;
        }
        for y in lo.y as usize..=hi.y as usize {
            for x in lo.x as usize..=hi.x as usize {
                let i = y * size + x;
                let at = origin + (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) * cell;
                // from just over the water (or the ground) up to the crests
                let (foot, head) = (levels[i].max(ground(i)) + 0.3, levels[i] + crest);
                if head <= foot {
                    continue;
                }
                let (Some(low), Some(high)) = (met(b, half, at.extend(foot), back, lee), met(b, half, at.extend(head), back, lee)) else {
                    continue;
                };
                // (the wall's own cell and the one at its face keep the sea
                // and its foam: the wave breaks white on the wall)
                let behind = low.max(high);
                // (a whole cell: the grid is read between its cells, and a
                // calm cell nearer the face calmed the water in front of it)
                if behind < cell {
                    continue;
                }
                let t = ((behind / lee - LEE_CALM) / (1.0 - LEE_CALM)).clamp(0.0, 1.0);
                open[i] = open[i].min(t * t * (3.0 - 2.0 * t));
            }
        }
    }
    open
}

/// The cells of the grid (as `blocked`'s) that lie inside a room: walled in
/// all round, on eight ways, within `ROOM` m, by what stands from just over
/// the water or the ground up to over the open sea's crests (a roof is not
/// asked: a walled yard is one too; nor are the walls one box, a doorway
/// narrower than the cells' 45 degrees leaves a room closed). One side
/// open, a shed on posts, low walls: not a room. There the hand's crests
/// are kept at the still water (the bake's clearance), so the sea does not
/// come in over the floor; its troughs go on under it.
pub fn enclosed(
    hand: SeaHand,
    boxes: &[ShelterBox],
    (origin, cell, size): (Vec2, f32, usize),
    levels: &[f32],
    ground: impl Fn(usize) -> f32,
) -> Vec<bool> {
    let mut walled = vec![0u8; size * size];
    if !hand.on() || levels.len() != size * size || !cell.is_finite() || cell <= 0.0 {
        return vec![false; size * size];
    }
    let crest = hand.checked().up.max(0.3);
    let ways: [Vec3; 8] = std::array::from_fn(|k| {
        let a = k as f32 * std::f32::consts::FRAC_PI_4;
        Vec3::new(a.cos(), a.sin(), 0.0)
    });
    for b in boxes {
        let Some(half) = standing(b) else {
            continue;
        };
        let reach = |axis: Vec3| (0..3).map(|k| (b.rotation * Vec3::AXES[k]).dot(axis).abs() * half[k]).sum::<f32>();
        let side = Vec2::new(reach(Vec3::X), reach(Vec3::Y));
        if !side.is_finite() || side.max_element() * 2.0 < WALL_WIDE {
            continue;
        }
        let centre = b.center.truncate();
        let lo = ((centre - side - Vec2::splat(ROOM) - origin) / cell).floor().max(Vec2::ZERO);
        let hi = ((centre + side + Vec2::splat(ROOM) - origin) / cell)
            .floor()
            .min(Vec2::splat(size as f32 - 1.0));
        if !lo.is_finite() || !hi.is_finite() || hi.cmplt(lo).any() {
            continue;
        }
        for y in lo.y as usize..=hi.y as usize {
            for x in lo.x as usize..=hi.x as usize {
                let i = y * size + x;
                let at = origin + (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) * cell;
                let (foot, head) = (levels[i].max(ground(i)) + 0.3, levels[i] + crest);
                if head <= foot {
                    continue;
                }
                for (k, way) in ways.iter().enumerate() {
                    if walled[i] & (1 << k) == 0
                        && met(b, half, at.extend(foot), *way, ROOM).is_some()
                        && met(b, half, at.extend(head), *way, ROOM).is_some()
                    {
                        walled[i] |= 1 << k;
                    }
                }
            }
        }
    }
    walled.iter().map(|w| *w == u8::MAX).collect()
}

/// A two-pass chamfer distance over an `n`×`n` field (1 across an edge, √2
/// across a corner), from the values it holds.
fn chamfer(distance: &mut [f32], n: usize) {
    const DIAGONAL: f32 = std::f32::consts::SQRT_2;
    let at = |d: &[f32], x: i32, y: i32| {
        if x < 0 || y < 0 || x >= n as i32 || y >= n as i32 {
            FAR
        } else {
            d[y as usize * n + x as usize]
        }
    };
    for y in 0..n as i32 {
        for x in 0..n as i32 {
            let near = (at(distance, x - 1, y) + 1.0)
                .min(at(distance, x, y - 1) + 1.0)
                .min(at(distance, x - 1, y - 1) + DIAGONAL)
                .min(at(distance, x + 1, y - 1) + DIAGONAL);
            let i = y as usize * n + x as usize;
            distance[i] = distance[i].min(near);
        }
    }
    for y in (0..n as i32).rev() {
        for x in (0..n as i32).rev() {
            let near = (at(distance, x + 1, y) + 1.0)
                .min(at(distance, x, y + 1) + 1.0)
                .min(at(distance, x + 1, y + 1) + DIAGONAL)
                .min(at(distance, x - 1, y + 1) + DIAGONAL);
            let i = y as usize * n + x as usize;
            distance[i] = distance[i].min(near);
        }
    }
}

/// The share of the open sea the hand leaves in each of the `size`×`size`
/// cells of the sea grid (`cell` m a side), or none with the heights left
/// to the wind. `wet`: the water's depth over the ground in the grid with
/// its margin (`n` cells a side, `margin` on every side; land at 0 or
/// under, as high as it rises); `top`: how high what stands in the water of
/// an inner cell rises over it (m), none where nothing does.
pub fn shares(
    hand: SeaHand,
    wet: &[f32],
    n: usize,
    margin: usize,
    size: usize,
    cell: f32,
    top: impl Fn(usize) -> Option<f32>,
) -> Option<Vec<f32>> {
    if !hand.on() || wet.len() != n * n || n != size + 2 * margin || !cell.is_finite() || cell <= 0.0 {
        return None;
    }
    let inner = |i: usize| (i / size + margin) * n + i % size + margin;
    // a contact that stands out of the waves in part is one further away:
    // by as much of the calm's reach as it does not stand out
    let reach = hand.calm_reach.max(0.0) / cell;
    let from = |stands: f32| if stands > 0.0 { (1.0 - stands) * reach } else { FAR };
    let mut distance: Vec<f32> = wet
        .iter()
        .map(|d| if *d <= 0.0 { from(stands_out(hand, -*d)) } else { FAR })
        .collect();
    for i in 0..size * size {
        if let Some(rise) = top(i) {
            let at = inner(i);
            distance[at] = distance[at].min(from(stands_out(hand, rise)));
        }
    }
    chamfer(&mut distance, n);
    // how far onto the land: from the nearest water
    let mut inland: Vec<f32> = wet.iter().map(|d| if *d > 0.0 { 0.0 } else { FAR }).collect();
    chamfer(&mut inland, n);
    Some(
        (0..size * size)
            .map(|i| {
                let t = (inland[inner(i)] * cell / runup(hand)).clamp(0.0, 1.0);
                let ashore = 1.0 - t * t * (3.0 - 2.0 * t);
                let calm = if hand.calms() { hand.calm(distance[inner(i)] * cell) } else { 1.0 };
                calm * ashore
            })
            .collect(),
    )
}

/// The cells of `rooms` (a grid `size` wide) with a room all round them
/// too: where the sea is held flat. The grid is read between its cells, so
/// a held cell lowers the sea up to a cell away: held up to a room's walls,
/// it cleared a square of flat water without a whitecap all round the room,
/// the side the waves come from included (the human, 2026-12-08). A room
/// under three cells across has no such cell, and keeps the sea's surface
/// inside.
pub fn cores(rooms: &[bool], size: usize) -> Vec<bool> {
    (0..rooms.len())
        .map(|i| {
            let (x, y) = (i % size.max(1), i / size.max(1));
            x > 0
                && y > 0
                && x + 1 < size
                && (y + 2) * size <= rooms.len()
                && (y - 1..=y + 1).all(|v| (x - 1..=x + 1).all(|u| rooms.get(v * size + u).copied().unwrap_or(false)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_middle_of_a_room_is_held_flat() {
        let size = 6;
        let mut rooms = vec![false; size * size];
        for y in 1..4 {
            for x in 1..4 {
                rooms[y * size + x] = true;
            }
        }
        // a room of two cells too
        rooms[4 * size + 4] = true;
        rooms[4 * size + 5] = true;
        let held = cores(&rooms, size);
        assert_eq!(held.iter().filter(|&&h| h).count(), 1);
        assert!(held[2 * size + 2]);
        assert!(cores(&[], 0).is_empty());
    }

    const SIZE: usize = 16;
    const MARGIN: usize = 4;
    const N: usize = SIZE + 2 * MARGIN;

    fn hand(reach: f32, edge: f32) -> SeaHand {
        SeaHand {
            up: 1.0,
            down: 1.0,
            calm_reach: reach,
            calm_edge: edge,
            ..SeaHand::default()
        }
    }

    /// Open water with land `rise` m high over the columns left of `shore`
    /// (grid columns, margin included).
    fn coast(shore: usize, rise: f32) -> Vec<f32> {
        (0..N * N).map(|i| if i % N < shore { -rise } else { 20.0 }).collect()
    }

    #[test]
    fn the_winds_sea_leaves_the_grid_alone_and_the_hands_without_a_calm_is_open() {
        let wet = coast(6, 30.0);
        assert!(shares(SeaHand::default(), &wet, N, MARGIN, SIZE, 4.0, |_| None).is_none());
        assert!(shares(hand(20.0, 0.0), &wet[1..], N, MARGIN, SIZE, 4.0, |_| None).is_none());
        // no calm asked: all of the sea, up to the land and a run-up onto it
        for hand in [hand(0.0, 0.5), hand(20.0, 1.0)] {
            let shares = shares(hand, &wet, N, MARGIN, SIZE, 4.0, |_| None).expect("the hand's");
            let row = &shares[5 * SIZE..6 * SIZE];
            assert!(row[2..].iter().all(|s| *s == 1.0), "{row:?}");
            assert!(row[1] > 0.5 && row[1] < 1.0 && row[0] < row[1], "{row:?}");
        }
        // far inland: none
        let wet = coast(MARGIN + 8, 30.0);
        let shares = shares(hand(0.0, 0.5), &wet, N, MARGIN, SIZE, 4.0, |_| None).expect("the hand's");
        assert_eq!(shares[5 * SIZE], 0.0);
        assert_eq!(shares[5 * SIZE + 4], 0.0);
    }

    #[test]
    fn the_sea_gives_way_towards_land_that_stands_out_of_it() {
        // high land up to the inner grid's third column: its cells further
        // right lie 4 m apart
        let wet = coast(MARGIN + 2, 30.0);
        let shares = shares(hand(24.0, 0.2), &wet, N, MARGIN, SIZE, 4.0, |_| None).expect("a calm");
        let row = &shares[5 * SIZE..6 * SIZE];
        // at the land's edge: the share left at the contact, less ashore
        assert!((row[1] - 0.2 * 0.740_740_7).abs() < 1.0e-3, "{row:?}");
        assert!(row[0] < row[1]);
        // then more of the sea each cell out, all of it from the reach on
        for x in 1..SIZE - 1 {
            assert!(row[x + 1] >= row[x], "{row:?}");
        }
        assert!(row[2] > 0.2 && row[2] < 0.5, "{row:?}");
        assert_eq!(row[1 + 6], 1.0, "{row:?}");
        assert_eq!(row[SIZE - 1], 1.0);
    }

    #[test]
    fn what_the_waves_go_over_does_not_calm_them() {
        // crests of 1 m, a fifth of them left at a contact: what rises
        // under 0.2 m is under the sea, over 1 m out of it
        let h = hand(24.0, 0.2);
        assert_eq!(stands_out(h, -2.0), 0.0);
        assert_eq!(stands_out(h, 0.2), 0.0);
        assert_eq!(stands_out(h, 1.0), 1.0);
        assert_eq!(stands_out(h, 40.0), 1.0);
        let half = stands_out(h, 0.6);
        assert!((half - 0.5).abs() < 1.0e-4);
        assert!(stands_out(h, 0.4) < half && stands_out(h, 0.8) > half);
        // a sandbar the crests go over: the sea beside it is the open sea's
        let low = shares(h, &coast(MARGIN + 2, 0.1), N, MARGIN, SIZE, 4.0, |_| None).expect("the hand's");
        assert_eq!(low[5 * SIZE + 2], 1.0);
        // one half out of the waves calms in part, one out of them in full
        let mid = shares(h, &coast(MARGIN + 2, 0.6), N, MARGIN, SIZE, 4.0, |_| None).expect("the hand's");
        let high = shares(h, &coast(MARGIN + 2, 30.0), N, MARGIN, SIZE, 4.0, |_| None).expect("the hand's");
        assert!(
            high[5 * SIZE + 2] < mid[5 * SIZE + 2] && mid[5 * SIZE + 2] < 1.0,
            "{} {}",
            high[5 * SIZE + 2],
            mid[5 * SIZE + 2]
        );
        // the same for what stands in the water: a sunken box, one awash,
        // a post
        let open = vec![20.0; N * N];
        let post = 8 * SIZE + 8;
        let by = |rise: f32| shares(hand(16.0, 0.0), &open, N, MARGIN, SIZE, 4.0, |i| (i == post).then_some(rise)).expect("the hand's");
        assert!(by(-1.0).iter().all(|s| *s == 1.0));
        let (awash, standing) = (by(0.5), by(5.0));
        assert_eq!(standing[post], 0.0);
        assert!(awash[post] > 0.0 && awash[post] < 1.0 && awash[post + 1] > standing[post + 1]);
    }

    #[test]
    fn what_stands_in_the_water_calms_it_all_round() {
        let wet = vec![20.0; N * N];
        let post = 8 * SIZE + 8;
        let shares = shares(hand(16.0, 0.0), &wet, N, MARGIN, SIZE, 4.0, |i| (i == post).then_some(50.0)).expect("a calm");
        assert_eq!(shares[post], 0.0);
        let beside = [post - 1, post + 1, post - SIZE, post + SIZE];
        assert!(
            beside
                .iter()
                .all(|&i| shares[i] == shares[beside[0]] && shares[i] > 0.0 && shares[i] < 0.3)
        );
        // four cells away: its reach, all of the sea
        assert_eq!(shares[post + 4], 1.0);
        assert_eq!(shares[0], 1.0);
        // land in the margin calms the inner cells near it too
        let mut wet = vec![20.0; N * N];
        wet[(MARGIN - 1) * N + MARGIN] = -30.0;
        let shares = super::shares(hand(16.0, 0.0), &wet, N, MARGIN, SIZE, 4.0, |_| None).expect("a calm");
        assert!(shares[0] < 0.3 && shares[SIZE * SIZE - 1] == 1.0);
    }

    fn wall(center: Vec3, half: Vec3) -> ShelterBox {
        ShelterBox {
            center,
            rotation: glam::Quat::IDENTITY,
            half,
            mesh: false,
        }
    }

    /// The sea going toward +x over open water at 20 m, crests of 2 m.
    fn left(boxes: &[ShelterBox]) -> Vec<f32> {
        let hand = SeaHand {
            up: 2.0,
            down: 2.0,
            ..SeaHand::default()
        };
        blocked(hand, boxes, Vec2::X, (Vec2::ZERO, 4.0, SIZE), &[20.0; SIZE * SIZE], |_| 0.0)
    }

    #[test]
    fn only_a_wall_higher_than_the_crests_on_the_seas_way_stops_it() {
        let row = |open: &[f32], y: usize| open[y * SIZE..(y + 1) * SIZE].to_vec();
        // a wall 16 m long across the sea's way, from under the water to
        // 6 m over it, at x = 20 m
        let tall = left(&[wall(Vec3::new(20.0, 32.0, 21.0), Vec3::new(0.25, 8.0, 5.0))]);
        let r = row(&tall, 8);
        // in front of it: all of the sea; behind it: calm, then the sea again
        assert!(r[..5].iter().all(|s| *s == 1.0), "{r:?}");
        // (from the cell behind the one at its face)
        assert!(r[5] == 1.0 && r[6] == 0.0 && r[8] == 0.0, "{r:?}");
        assert!(r[12] > 0.0 && r[14] > r[12], "{r:?}");
        // beside it: the open sea
        assert!(row(&tall, 1).iter().all(|s| *s == 1.0));
        // a low wall the crests go over, and one standing over the water
        // on posts: the sea passes
        for b in [
            wall(Vec3::new(20.0, 32.0, 20.0), Vec3::new(0.25, 8.0, 1.0)),
            wall(Vec3::new(20.0, 32.0, 26.0), Vec3::new(0.25, 8.0, 5.0)),
            // a post
            wall(Vec3::new(20.0, 32.0, 21.0), Vec3::new(0.25, 0.25, 5.0)),
        ] {
            assert!(left(&[b]).iter().all(|s| *s == 1.0));
        }
        // the heights left to the wind, or no way to go: nothing
        let b = [wall(Vec3::new(20.0, 32.0, 21.0), Vec3::new(0.25, 8.0, 5.0))];
        assert!(
            blocked(
                SeaHand::default(),
                &b,
                Vec2::X,
                (Vec2::ZERO, 4.0, SIZE),
                &[20.0; SIZE * SIZE],
                |_| { 0.0 }
            )
            .iter()
            .all(|s| *s == 1.0)
        );
    }

    #[test]
    fn a_closed_room_is_calm_inside_and_an_open_shed_is_not() {
        // a room 16 m square on the water, walls to 5 m over it, and a roof
        let walls = |open_front: bool| {
            let mut boxes = vec![
                wall(Vec3::new(40.0, 32.0, 21.5), Vec3::new(0.25, 8.0, 4.5)),
                wall(Vec3::new(32.0, 24.0, 21.5), Vec3::new(8.0, 0.25, 4.5)),
                wall(Vec3::new(32.0, 40.0, 21.5), Vec3::new(8.0, 0.25, 4.5)),
                wall(Vec3::new(32.0, 32.0, 26.25), Vec3::new(8.0, 8.0, 0.25)),
            ];
            if !open_front {
                boxes.push(wall(Vec3::new(24.0, 32.0, 21.5), Vec3::new(0.25, 8.0, 4.5)));
            }
            boxes
        };
        let inside = 8 * SIZE + 8;
        assert_eq!(left(&walls(false))[inside], 0.0);
        // and a room: walled in all round, its open twin and the shed not
        let hand = SeaHand {
            up: 2.0,
            down: 2.0,
            ..SeaHand::default()
        };
        let rooms = |boxes: &[ShelterBox]| enclosed(hand, boxes, (Vec2::ZERO, 4.0, SIZE), &[20.0; SIZE * SIZE], |_| 0.0);
        let closed = rooms(&walls(false));
        assert!(closed[inside] && closed[7 * SIZE + 7]);
        // (outside its walls: the open sea)
        assert!(!closed[8 * SIZE + 4] && !closed[8 * SIZE + 11] && !closed[4 * SIZE + 8] && !closed[0]);
        assert!(rooms(&walls(true)).iter().all(|c| !c));
        // a mesh a house wide is one by its core, a landscape is none
        let mesh = |half: f32| ShelterBox {
            mesh: true,
            ..wall(Vec3::new(32.0, 32.0, 21.5), Vec3::new(half, half, 4.5))
        };
        assert!(rooms(&[mesh(8.0)])[inside]);
        assert!(rooms(&[mesh(20.0)]).iter().all(|c| !c));
        assert!(
            enclosed(
                SeaHand::default(),
                &walls(false),
                (Vec2::ZERO, 4.0, SIZE),
                &[20.0; SIZE * SIZE],
                |_| 0.0
            )
            .iter()
            .all(|c| !c)
        );
        // its side toward the sea open: the sea comes in
        assert_eq!(left(&walls(true))[inside], 1.0);
        // a roof on four posts
        let shed = [
            wall(Vec3::new(32.0, 32.0, 26.25), Vec3::new(8.0, 8.0, 0.25)),
            wall(Vec3::new(24.0, 24.0, 21.5), Vec3::new(0.2, 0.2, 4.5)),
            wall(Vec3::new(40.0, 24.0, 21.5), Vec3::new(0.2, 0.2, 4.5)),
            wall(Vec3::new(24.0, 40.0, 21.5), Vec3::new(0.2, 0.2, 4.5)),
            wall(Vec3::new(40.0, 40.0, 21.5), Vec3::new(0.2, 0.2, 4.5)),
        ];
        assert!(left(&shed).iter().all(|s| *s == 1.0));
        assert!(rooms(&shed).iter().all(|c| !c));
    }
}
