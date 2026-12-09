//! Aurora Weather: what the snow footprints' map costs to draw, bounded.
//!
//! The footprints' pass clears its map and draws every print the region
//! keeps, each a quad padded by the snow it pushed aside (env.wgsl
//! `vs_snow_print`), on every frame that adds a print and twice a second
//! otherwise. Its cost is the texels of those quads: about 4,700 for a
//! foot's print and up to 137,000 for a moving prim's on the 2048 texel
//! map, times up to 16,384 prints. A full list of feet was 18 times the
//! map drawn over, a full list of wide prims 500 times.
//!
//! Here the prints the pass draws are the newest whose quads together fit
//! `TEXEL_BUDGET`, sized so that the pass costs about the same whatever the
//! list holds. The oldest are left out first, as the list itself drops
//! them (the most filled in by the snow fallen since), and a print that is
//! drawn looks exactly as before. The quads are counted as the vertex
//! shader places them, before it drops a print the shelter map or the
//! falling snow hides: the most the pass can cost.
// aurora-local-patch: snow-print-bound-budget

use std::time::Instant;

/// env.wgsl `SNOW_PUSH_WIDE`: how far past a print's edge the snow it
/// pushed lies at most (m), and how far past it the quad reaches
/// (`vs_snow_print`'s `past`).
const PUSH_WIDE: f32 = 0.36;
const PAST: f32 = PUSH_WIDE * 1.1;

/// The most texels the prints' quads cover together in one drawing of the
/// map: twice the map. Measured on the demo's plaza with the list full of
/// the widest prints and the map drawn again on every frame
/// (`AURORA_DEMO_SNOW_PRINTS=16384,2,every`, docs/TESTING.md), a second
/// viewer sharing the card: the pass costs 0.04 to 0.11 ms a million texels
/// (88 ms for the 2,251 million of the whole list at the 32 m reach, 24 ms
/// for its 563 million at 64 m), over the 0.5 to 1.5 ms the weather's
/// memory costs with no print drawn. This much adds about half a
/// millisecond to a drawing, where the whole list added 22 to 86.
/// It holds the newest 1,770 footprints at the 32 m reach (4,739 texels
/// each) and about 7,080 at 64 m, or the newest 61 and 244 of the widest
/// prints a prim presses (2 m half length).
pub const TEXEL_BUDGET: u64 = 8 * 1024 * 1024;

/// The budget on a map `texels` a side: `TEXEL_BUDGET` on the whole map
/// (`SNOW_TRAIL_SIZE`), and the same share, twice the map, of one with
/// fewer texels, where every print covers as many fewer.
pub fn budget_on(texels: u32) -> u64 {
    let whole = u64::from(crate::water_effects::SNOW_TRAIL_SIZE);
    TEXEL_BUDGET * u64::from(texels) * u64::from(texels) / (whole * whole)
}

/// `budget_on` the map, or `AURORA_SNOW_PRINT_BUDGET`'s for a launch
/// (texels, whatever the map; 0: no bound, the pass as before), read once.
fn budget(texels: u32) -> u64 {
    static ASKED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("AURORA_SNOW_PRINT_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    match asked {
        Some(0) => u64::MAX,
        Some(texels) => texels,
        None => budget_on(texels),
    }
}

/// The map the prints are drawn on: its corner and its width (m, the
/// frame's `snow_trail`), its texels a side, and how large a print is drawn
/// on it (1: as it was pressed).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Map {
    pub corner: [f32; 2],
    pub extent: f32,
    pub texels: u32,
    pub print_size: f32,
}

impl Map {
    /// The frame's map (`snow_trail`: its corner, its width), `texels` a
    /// side, the prints as they were pressed.
    pub fn new(frame: &[f32; 4], texels: u32) -> Self {
        Self {
            corner: [frame[0], frame[1]],
            extent: frame[2],
            texels,
            print_size: 1.0,
        }
    }
}

/// A print's quad (m): how far it reaches from the print's centre along its
/// heading, and across it, as `vs_snow_print` places its corners. `print`:
/// x, y, heading, half length, height, snow fallen, weight, and its width
/// over its length (0: a sole; below 0: a drag's capsule). `size`: how
/// large the print is drawn (1: as it was pressed); a drag keeps the length
/// of its move, its width and what lies past its ends take the size.
pub fn quad_half_extents(print: &[f32; 8], size: f32) -> [f32; 2] {
    let (length, oval) = (print[3], print[7]);
    // (the straight part of a drag: the move it joins)
    let (reach, half_wide, straight) = if oval < 0.0 {
        let wide = (length * -oval).max(0.03);
        let half_wide = wide * 1.1 + PAST;
        (length + half_wide, half_wide, (length - wide).max(0.0))
    } else {
        let half_len = length.max(0.04);
        (half_len * 1.25 + PAST, half_len * (oval.abs() * 1.25).max(0.75) + PAST, 0.0)
    };
    if size == 1.0 {
        return [reach, half_wide];
    }
    [straight + (reach - straight) * size, half_wide * size]
}

/// The texels a print's quad covers on `map`: its whole quad, or none when
/// no corner of it can be on the map. A print the shader cannot place (a
/// number that is not one) covers none.
pub fn quad_texels(print: &[f32; 8], map: &Map) -> u64 {
    let [reach, half_wide] = quad_half_extents(print, map.print_size);
    let extent = map.extent;
    if extent <= 0.0 {
        return 0;
    }
    // off the map: farther from its square than the quad's corners reach
    let off = |at: f32, from: f32| (from - at).max(at - (from + extent)).max(0.0);
    let (dx, dy) = (off(print[0], map.corner[0]), off(print[1], map.corner[1]));
    let corner = reach.hypot(half_wide);
    let per_m = map.texels as f32 / extent;
    let texels = 4.0 * reach * half_wide * per_m * per_m;
    let placed = print[0].is_finite() && print[1].is_finite() && texels.is_finite();
    if placed && dx * dx + dy * dy <= corner * corner {
        texels.ceil() as u64
    } else {
        0
    }
}

/// The prints drawn: the newest `count` of the list, whose quads cover
/// `texels` together.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Kept {
    pub count: usize,
    pub texels: u64,
}

/// The newest prints (the list's end) whose quads on the map fit `budget`
/// texels together: the list is walked from its newest print and ends
/// before the first that no longer fits.
pub fn keep_newest(prints: &[[f32; 8]], map: &Map, budget: u64) -> Kept {
    let mut kept = Kept::default();
    for print in prints.iter().rev() {
        let texels = kept.texels.saturating_add(quad_texels(print, map));
        if texels > budget {
            break;
        }
        kept = Kept {
            count: kept.count + 1,
            texels,
        };
    }
    kept
}

/// The footprints' drawing, for the frame profile
/// (`RenderStats::snow_prints`): the prints the region keeps, those the
/// pass draws and the texels of their quads on the map, those the budget
/// left out, and the times the map was drawn so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub stored: u32,
    pub drawn: u32,
    pub texels: u64,
    pub over_budget: u32,
    pub redraws: u32,
}

/// The renderer's side: what the prints uploaded were chosen for.
#[derive(Default)]
pub(crate) struct Bound {
    /// The map the prints were chosen on (none yet).
    map: Option<Map>,
    stats: Stats,
    /// The map's last drawing counted (`SnowTrail::drawn`'s time).
    drawn_at: Option<Instant>,
}

impl Bound {
    /// The prints are chosen again when they changed (`stale`, the
    /// renderer's own test) or when the map did (it moved, it was made
    /// another size): a print counts only while its quad can be on the map,
    /// for the texels it covers there.
    pub(crate) fn stale(&self, stale: bool, map: &Map) -> bool {
        stale || self.map != Some(*map)
    }

    /// How many of `prints` are uploaded, from the list's end: the newest
    /// `most` that fit the budget on the map.
    pub(crate) fn keep(&mut self, prints: &[[f32; 8]], map: &Map, most: usize) -> usize {
        self.map = Some(*map);
        let newest = &prints[prints.len() - prints.len().min(most)..];
        let kept = keep_newest(newest, map, budget(map.texels));
        self.stats = Stats {
            stored: prints.len() as u32,
            drawn: kept.count as u32,
            texels: kept.texels,
            over_budget: (prints.len() - kept.count) as u32,
            redraws: self.stats.redraws,
        };
        kept.count
    }

    /// The frame's figures; `drawn_at`: when the map was last drawn.
    pub(crate) fn stats(&mut self, drawn_at: Option<Instant>) -> Stats {
        if drawn_at.is_some() && drawn_at != self.drawn_at {
            self.stats.redraws = self.stats.redraws.wrapping_add(1);
        }
        self.drawn_at = drawn_at;
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 32 m map with its corner at (100, 100): 64 texels a metre.
    const MAP: Map = Map {
        corner: [100.0, 100.0],
        extent: 32.0,
        texels: 2048,
        print_size: 1.0,
    };
    /// The same ground in the middle of a 64 m map: 32 texels a metre.
    const WIDE: Map = Map {
        corner: [84.0, 84.0],
        extent: 64.0,
        ..MAP
    };

    fn foot(x: f32, y: f32) -> [f32; 8] {
        [x, y, 0.5, 0.143, 20.0, 0.0, 0.8, 0.0]
    }

    /// The widest print a moving prim presses (2 m half length, round).
    fn widest(x: f32, y: f32, fallen: f32) -> [f32; 8] {
        [x, y, 0.0, 2.0, 20.0, fallen, 0.7, 1.0]
    }

    #[test]
    fn the_quad_is_the_shaders() {
        let wgsl: String = include_str!("shaders/env.wgsl").split_whitespace().collect::<Vec<_>>().join(" ");
        // the constants and the corners of `vs_snow_print`, as written there
        for line in [
            "const SNOW_PUSH_WIDE: f32 = 0.36;",
            "let half_len = max(a.w, 0.04);",
            "let past = SNOW_PUSH_WIDE * 1.1;",
            "var half_wide = half_len * max(0.75, abs(b.w) * 1.25) + past;",
            "var reach = half_len * 1.25 + past;",
            "half_wide = max(a.w * -b.w, 0.03) * 1.1 + past;",
            "reach = a.w + half_wide;",
            "let xy = a.xy + along * c.x * reach + side * c.y * half_wide;",
            "fn vs_snow_print(@builtin(vertex_index) vertex: u32, @location(0) a: vec4<f32>, @location(1) b: vec4<f32>)",
        ] {
            assert!(wgsl.contains(line), "env.wgsl no longer has: {line}");
        }
        assert_eq!(crate::water_effects::SNOW_TRAIL_SIZE, 2048);
        assert_eq!(Map::new(&[100.0, 100.0, 32.0, 7.0], 2048), MAP);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        // a sole 14.3 cm long (half): 0.75 of it wide at least
        let [reach, half_wide] = quad_half_extents(&foot(0.0, 0.0), 1.0);
        assert!(
            near(reach, 0.143 * 1.25 + 0.396) && near(half_wide, 0.143 * 0.75 + 0.396),
            "{reach} {half_wide}"
        );
        // a round body part or prim: as wide as long
        let [reach, half_wide] = quad_half_extents(&widest(0.0, 0.0, 0.0), 1.0);
        assert!(near(reach, 2.896) && near(half_wide, 2.896), "{reach} {half_wide}");
        // a narrow oval (30 %), and a speck (4 cm at least)
        let [_, half_wide] = quad_half_extents(&[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.3], 1.0);
        assert!(near(half_wide, 0.5 * 0.75 + 0.396), "{half_wide}");
        let [reach, _] = quad_half_extents(&[0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.5, 1.0], 1.0);
        assert!(near(reach, 0.04 * 1.25 + 0.396), "{reach}");
        // a drag 8.6 cm long (half), its width 0.77 of it: a capsule
        let drag = [0.0, 0.0, 0.0, 0.086, 0.0, 0.0, 0.5, -0.77];
        let [reach, half_wide] = quad_half_extents(&drag, 1.0);
        let wide = 0.086 * 0.77 * 1.1 + 0.396;
        assert!(near(half_wide, wide) && near(reach, 0.086 + wide), "{reach} {half_wide}");
        // drawn half as large: a sole about its centre, a drag but for the
        // length of its move
        let [small, _] = quad_half_extents(&foot(0.0, 0.0), 0.5);
        assert!(near(small, (0.143 * 1.25 + 0.396) * 0.5), "{small}");
        let straight = 0.086 - 0.086 * 0.77;
        let [small, small_wide] = quad_half_extents(&drag, 0.5);
        assert!(
            near(small_wide, wide * 0.5) && near(small, straight + (reach - straight) * 0.5),
            "{small} {small_wide}"
        );
    }

    #[test]
    fn a_print_costs_its_quad_on_the_map_and_nothing_off_it() {
        // a foot: about 4,700 texels; the widest prim: about 137,000
        let texels = quad_texels(&foot(116.0, 116.0), &MAP);
        assert!((4_600..4_900).contains(&texels), "{texels}");
        let texels = quad_texels(&widest(116.0, 116.0, 0.0), &MAP);
        assert!((137_000..138_000).contains(&texels), "{texels}");
        // on the map's edge, and just past it: still its whole quad
        assert!(quad_texels(&foot(100.0, 116.0), &MAP) > 4_000);
        assert!(quad_texels(&foot(99.5, 116.0), &MAP) > 4_000);
        // well past it (its corners reach 0.77 m): none
        assert_eq!(quad_texels(&foot(98.0, 116.0), &MAP), 0);
        assert_eq!(quad_texels(&foot(116.0, 133.0), &MAP), 0);
        assert_eq!(quad_texels(&foot(140.0, 140.0), &MAP), 0);
        // a narrower map over the same ground has more texels a metre, one
        // of fewer texels fewer
        assert!(quad_texels(&foot(116.0, 116.0), &Map { extent: 16.0, ..MAP }) > 4 * 4_600);
        let coarse = quad_texels(&foot(116.0, 116.0), &Map { texels: 1024, ..MAP });
        assert!((1_150..1_225).contains(&coarse), "{coarse}");
        // no map, or a print that is not a number: none
        assert_eq!(quad_texels(&foot(116.0, 116.0), &Map { extent: 0.0, ..MAP }), 0);
        assert_eq!(quad_texels(&foot(f32::NAN, 116.0), &MAP), 0);
        assert_eq!(quad_texels(&[116.0, 116.0, 0.0, f32::INFINITY, 0.0, 0.0, 0.5, 1.0], &MAP), 0);
    }

    #[test]
    fn a_full_list_of_the_widest_prints_stays_within_the_budget_and_keeps_the_newest() {
        // 16,384 prints of a 2 m prim round the map's centre, the snow
        // fallen at each its place in the list
        let prints: Vec<[f32; 8]> = (0..16384)
            .map(|i| {
                let turn = i as f32 * 2.4;
                let far = 12.0 * (i as f32 / 16384.0).sqrt();
                widest(116.0 + far * turn.cos(), 116.0 + far * turn.sin(), i as f32)
            })
            .collect();
        let each = quad_texels(&prints[0], &MAP);
        let kept = keep_newest(&prints, &MAP, TEXEL_BUDGET);
        assert!(kept.texels <= TEXEL_BUDGET, "{kept:?}");
        assert_eq!(kept.count as u64, TEXEL_BUDGET / each);
        assert_eq!(kept.texels, kept.count as u64 * each);
        assert_eq!(kept.count, 61, "{kept:?}");
        // at the 64 m reach a print covers a quarter of the texels
        assert_eq!(keep_newest(&prints, &WIDE, TEXEL_BUDGET).count, 244);
        // the newest: the list's end
        let drawn = &prints[prints.len() - kept.count..];
        assert_eq!(drawn[0][5], (16384 - kept.count) as f32);
        assert_eq!(drawn[kept.count - 1][5], 16383.0);
        // unbounded, the list covered the map hundreds of times
        let all = keep_newest(&prints, &MAP, u64::MAX);
        assert_eq!(all.count, 16384);
        assert!(all.texels > 500 * 2048 * 2048, "{}", all.texels);
    }

    #[test]
    fn a_walk_fits_and_the_prints_left_behind_cost_nothing() {
        // 600 prints of feet: within the budget, all drawn
        let prints: Vec<[f32; 8]> = (0..600).map(|i| foot(104.0 + i as f32 * 0.04, 116.0)).collect();
        let kept = keep_newest(&prints, &MAP, TEXEL_BUDGET);
        assert_eq!(kept.count, 600);
        // a full list of footprints all on the map: the newest 1,770 at the
        // 32 m reach, about 7,080 at 64 m
        let crowd: Vec<[f32; 8]> = (0..16384)
            .map(|i| foot(104.0 + (i % 128) as f32 * 0.2, 104.0 + (i / 128) as f32 * 0.2))
            .collect();
        let each = quad_texels(&crowd[0], &MAP);
        let kept = keep_newest(&crowd, &MAP, TEXEL_BUDGET);
        assert_eq!(kept.count as u64, TEXEL_BUDGET / each);
        assert_eq!(kept.count, 1770, "{each}");
        let kept = keep_newest(&crowd, &WIDE, TEXEL_BUDGET);
        assert_eq!(kept.count as u64, TEXEL_BUDGET / quad_texels(&crowd[0], &WIDE));
        assert!((7070..7090).contains(&kept.count), "{kept:?}");
        // the budget is twice the map: on a map of fewer texels, where
        // each print covers as many fewer, about the same prints
        assert_eq!(budget_on(2048), TEXEL_BUDGET);
        assert_eq!(budget_on(1024), TEXEL_BUDGET / 4);
        assert_eq!(budget_on(1), 2);
        // prints left behind, off the map, take none of the budget: the
        // 100 on the map before them are still drawn
        let mut trail: Vec<[f32; 8]> = (0..100).map(|i| foot(110.0 + i as f32 * 0.1, 116.0)).collect();
        trail.extend((0..5000).map(|i| foot(200.0 + i as f32 * 0.04, 116.0)));
        let kept = keep_newest(&trail, &MAP, TEXEL_BUDGET);
        assert_eq!(kept.count, 5100);
        assert_eq!(kept.texels, 100 * quad_texels(&trail[0], &MAP));
        // nothing fits no budget; an empty list is none
        assert_eq!(keep_newest(&trail, &MAP, 0).count, 5000, "only those off the map");
        assert_eq!(keep_newest(&[], &MAP, TEXEL_BUDGET), Kept::default());
    }

    /// A full list of footprints 20 cm apart, all on the 32 m map.
    fn crowd() -> Vec<[f32; 8]> {
        (0..16384)
            .map(|i| foot(104.0 + (i % 128) as f32 * 0.2, 104.0 + (i / 128) as f32 * 0.2))
            .collect()
    }

    #[test]
    fn a_print_costs_its_share_of_the_map_whatever_the_maps_texels() {
        let print = foot(116.0, 116.0);
        let on = |texels: u32| Map { texels, ..MAP };
        let whole = quad_texels(&print, &MAP);
        // a quarter of the texels on a map of 1024 a side, a sixteenth at 512
        let (half, quarter) = (quad_texels(&print, &on(1024)), quad_texels(&print, &on(512)));
        assert!(
            half.abs_diff(whole / 4) <= 1 && quarter.abs_diff(whole / 16) <= 1,
            "{whole} {half} {quarter}"
        );
        // and the budget with them: the same prints are drawn whatever the
        // map's texels (but for the rounding of a print's up to a whole
        // one), at a quarter and a sixteenth of the cost
        assert_eq!(budget_on(512), TEXEL_BUDGET / 16);
        let crowd = crowd();
        for texels in [2048, 1024, 512] {
            let kept = keep_newest(&crowd, &on(texels), budget_on(texels));
            assert!(kept.count.abs_diff(1770) <= 8, "{texels}: {kept:?}");
            assert!(kept.texels <= budget_on(texels));
        }
    }

    #[test]
    fn prints_drawn_smaller_cost_less_and_more_of_them_fit() {
        let sized = |print_size: f32| Map { print_size, ..MAP };
        let print = foot(116.0, 116.0);
        // the texels with the square of the size: a quarter at 0.5, 2.25
        // times at 1.5
        let whole = quad_texels(&print, &MAP) as f32;
        let (small, large) = (quad_texels(&print, &sized(0.5)) as f32, quad_texels(&print, &sized(1.5)) as f32);
        assert!(
            (small / whole - 0.25).abs() < 0.001 && (large / whole - 2.25).abs() < 0.001,
            "{whole} {small} {large}"
        );
        // the budget is a cost: it holds more of the smaller prints, fewer
        // of the larger
        let crowd = crowd();
        let kept = |print_size: f32| keep_newest(&crowd, &sized(print_size), TEXEL_BUDGET).count;
        assert_eq!(kept(1.0), 1770);
        assert!((7070..7090).contains(&kept(0.5)), "{}", kept(0.5));
        assert!((785..790).contains(&kept(1.5)), "{}", kept(1.5));
        // a drag 30 cm long (half), 6 cm wide (half): its straight part
        // stays 24 cm, its width and what lies past its ends take the size
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        let drag = [116.0, 116.0, 0.0, 0.3, 20.0, 0.0, 0.8, -0.2];
        let [reach, half_wide] = quad_half_extents(&drag, 1.0);
        assert!(
            near(half_wide, 0.06 * 1.1 + 0.396) && near(reach, 0.3 + half_wide),
            "{reach} {half_wide}"
        );
        for size in [0.5, 1.5] {
            let [r, w] = quad_half_extents(&drag, size);
            assert!(
                near(w, half_wide * size) && near(r, 0.24 + (reach - 0.24) * size),
                "{size}: {r} {w}"
            );
        }
    }

    #[test]
    fn the_prints_are_chosen_again_when_the_map_moves_and_the_drawings_are_counted() {
        let mut bound = Bound::default();
        let map = Map::new(&[100.0, 100.0, 32.0, 7.0], 2048);
        let prints: Vec<[f32; 8]> = (0..40).map(|i| widest(116.0, 116.0, i as f32)).collect();
        assert!(bound.stale(false, &map), "never chosen");
        let most = TEXEL_BUDGET / quad_texels(&prints[0], &MAP);
        let n = bound.keep(&prints, &map, 16384);
        assert_eq!(n as u64, most.min(40));
        assert!(!bound.stale(false, &map));
        // (the snow fallen, the frame's fourth number, moves nothing)
        assert!(!bound.stale(false, &Map::new(&[100.0, 100.0, 32.0, 8.0], 2048)));
        assert!(bound.stale(true, &map), "the prints changed");
        assert!(bound.stale(false, &Map::new(&[100.5, 100.0, 32.0, 7.0], 2048)), "the map moved");
        assert!(bound.stale(false, &Map { texels: 1024, ..map }), "the map was made another size");
        assert!(
            bound.stale(false, &Map { print_size: 0.5, ..map }),
            "the prints are drawn another size"
        );
        // no more than the renderer's buffer holds
        assert_eq!(bound.keep(&prints, &map, 3), 3);
        let n = bound.keep(&prints, &map, 16384);
        let stats = bound.stats(None);
        assert_eq!((stats.stored, stats.drawn, stats.redraws), (40, n as u32, 0));
        assert_eq!(stats.over_budget, 40 - n as u32);
        assert_eq!(stats.texels, n as u64 * quad_texels(&prints[0], &MAP));
        // a drawing is counted once, however many frames report it
        let at = Instant::now();
        assert_eq!(bound.stats(Some(at)).redraws, 1);
        assert_eq!(bound.stats(Some(at)).redraws, 1);
        assert_eq!(bound.stats(Some(at + std::time::Duration::from_millis(500))).redraws, 2);
        // (and kept through the next choice)
        bound.keep(&prints, &map, 16384);
        assert_eq!(bound.stats(None).redraws, 2);
    }
}
