// aurora-local-patch: director-live-frames-module
//! The Director's live film, several frames in flight (local patch set,
//! 113-director-live-frames): the setting's range and what a stop does.
//! `app/director.rs` and `app/director_render.rs` own the film.

use std::ops::RangeInclusive;

/// The live film frames the user may have in flight at once (the Output
/// section's "Frames fetched at once", `recorder::Options::in_flight`): 1
/// is one at a time (upstream's fixed number is three). film_readback.rs keeps up to `POOL` (12)
/// buffers for reuse: the most of this range plus an offline render's two.
pub const IN_FLIGHT_RANGE: RangeInclusive<u32> = 1..=10;

/// The default: a frame's pixels come back about three render frames after
/// it is drawn, so three in flight let the film take a view every render
/// frame; more only help when the card answers later than that.
pub const IN_FLIGHT_DEFAULT: u32 = 3;

/// A value of the settings file, brought into `IN_FLIGHT_RANGE`.
pub fn in_flight(value: u32) -> u32 {
    value.clamp(*IN_FLIGHT_RANGE.start(), *IN_FLIGHT_RANGE.end())
}

/// Render frames a live film that ends waits, at most, for its frames still
/// in flight (they are back in about three, later on a slow card).
pub const DRAIN_FRAMES: u32 = 8;

/// What a live film that is asked to end does this render frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtStop {
    /// Its frames in flight come back first: it ends at a later frame,
    /// asking for none.
    Wait,
    /// It ends now; what is still in flight is dropped.
    End,
}

/// A film with `asked` views in flight, whose writer `failed` or not, that
/// has waited `waited` render frames since it was asked to end.
pub fn at_stop(asked: usize, failed: bool, waited: u32) -> AtStop {
    if asked == 0 || failed || waited >= DRAIN_FRAMES {
        AtStop::End
    } else {
        AtStop::Wait
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_brought_into_its_range() {
        assert_eq!(in_flight(0), 1);
        assert_eq!(in_flight(1), 1);
        assert_eq!(in_flight(IN_FLIGHT_DEFAULT), 3);
        assert_eq!(in_flight(10), 10);
        assert_eq!(in_flight(11), 10);
        assert_eq!(in_flight(u32::MAX), 10);
    }

    #[test]
    fn the_setting_is_clamped_on_load_and_defaults_when_missing() {
        for (saved, loaded) in [(0, 1), (1, 1), (7, 7), (10, 10), (11, 10), (u32::MAX, 10)] {
            let mut settings = crate::settings::Settings::default();
            settings.director_record.in_flight = saved;
            assert_eq!(settings.sanitized().director_record.in_flight, loaded);
        }
        let old: crate::recorder::Options = serde_json::from_str(r#"{"fps": 24}"#).expect("options without the field");
        assert_eq!(old.in_flight, IN_FLIGHT_DEFAULT);
        assert_eq!(crate::recorder::Options::default().in_flight, 3);
    }

    #[test]
    fn an_ended_film_waits_a_little_for_its_frames_in_flight() {
        assert_eq!(at_stop(2, false, 0), AtStop::Wait);
        assert_eq!(at_stop(1, false, DRAIN_FRAMES - 1), AtStop::Wait);
        assert_eq!(at_stop(0, false, 0), AtStop::End);
        // a failed writer takes nothing more
        assert_eq!(at_stop(3, true, 0), AtStop::End);
        // the wait is bounded
        assert_eq!(at_stop(1, false, DRAIN_FRAMES), AtStop::End);
    }
}
