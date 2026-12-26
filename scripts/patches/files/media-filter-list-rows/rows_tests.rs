//! Tests of the media filter's list in the preferences (local patch set):
//! each row answers its own click and no other, the rule it changes is the
//! one the filter then goes by, and each row marks its own answer.
// aurora-local-patch: media-filter-list-rows-tests

use super::*;
use crate::media::filter::{MediaFilter, Verdict};
use egui::{Color32, Pos2, Rect, Vec2};

/// What one frame of the list drew and asked for.
struct Drawn {
    texts: Vec<(String, Pos2)>,
    rects: Vec<(Rect, Color32)>,
    edits: Vec<Edit>,
}

fn collect(shape: &egui::Shape, drawn: &mut Drawn) {
    match shape {
        egui::Shape::Text(t) => drawn.texts.push((t.galley.text().to_owned(), t.pos)),
        egui::Shape::Rect(r) => drawn.rects.push((r.rect, r.fill)),
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| collect(s, drawn)),
        _ => {}
    }
}

fn frame(ctx: &egui::Context, p: &Palette, rules: &[Rule], time: &mut f64, events: Vec<egui::Event>) -> Drawn {
    *time += 1.0 / 60.0;
    let mut drawn = Drawn {
        texts: Vec::new(),
        rects: Vec::new(),
        edits: Vec::new(),
    };
    let mut typed = String::new();
    let output = crate::ui::login::test_output(ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
            time: Some(*time),
            events,
            ..Default::default()
        },
        |ui| list(ui, p, Some(rules), &mut typed, &mut drawn.edits, 420.0),
    ));
    for clipped in &output.shapes {
        collect(&clipped.shape, &mut drawn);
    }
    drawn
}

/// The list at rest (the lit faces have slid to their places).
fn settled(ctx: &egui::Context, p: &Palette, rules: &[Rule], time: &mut f64) -> Drawn {
    for _ in 0..40 {
        frame(ctx, p, rules, time, Vec::new());
    }
    frame(ctx, p, rules, time, Vec::new())
}

fn click(ctx: &egui::Context, p: &Palette, rules: &[Rule], time: &mut f64, pos: Pos2) -> Vec<Edit> {
    let event = |pressed| {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    };
    let mut edits = frame(ctx, p, rules, time, event(true)).edits;
    edits.extend(frame(ctx, p, rules, time, event(false)).edits);
    edits
}

/// Where a label is drawn in each row, top row first (a point inside its
/// first letters).
fn label_places(drawn: &Drawn, label: &str) -> Vec<Pos2> {
    let mut at: Vec<Pos2> = drawn
        .texts
        .iter()
        .filter(|(text, _)| text == label)
        .map(|(_, pos)| *pos + Vec2::new(3.0, 5.0))
        .collect();
    at.sort_by(|a, b| a.y.total_cmp(&b.y));
    at
}

fn rules() -> Vec<Rule> {
    [
        ("video.example.com", Action::Allow),
        ("tracker.example.net", Action::Deny),
        ("https://radio.example.org/live.mp3", Action::Allow),
    ]
    .into_iter()
    .map(|(pattern, action)| Rule {
        pattern: pattern.into(),
        action,
    })
    .collect()
}

fn labels() -> (String, String) {
    (
        aurora_i18n::tr!("ui-options-media-filter-allowed").to_string(),
        aurora_i18n::tr!("ui-options-media-filter-blocked").to_string(),
    )
}

/// A click on a row's other answer changes that row's rule and no other
/// (the rows shared their controls' ids: a click reached none of them, or
/// all of them at once), and the filter then goes by the changed rule.
#[test]
fn each_row_answers_its_own_click_and_the_filter_goes_by_it() {
    let ctx = egui::Context::default();
    let p = crate::theme::Theme::default().palette();
    let rules = rules();
    let (allowed, blocked) = labels();
    let mut time = 0.0;
    let drawn = settled(&ctx, &p, &rules, &mut time);
    let (allow_at, block_at) = (label_places(&drawn, &allowed), label_places(&drawn, &blocked));
    assert_eq!((allow_at.len(), block_at.len()), (rules.len(), rules.len()), "one choice a row");
    for (k, rule) in rules.iter().enumerate() {
        let (to, at) = match rule.action {
            Action::Allow => (Action::Deny, block_at[k]),
            Action::Deny => (Action::Allow, allow_at[k]),
        };
        let edits = click(&ctx, &p, &rules, &mut time, at);
        assert_eq!(edits, vec![Edit::Set(rule.pattern.clone(), to)], "row {k}");
        // (the pointer away again before the next row)
        frame(&ctx, &p, &rules, &mut time, vec![egui::Event::PointerGone]);

        // stored, and enforced: the list as the app keeps it, the edit
        // applied, then what the filter answers for that site and the others
        let mut filter = MediaFilter::default();
        for r in &rules {
            filter.apply(Edit::Set(r.pattern.clone(), r.action));
        }
        for edit in edits {
            filter.apply(edit);
        }
        assert_eq!(filter.rules().len(), rules.len(), "a rule changed, none added");
        for (j, r) in rules.iter().enumerate() {
            let url = if r.is_url() {
                r.pattern.clone()
            } else {
                format!("https://{}/page", r.pattern)
            };
            let action = if j == k { to } else { r.action };
            let verdict = if action == Action::Allow { Verdict::Allow } else { Verdict::Deny };
            assert_eq!(filter.check(&url, Source::PrimMedia), verdict, "row {k} clicked, site {j}");
        }
    }
}

/// A click on the answer a row already has changes nothing.
#[test]
fn a_click_on_the_answer_a_row_has_changes_nothing() {
    let ctx = egui::Context::default();
    let p = crate::theme::Theme::default().palette();
    let rules = rules();
    let (allowed, blocked) = labels();
    let mut time = 0.0;
    let drawn = settled(&ctx, &p, &rules, &mut time);
    let (allow_at, block_at) = (label_places(&drawn, &allowed), label_places(&drawn, &blocked));
    for (k, rule) in rules.iter().enumerate() {
        let at = if rule.action == Action::Allow { allow_at[k] } else { block_at[k] };
        assert_eq!(click(&ctx, &p, &rules, &mut time, at), Vec::new(), "row {k}");
    }
}

/// Each row's lit face is on its own answer (the rows shared one sliding
/// face's place: with different answers in the list it stood between the
/// two, or on the wrong one).
#[test]
fn each_row_marks_its_own_answer() {
    let ctx = egui::Context::default();
    let p = crate::theme::Theme::default().palette();
    let rules = rules();
    let (allowed, blocked) = labels();
    let mut time = 0.0;
    let drawn = settled(&ctx, &p, &rules, &mut time);
    let (allow_at, block_at) = (label_places(&drawn, &allowed), label_places(&drawn, &blocked));
    assert_eq!((allow_at.len(), block_at.len()), (rules.len(), rules.len()));
    for (k, rule) in rules.iter().enumerate() {
        let (chosen, other) = match rule.action {
            Action::Allow => (allow_at[k], block_at[k]),
            Action::Deny => (block_at[k], allow_at[k]),
        };
        // the lit face: filled `raised`, over one answer of this row only
        let lit: Vec<Rect> = drawn
            .rects
            .iter()
            .filter(|(rect, fill)| *fill == p.raised && (rect.contains(chosen) != rect.contains(other)))
            .map(|(rect, _)| *rect)
            .collect();
        assert_eq!(lit.len(), 1, "row {k}: one lit face, {lit:?}");
        assert!(lit[0].contains(chosen), "row {k}: on its own answer");
    }
}
