//! What follows a resident's name in the windows (local patch set): the
//! staff's tag (`ui/staff.rs`, `world::staff`) first, then the robot of a
//! scripted agent, a bot as the grid names it in the metadata of its
//! instant messages (`world::scripted_agents`). One unit for every window
//! that draws a name, so that a new mark is added here once.
//!
//! The marks are drawn, never written: a name `String` holds the name
//! alone, since names are copied, sorted, searched, logged and compared
//! (RLVa among others). Window titles, toasts, the clipboard and the log get
//! no mark.
//!
//! The robot is Tabler's `robot` (outline: there is no filled one), in the
//! palette's muted text colour everywhere, with what it means under the
//! pointer.

// aurora-local-patch: name-marks-module

use crate::theme::Palette;
use crate::ui::staff as staff_tag;
use crate::world::World;
use crate::world::names::NameScope;
use crate::world::staff::Mark;
use egui::{Pos2, Rect, Response, Vec2};
use uuid::Uuid;

/// The icon of a scripted agent.
pub const BOT_ICON: &str = "robot";
/// Points between the staff's tag and the robot, where nothing else
/// spaces them.
const GAP: f32 = 4.0;

/// The marks after a name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Marks {
    /// A member of the Aurora team or a Linden Lab employee.
    pub staff: Option<Mark>,
    /// A scripted agent.
    pub bot: bool,
}

impl Marks {
    /// No mark at all.
    pub fn is_empty(self) -> bool {
        self.staff.is_none() && !self.bot
    }

    /// `self` when `keep` says so, else no mark (as `Option::filter`): a
    /// row whose name RLVa hides shows no mark either.
    pub fn filter(self, keep: impl FnOnce(&Marks) -> bool) -> Marks {
        if keep(&self) { self } else { Marks::default() }
    }
}

/// The marks of `id`.
pub fn marks(world: &World, id: &Uuid) -> Marks {
    with_staff(world, id, crate::world::staff::mark(world, id))
}

/// The marks of a resident whose legacy name is `legacy` (the name plates,
/// which already have it).
pub fn marks_named(world: &World, id: &Uuid, legacy: &str) -> Marks {
    with_staff(world, id, crate::world::staff::mark_named(id, legacy))
}

/// The marks of `id` with a staff mark the caller already has.
pub fn with_staff(world: &World, id: &Uuid, staff: Option<Mark>) -> Marks {
    Marks {
        staff,
        bot: crate::world::scripted_agents::is_bot(world, id),
    }
}

/// Which form of a name `named` gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// The complete name (`Social::name_in`).
    Complete,
    /// The display name alone (`Social::display_name_in`).
    Display,
}

/// A name and its marks, kept apart.
#[derive(Debug, Clone, PartialEq)]
pub struct Named {
    pub text: String,
    pub marks: Marks,
}

/// The name of `id` shown in `scope`, with its marks: the one call a window
/// makes for a name it draws with what follows it.
pub fn named(world: &World, scope: NameScope, id: &Uuid, form: Form) -> Named {
    let text = match form {
        Form::Complete => world.social.name_in(scope, id),
        Form::Display => world.social.display_name_in(scope, id),
    };
    Named {
        text,
        marks: marks(world, id),
    }
}

/// The robot's side for a tag text `font` points high (`after_name`).
fn icon_for_tag(font: f32) -> f32 {
    (font * 1.3).round()
}

/// The robot's side after a name `font` points high (`paint_at`, `width`).
fn icon_for_name(font: f32) -> f32 {
    (font * 0.95).round()
}

fn paint_bot(painter: &egui::Painter, p: &Palette, rect: Rect) {
    if let Some(icon) = crate::ui::icons::global(BOT_ICON) {
        let whole = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(icon.id(), rect, whole, p.muted);
    }
}

fn bot_tooltip() -> String {
    aurora_i18n::tr!("name-marks-bot").into()
}

/// The marks after a name in a layout, the staff's tag's text `font` points
/// high (as `staff::after_name`), with what they mean under the pointer.
pub fn after_name(ui: &mut egui::Ui, p: &Palette, marks: Marks, font: f32) -> Option<Response> {
    let staff = staff_tag::after_name(ui, p, marks.staff, font);
    if !marks.bot {
        return staff;
    }
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(icon_for_tag(font)), egui::Sense::hover());
    paint_bot(ui.painter(), p, rect);
    let response = response.on_hover_text(bot_tooltip());
    Some(match staff {
        Some(staff) => staff.union(response),
        None => response,
    })
}

/// Width `after_name` takes in `ui` (its spacing between the two), 0
/// without a mark.
pub fn after_name_width(ui: &egui::Ui, p: &Palette, marks: Marks, font: f32) -> f32 {
    let staff = marks.staff.map_or(0.0, |mark| staff_tag::Tag::new(ui, p, mark, font).size().x);
    let bot = if marks.bot { icon_for_tag(font) } else { 0.0 };
    let gap = if staff > 0.0 && bot > 0.0 {
        ui.spacing().item_spacing.x
    } else {
        0.0
    };
    staff + gap + bot
}

/// The marks painted from `left_center` by a row that places its own text
/// (`font` the size of its name, as `staff::paint_at`): their rectangle.
pub fn paint_at(ui: &egui::Ui, painter: &egui::Painter, p: &Palette, marks: Marks, left_center: Pos2, font: f32) -> Option<Rect> {
    let staff = staff_tag::paint_at(ui, painter, p, marks.staff, left_center, font);
    if !marks.bot {
        return staff;
    }
    let side = icon_for_name(font);
    let left = staff.map_or(left_center.x, |r| r.right() + GAP);
    let ppp = painter.pixels_per_point();
    let min = Pos2::new(left, left_center.y - side * 0.5);
    let rect = Rect::from_min_size(
        Pos2::new((min.x * ppp).round() / ppp, (min.y * ppp).round() / ppp),
        Vec2::splat(side),
    );
    paint_bot(painter, p, rect);
    let id = ui.scope_id().with(("name-marks-bot", rect.min.x.to_bits(), rect.min.y.to_bits()));
    ui.interact(rect, id, egui::Sense::hover()).on_hover_text(bot_tooltip());
    Some(staff.map_or(rect, |s| s.union(rect)))
}

/// Width `paint_at` takes for `marks` (0 without one), for a row that
/// elides the name before them.
pub fn width(ui: &egui::Ui, p: &Palette, marks: Marks, font: f32) -> f32 {
    let staff = staff_tag::width(ui, p, marks.staff, font);
    let bot = if marks.bot { icon_for_name(font) } else { 0.0 };
    let gap = if staff > 0.0 && bot > 0.0 { GAP } else { 0.0 };
    staff + gap + bot
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOTH: Marks = Marks {
        staff: Some(Mark::Aurora),
        bot: true,
    };

    #[test]
    fn marks_filter_like_an_option() {
        assert!(Marks::default().is_empty());
        assert!(!BOTH.is_empty());
        assert_eq!(BOTH.filter(|_| true), BOTH);
        assert_eq!(BOTH.filter(|_| false), Marks::default());
        assert_eq!(BOTH.filter(|m| m.bot), BOTH);
        let bot = Marks { staff: None, bot: true };
        assert_eq!(bot.filter(|m| m.staff.is_some()), Marks::default());
    }

    /// `check` with a laid-out `Ui`, the frame's output handed on.
    fn with_ui(check: impl FnOnce(&mut egui::Ui, &Palette)) {
        let ctx = egui::Context::default();
        crate::theme::Theme::default().apply(&ctx, 1.0);
        let p = crate::theme::Theme::default().palette();
        let mut check = Some(check);
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(800.0, 600.0))),
                ..Default::default()
            },
            |ui| {
                if let Some(check) = check.take() {
                    check(ui, &p);
                }
            },
        );
        output.textures_delta.clear();
    }

    #[test]
    fn the_width_is_the_staff_tag_a_gap_and_the_robot() {
        with_ui(|ui, p| {
            let staff = staff_tag::width(ui, p, Some(Mark::Aurora), 13.0);
            assert!(staff > 0.0);
            assert_eq!(width(ui, p, Marks::default(), 13.0), 0.0);
            assert_eq!(
                width(
                    ui,
                    p,
                    Marks {
                        staff: Some(Mark::Aurora),
                        bot: false
                    },
                    13.0
                ),
                staff
            );
            assert_eq!(width(ui, p, Marks { staff: None, bot: true }, 13.0), icon_for_name(13.0));
            assert_eq!(width(ui, p, BOTH, 13.0), staff + GAP + icon_for_name(13.0));
        });
    }

    #[test]
    fn after_name_takes_the_width_it_says() {
        with_ui(|ui, p| {
            assert_eq!(after_name_width(ui, p, Marks::default(), 9.5), 0.0);
            assert!(after_name(ui, p, Marks::default(), 9.5).is_none());
            for marks in [
                Marks { staff: None, bot: true },
                Marks {
                    staff: Some(Mark::Linden),
                    bot: false,
                },
                BOTH,
            ] {
                let expected = after_name_width(ui, p, marks, 9.5);
                let shown = ui.horizontal(|ui| after_name(ui, p, marks, 9.5)).inner.expect("a mark");
                assert!(
                    (shown.rect.width() - expected).abs() < 0.5,
                    "{marks:?}: {} vs {expected}",
                    shown.rect.width()
                );
            }
        });
    }

    #[test]
    fn paint_at_places_the_robot_after_the_staff_tag() {
        with_ui(|ui, p| {
            let at = Pos2::new(100.0, 50.0);
            assert!(paint_at(ui, ui.painter(), p, Marks::default(), at, 13.0).is_none());
            let staff = paint_at(
                ui,
                ui.painter(),
                p,
                Marks {
                    staff: Some(Mark::Aurora),
                    bot: false,
                },
                at,
                13.0,
            )
            .expect("tag");
            let both = paint_at(ui, ui.painter(), p, BOTH, at, 13.0).expect("both");
            assert_eq!(both.left(), staff.left());
            assert!((both.right() - (staff.right() + GAP + icon_for_name(13.0))).abs() < 1.0);
            let bot = paint_at(ui, ui.painter(), p, Marks { staff: None, bot: true }, at, 13.0).expect("robot");
            assert!((bot.width() - width(ui, p, Marks { staff: None, bot: true }, 13.0)).abs() < 0.01);
        });
    }

    #[test]
    fn a_plate_with_every_badge_and_the_robot_holds_them_all() {
        use crate::ui::nameplate::{Badge, Content, Level, Presence, Role, badges};
        use crate::world::contact_sets::Appearance;
        use crate::world::contact_sets::appearance::SetIcon;
        let c = Content {
            appearance: std::sync::Arc::new(Appearance {
                icons: (0..20)
                    .map(|_| SetIcon {
                        set: "Example".into(),
                        icon: 0,
                        color: [0.3, 0.6, 0.9, 1.0],
                    })
                    .collect(),
                ..Default::default()
            }),
            name: "Nova".into(),
            username: None,
            title: None,
            detail: None,
            role: Role::Resident,
            presence: Presence::Online,
            in_voice: true,
            typing: true,
            friend: true,
            too_complex: true,
            render_never: false,
            blocked: true,
            mark: Some(Mark::Aurora),
            bot: true,
            distance: None,
        };
        for level in [Level::Full, Level::Compact] {
            let b = badges(level, &c);
            assert!(b.iter().any(|b| b == Badge::Bot));
            assert!(b.iter().any(|b| b == Badge::More(12)));
            assert_eq!(b.len(), 15);
        }
        assert_eq!(badges(Level::Far, &c).len(), 0);
    }

    #[test]
    fn named_keeps_the_name_and_its_marks_apart() {
        let world = World::new(std::sync::Arc::new(crate::scene::avatar::AvatarLibrary::load()));
        let id = Uuid::from_u128(0x5E01);
        let n = named(&world, NameScope::World, &id, Form::Complete);
        assert_eq!(n.marks, marks(&world, &id));
        assert!(!n.text.is_empty());
    }
}
