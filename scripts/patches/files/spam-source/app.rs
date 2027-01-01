// aurora-local-patch: spam-source-app
//! Spam sources, once a frame: their lookups sent (`world::anti_spam`'s
//! `source`), with what is selected now, which is never read for them.

use std::collections::HashSet;
use std::time::Instant;

use uuid::Uuid;

use super::App;

impl App {
    pub(super) fn spam_source_frame(&mut self) {
        let held: HashSet<Uuid> = if self.world.spam_source_reading() {
            (self.build.highlighted(&self.world).into_iter())
                .chain(self.inspect_prims())
                .filter_map(|(i, _)| self.world.objects.get(i).map(|o| o.full_id))
                .collect()
        } else {
            HashSet::new()
        };
        let build = &self.build;
        let commands = self
            .world
            .spam_source_pump(Instant::now(), &held, &|world, key| build.prim_properties_query(world, key));
        for command in commands {
            self.send(command);
        }
    }
}
