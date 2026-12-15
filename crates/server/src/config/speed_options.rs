//! The speed options (GitHub #886): the options that make a model faster
//! and move the bits of its answers, one group behind one switch,
//! `--speed-options on` (`speed.options`).
//!
//! Each option keeps its own field, off by default and judged by the quality
//! rule before the owner turns it on. The switch turns on every option its
//! own field leaves unset, on the models the option names; an option's own
//! field, set by any source the operator writes, wins over it. Promoting one
//! option to the default changes that option's own default, nothing here.
//!
//! [`MEMBERS`] is the one place an option joins the group: the resolver
//! ([`super::source::Resolver::field`]), the load's line
//! ([`SpeedOptions::line`]), `ignis_speed_option_info` and the guide's page
//! all read it.

use ignis_core::compute::ModelFamily;
use serde_json::Value;

use super::field::FieldMeta;
use super::profile::CardReading;
use super::source::{Resolution, Source};

/// One option of the group.
#[derive(Debug)]
pub struct Member {
    /// Its own field, `<group>.<name>` as a config file keys it.
    pub group: &'static str,
    pub name: &'static str,
    /// The models the switch turns it on for: never one its field does not
    /// take.
    pub families: &'static [ModelFamily],
    /// The value the switch gives it, as an operator types it. The option is
    /// on wherever its value is this one, whichever source gave it.
    pub on: &'static str,
    /// Whether `card` runs it; with no card read, whether every card does, so
    /// the switch never gives an option some cards cannot run to a card it
    /// did not read. The switch
    /// turns it on only where it runs: elsewhere it keeps its own value, as
    /// a setting is ignored where its feature does not run; named, it is the
    /// operator's, refused by the load where the card cannot run it.
    pub runs_on: fn(Option<&CardReading>) -> bool,
    /// What it changes, as the guide's page names it.
    pub changes: &'static str,
}

/// Every option of the group, in the order the load's line and the metrics
/// name them.
pub const MEMBERS: &[Member] = &[
    // GitHub #880: FP8 activations for a prompt chunk's dense FP8 matrices.
    Member {
        group: "model",
        name: "prefill_dense_activations",
        families: &[ModelFamily::Qwen4_35bA3b],
        on: "fp8",
        runs_on: super::arch::runs_sm120a,
        changes: "a prompt chunk's dense FP8 matrices take FP8 activations",
    },
    // GitHub #881: the dense FP8 matrices in six bits.
    Member {
        group: "model",
        name: "dense_six_bit",
        families: &[ModelFamily::Qwen4_35bA3b],
        on: "true",
        runs_on: |_| true,
        changes: "the dense FP8 matrices are held in six bits",
    },
    // GitHub #949: a prompt chunk's selected rows attended in pairs; `auto`,
    // its default, already runs them on compute capability 12.0, until the
    // spec's KLD verdict sets that default.
    Member {
        group: "model",
        name: "prefill_attention_pairs",
        families: &[ModelFamily::Qwen4_35bA3b],
        on: "on",
        runs_on: super::arch::runs_sm120a,
        changes: "a prompt chunk's selected rows are attended in pairs",
    },
];

/// The switch's own field, `speed.options`.
pub fn switch() -> &'static FieldMeta {
    super::schema::field("speed", "options").expect("a declared field")
}

/// The member `meta` is, where the switch turns it on for `family`.
pub fn member_for(meta: &FieldMeta, family: ModelFamily) -> Option<&'static Member> {
    MEMBERS.iter().find(|member| member.group == meta.group && member.name == meta.name && member.families.contains(&family))
}

/// One option's state on a load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptionState {
    /// Its field, `<group>.<name>`.
    pub key: String,
    /// The value the load runs, as a config file writes it.
    pub value: String,
    /// The value is the option's "on" one.
    pub on: bool,
    /// Where the value came from ([`Source::as_str`]: `speed_options` for
    /// the switch, `default` for the hardcoded default).
    pub source: &'static str,
    /// The spelling it came under (the flag, the env var, the file key and
    /// its file), absent for the hardcoded default.
    pub spelling: Option<String>,
}

/// The group's state on a load of one model: the switch, and each option the
/// model takes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpeedOptions {
    /// The model the state is of; `None` before a load said it (nothing is
    /// shown then).
    pub family: Option<ModelFamily>,
    /// The switch is on.
    pub switch: bool,
    /// Each option `family` takes through the switch, in [`MEMBERS`] order.
    pub options: Vec<OptionState>,
}

impl SpeedOptions {
    /// The state `resolution`, resolved for `family`, gives the group.
    pub fn of(resolution: &Resolution, family: ModelFamily) -> Self {
        let rendered = resolution.settings.render();
        let options = MEMBERS
            .iter()
            .filter(|member| member.families.contains(&family))
            .map(|member| {
                let value = match rendered.get(member.group).and_then(|group| group.get(member.name)) {
                    Some(Value::String(text)) => text.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                };
                let origin = resolution.origin(member.group, member.name);
                OptionState {
                    key: format!("{}.{}", member.group, member.name),
                    on: value == member.on,
                    value,
                    source: origin.map_or(Source::Default, |origin| origin.source).as_str(),
                    spelling: origin.map(|origin| origin.spelling.clone()),
                }
            })
            .collect();
        Self { family: Some(family), switch: resolution.settings.speed.options, options }
    }

    /// A load of `family` with the switch on and every option it takes
    /// turned on by it, spelled by the switch's flag: the state the metrics'
    /// reference page and their test bring in.
    pub(crate) fn switched_on(family: ModelFamily) -> Self {
        let options = MEMBERS
            .iter()
            .filter(|member| member.families.contains(&family))
            .map(|member| OptionState {
                key: format!("{}.{}", member.group, member.name),
                value: member.on.to_owned(),
                on: true,
                source: Source::SpeedOptions.as_str(),
                spelling: Some(switch().flag()),
            })
            .collect();
        Self { family: Some(family), switch: true, options }
    }

    /// GitHub #944: the group as a load of a file reports it, once the file's
    /// dense route is resolved (`resolved`, the one value the load runs, as
    /// the card runs it: `ignis_core::model_load::prefill_dense_route_run`,
    /// GitHub #971): the dense option, left `auto` by every source, says
    /// that route, with the file's default as its source and 8-bit as on. A
    /// value any source wrote stays as it is.
    pub fn resolved_dense(mut self, resolved: ignis_core::PrefillDenseActivations) -> Self {
        use ignis_core::PrefillDenseActivations as Route;
        for option in self.options.iter_mut().filter(|option| option.key == "model.prefill_dense_activations" && option.value == "auto") {
            option.value = match resolved {
                Route::Bf16 => "bf16",
                Route::Fp8 | Route::Auto => "fp8",
                Route::Int8 | Route::Int8Below12 => "int8",
            }
            .to_owned();
            option.on = resolved != Route::Bf16;
            option.spelling = Some("the file's default".to_owned());
        }
        self
    }

    /// GitHub #949: the group as a load reports it, once the card's choice of the pairs is made (`runs`, what the
    /// load runs, from the one place the choice is made): the pairs option, left `auto` by every source, says
    /// `on` where the card's plan runs them and `off` where it does not, with the card's plan as its source. A
    /// value any source wrote stays as it is.
    pub fn resolved_pairs(mut self, runs: bool) -> Self {
        for option in self.options.iter_mut().filter(|option| option.key == "model.prefill_attention_pairs" && option.value == "auto") {
            option.value = if runs { "on" } else { "off" }.to_owned();
            option.on = runs;
            option.spelling = Some("the card's plan".to_owned());
        }
        self
    }

    /// The load's `ignis.config.speed_options` line: the switch, how many of
    /// the options the model takes are on, each by name with its value and
    /// where it came from, and, while some are off, the switch that turns
    /// them on.
    pub fn line(&self) -> String {
        let switch = if self.switch { "on" } else { "off" };
        let model = self.family.map_or("this model", ModelFamily::name);
        if self.options.is_empty() {
            return format!("speed options {switch}: none for {model}");
        }
        let on = self.options.iter().filter(|option| option.on).count();
        let mut line = format!("speed options {switch}: {on} of {} on for {model}", self.options.len());
        for (state, named) in [(true, "on"), (false, "off")] {
            let of: Vec<String> = self
                .options
                .iter()
                .filter(|option| option.on == state)
                .map(|option| format!("{} {} ({})", option.key, option.value, option.spelling.as_deref().unwrap_or(option.source)))
                .collect();
            if !of.is_empty() {
                line.push_str(&format!("; {named}: {}", of.join(", ")));
            }
        }
        if !self.switch && on < self.options.len() {
            line.push_str(&format!("; {} on turns them on", self::switch().flag()));
        }
        line
    }

    /// Say [`SpeedOptions::line`] as `ignis.config.speed_options`: once per
    /// load of a text model, a switch's included.
    pub fn log(&self) {
        let named = |state: bool| self.options.iter().filter(|option| option.on == state).map(|option| option.key.as_str()).collect::<Vec<_>>().join(",");
        tracing::info!(
            name: "ignis.config.speed_options",
            switch = self.switch,
            on = self.options.iter().filter(|option| option.on).count(),
            off = self.options.iter().filter(|option| !option.on).count(),
            options_on = %named(true),
            options_off = %named(false),
            "{}",
            self.line()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::schema::{all_fields, field};

    /// Every member is a declared field that takes each family the switch
    /// turns it on for, and its "on" value is one that field reads.
    #[test]
    fn every_member_is_a_field_its_models_take_at_a_value_it_reads() {
        assert!(!MEMBERS.is_empty());
        for member in MEMBERS {
            let meta = field(member.group, member.name).unwrap_or_else(|| panic!("{}.{}: no such field", member.group, member.name));
            assert!(!member.families.is_empty(), "{}: no model", meta.file_key());
            for family in member.families {
                assert!(meta.applies.to(*family), "{}: {family:?} does not take the field", meta.file_key());
            }
            assert!((meta.canonical)(member.on).is_ok(), "{}: `{}` does not parse", meta.file_key(), member.on);
        }
        assert_eq!(all_fields().filter(|meta| meta.group == "speed").count(), 1, "the switch is the group's one field");
    }

    /// GitHub #944: a dense route `auto` left to the file is said as the one
    /// the load runs, from the one value it resolved, with the file's default
    /// as its source; an operator's own value is left as it is.
    #[test]
    fn an_auto_dense_route_is_said_as_the_route_the_load_resolved() {
        use ignis_core::PrefillDenseActivations::{Bf16, Fp8};
        let auto = |source: &'static str| SpeedOptions {
            family: Some(ModelFamily::Qwen4_35bA3b),
            switch: false,
            options: vec![OptionState {
                key: "model.prefill_dense_activations".into(),
                value: "auto".into(),
                on: false,
                source,
                spelling: None,
            }],
        };
        let nvfp4 = auto("default").resolved_dense(Fp8);
        let option = &nvfp4.options[0];
        assert_eq!((option.value.as_str(), option.on, option.source), ("fp8", true, "default"));
        assert!(nvfp4.line().contains("on: model.prefill_dense_activations fp8 (the file's default)"), "{}", nvfp4.line());
        let trellis = auto("default").resolved_dense(Bf16);
        assert!(!trellis.options[0].on && trellis.options[0].value == "bf16");
        let named = SpeedOptions { options: vec![OptionState { value: "bf16".into(), ..auto("flag").options[0].clone() }], ..auto("flag") };
        assert_eq!(named.clone().resolved_dense(Fp8), named, "a value the operator wrote stays");
    }

    /// GitHub #949: a pairs option `auto` left to the card is said as what the card's plan runs, from the one
    /// value the leaf resolved: on where the pairs run, off where not; an operator's own value is left as it is.
    #[test]
    fn an_auto_pairs_option_is_said_as_what_the_card_runs() {
        let auto = |value: &str, source: &'static str| SpeedOptions {
            family: Some(ModelFamily::Qwen4_35bA3b),
            switch: false,
            options: vec![OptionState { key: "model.prefill_attention_pairs".into(), value: value.into(), on: false, source, spelling: None }],
        };
        let blackwell = auto("auto", "default").resolved_pairs(true);
        let option = &blackwell.options[0];
        assert_eq!((option.value.as_str(), option.on, option.source), ("on", true, "default"));
        assert!(blackwell.line().contains("on: model.prefill_attention_pairs on (the card's plan)"), "{}", blackwell.line());
        let ampere = auto("auto", "default").resolved_pairs(false);
        assert!(!ampere.options[0].on && ampere.options[0].value == "off");
        assert!(ampere.line().contains("off: model.prefill_attention_pairs off (the card's plan)"), "{}", ampere.line());
        let named = auto("off", "flag");
        assert_eq!(named.clone().resolved_pairs(true), named, "a value the operator wrote stays");
    }
}
