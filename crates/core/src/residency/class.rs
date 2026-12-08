//! The unit residency moves and the slot classes it falls into.
//!
//! The unit is one **expert projection**: an expert's fused gate/up plane or
//! its down plane. Its byte size is fixed by its shape and its **expert
//! format** (GitHub #846): trellis at its expert's K (spec flash-next/01's
//! layout: tiles and channel scales in one 4 KiB-aligned range), or NVFP4. So
//! a class is a projection shape in one format, and every slot of a class's
//! pool is interchangeable. Trellis makes eight classes (two shapes × four K),
//! NVFP4 two. A file declares one expert format for its routed experts, so a
//! load has one [`ClassSet`], whose classes fill the eight class slots every
//! per-class array (and the leaf's `IGNIS_RESIDENCY_CLASSES`) holds:
//! gate/up's four, then down's four, an NVFP4 class at its projection's first.

use ignis_artifact::flash_next::{ExpertFormat, TrellisK};

/// Which plane of an expert a projection is. Gate/up sorts before down,
/// as the artifact orders them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Projection {
    /// The fused gate/up plane, hidden → 2 × intermediate.
    GateUp,
    /// The down plane, intermediate → hidden.
    Down,
}

impl Projection {
    pub const ALL: [Projection; 2] = [Projection::GateUp, Projection::Down];

    pub fn as_str(self) -> &'static str {
        match self {
            Projection::GateUp => "gate_up",
            Projection::Down => "down",
        }
    }
}

/// An expert projection's trellis bit width (ADR 0044).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KBits {
    K2,
    /// The mul1 codebook's half step.
    K2_5,
    K3,
    K4,
}

impl KBits {
    pub const ALL: [KBits; 4] = [KBits::K2, KBits::K2_5, KBits::K3, KBits::K4];

    /// Bits per weight, in half bits (4, 5, 6, 8), so arithmetic on K stays
    /// in integers.
    pub fn half_bits(self) -> u32 {
        match self {
            KBits::K2 => 4,
            KBits::K2_5 => 5,
            KBits::K3 => 6,
            KBits::K4 => 8,
        }
    }

    /// The K whose [`KBits::half_bits`] is `half_bits` — the artifact's
    /// `k2` field (flash-next-layout.md §3) — if it is one of the four.
    pub fn from_half_bits(half_bits: u32) -> Option<KBits> {
        KBits::ALL.into_iter().find(|k| k.half_bits() == half_bits)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            KBits::K2 => "k2",
            KBits::K2_5 => "k2_5",
            KBits::K3 => "k3",
            KBits::K4 => "k4",
        }
    }

    /// The artifact's spelling of this K.
    pub const fn trellis_k(self) -> TrellisK {
        match self {
            KBits::K2 => TrellisK::K2,
            KBits::K2_5 => TrellisK::K2p5,
            KBits::K3 => TrellisK::K3,
            KBits::K4 => TrellisK::K4,
        }
    }

    /// The K the artifact spells `k`.
    pub const fn of(k: TrellisK) -> KBits {
        match k {
            TrellisK::K2 => KBits::K2,
            TrellisK::K2p5 => KBits::K2_5,
            TrellisK::K3 => KBits::K3,
            TrellisK::K4 => KBits::K4,
        }
    }
}

/// One slot class: a projection shape in one expert format, trellis at one K
/// or NVFP4, hence one byte size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KClass {
    pub projection: Projection,
    pub format: ExpertFormat,
}

impl KClass {
    /// The class slots of a load: every per-class array's length.
    pub const COUNT: usize = 8;

    /// The trellis classes: gate/up at K = 2, 2.5, 3, 4, then down at the
    /// same four, each at its slot ([`ClassSet::Trellis`]).
    pub const ALL: [KClass; Self::COUNT] = [
        KClass::new(Projection::GateUp, KBits::K2),
        KClass::new(Projection::GateUp, KBits::K2_5),
        KClass::new(Projection::GateUp, KBits::K3),
        KClass::new(Projection::GateUp, KBits::K4),
        KClass::new(Projection::Down, KBits::K2),
        KClass::new(Projection::Down, KBits::K2_5),
        KClass::new(Projection::Down, KBits::K3),
        KClass::new(Projection::Down, KBits::K4),
    ];

    /// NVFP4's classes: gate/up, then down, each at its projection's first
    /// slot ([`ClassSet::Nvfp4`]).
    pub const NVFP4: [KClass; 2] =
        [KClass::of(Projection::GateUp, ExpertFormat::Nvfp4), KClass::of(Projection::Down, ExpertFormat::Nvfp4)];

    /// The trellis class of `projection` at `k`.
    pub const fn new(projection: Projection, k: KBits) -> Self {
        Self::of(projection, ExpertFormat::Trellis(k.trellis_k()))
    }

    pub const fn of(projection: Projection, format: ExpertFormat) -> Self {
        Self { projection, format }
    }

    /// The class's trellis K; `None` in another format.
    pub fn k(self) -> Option<KBits> {
        self.format.trellis_k().map(KBits::of)
    }

    /// The class's slot, its position in every per-class array: gate/up's
    /// four then down's four, a trellis class at its K's ([`KClass::ALL`]),
    /// an NVFP4 class at its projection's first. Unique within a
    /// [`ClassSet`], which is all a load has.
    pub fn index(self) -> usize {
        let shape = match self.projection {
            Projection::GateUp => 0,
            Projection::Down => 4,
        };
        let at = match self.k() {
            Some(KBits::K2) | None => 0,
            Some(KBits::K2_5) => 1,
            Some(KBits::K3) => 2,
            Some(KBits::K4) => 3,
        };
        shape + at
    }

    /// The `class` label value, the projection and the format: `gate_up_k2`
    /// … `down_k4` for trellis, `gate_up_nvfp4` and `down_nvfp4` (ADR 0017's
    /// bounded cardinality).
    pub fn as_str(self) -> &'static str {
        const TRELLIS: [&str; KClass::COUNT] = [
            "gate_up_k2",
            "gate_up_k2_5",
            "gate_up_k3",
            "gate_up_k4",
            "down_k2",
            "down_k2_5",
            "down_k3",
            "down_k4",
        ];
        match (self.format, self.projection) {
            (ExpertFormat::Trellis(_), _) => TRELLIS[self.index()],
            (ExpertFormat::Nvfp4, Projection::GateUp) => "gate_up_nvfp4",
            (ExpertFormat::Nvfp4, Projection::Down) => "down_nvfp4",
        }
    }
}

/// The classes a load's routed experts fall into: those of their expert
/// format, which a file declares once for all of them. The plan line, the
/// load's logs and the server's counters name these classes, so a trellis load reads as
/// it always did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClassSet {
    /// The eight trellis classes, [`KClass::ALL`].
    #[default]
    Trellis,
    /// NVFP4's two, [`KClass::NVFP4`].
    Nvfp4,
}

impl ClassSet {
    /// The set whose classes `format` makes.
    pub fn of(format: ExpertFormat) -> Self {
        match format {
            ExpertFormat::Trellis(_) => ClassSet::Trellis,
            ExpertFormat::Nvfp4 => ClassSet::Nvfp4,
        }
    }

    /// Its classes, in slot order.
    pub fn classes(self) -> &'static [KClass] {
        match self {
            ClassSet::Trellis => &KClass::ALL,
            ClassSet::Nvfp4 => &KClass::NVFP4,
        }
    }

    /// The class at `slot`, `None` for a slot the set leaves empty.
    pub fn class_at(self, slot: usize) -> Option<KClass> {
        self.classes().iter().copied().find(|c| c.index() == slot)
    }

    /// The expert format's name: `trellis` or `nvfp4`.
    pub fn as_str(self) -> &'static str {
        match self {
            ClassSet::Trellis => "trellis",
            ClassSet::Nvfp4 => "nvfp4",
        }
    }
}

/// One expert projection: (layer, expert, plane). The derived order —
/// layer, then expert, then gate/up before down — is the **canonical key
/// order** every tie-break and every reported sequence in this module uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProjectionId {
    pub layer: u16,
    pub expert: u16,
    pub projection: Projection,
}

impl ProjectionId {
    pub const fn new(layer: u16, expert: u16, projection: Projection) -> Self {
        Self {
            layer,
            expert,
            projection,
        }
    }
}

/// A map of the experts' formats the catalog refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogMismatch {
    /// It does not cover the model's experts exactly.
    Count { expected: usize, got: usize },
    /// It holds two expert formats: a file declares one for its routed
    /// experts, and their classes would share slots.
    Formats { first: ClassSet, other: ClassSet },
}

impl std::fmt::Display for CatalogMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CatalogMismatch::Count { expected, got } => {
                write!(f, "the K map names {got} experts, the model has {expected}")
            }
            CatalogMismatch::Formats { first, other } => write!(
                f,
                "the routed experts are in two expert formats, {} and {}: a file declares one for all of them",
                first.as_str(),
                other.as_str()
            ),
        }
    }
}

impl std::error::Error for CatalogMismatch {}

/// Every routed expert's format for each plane (trellis with its K, or
/// NVFP4), and the byte size of one slot of each class: what residency knows
/// about the artifact's experts. Both come from the artifact (its expert
/// index and sidecar); this module never derives a size from a formula of
/// its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertCatalog {
    layers: u16,
    experts: u16,
    /// `(gate/up format, down format)` per expert, layer-major.
    formats: Vec<(ExpertFormat, ExpertFormat)>,
    set: ClassSet,
    slot_bytes: [u64; KClass::COUNT],
}

impl ExpertCatalog {
    /// A trellis catalog: `k_map` holds `layers × experts` entries,
    /// layer-major; `slot_bytes` is indexed by slot ([`KClass::index`]).
    pub fn new(
        layers: u16,
        experts: u16,
        k_map: Vec<(KBits, KBits)>,
        slot_bytes: [u64; KClass::COUNT],
    ) -> Result<Self, CatalogMismatch> {
        let formats = k_map
            .into_iter()
            .map(|(gate_up, down)| (ExpertFormat::Trellis(gate_up.trellis_k()), ExpertFormat::Trellis(down.trellis_k())))
            .collect();
        Self::with_formats(layers, experts, formats, slot_bytes)
    }

    /// A catalog of `formats`, `layers × experts` entries, layer-major, all
    /// of one expert format ([`ClassSet`]); `slot_bytes` is indexed by slot.
    pub fn with_formats(
        layers: u16,
        experts: u16,
        formats: Vec<(ExpertFormat, ExpertFormat)>,
        slot_bytes: [u64; KClass::COUNT],
    ) -> Result<Self, CatalogMismatch> {
        let expected = usize::from(layers) * usize::from(experts);
        if formats.len() != expected {
            return Err(CatalogMismatch::Count { expected, got: formats.len() });
        }
        let set = formats.first().map_or(ClassSet::Trellis, |&(gate_up, _)| ClassSet::of(gate_up));
        if let Some(other) = formats.iter().flat_map(|&(g, d)| [g, d]).map(ClassSet::of).find(|&s| s != set) {
            return Err(CatalogMismatch::Formats { first: set, other });
        }
        Ok(Self {
            layers,
            experts,
            formats,
            set,
            slot_bytes,
        })
    }

    pub fn layers(&self) -> u16 {
        self.layers
    }

    pub fn experts(&self) -> u16 {
        self.experts
    }

    /// The classes its experts fall into.
    pub fn class_set(&self) -> ClassSet {
        self.set
    }

    /// Its classes, in slot order: what its plan line and the server's counters name.
    pub fn classes(&self) -> &'static [KClass] {
        self.set.classes()
    }

    /// Whether the catalog has this projection's layer and expert.
    pub fn contains(&self, id: ProjectionId) -> bool {
        id.layer < self.layers && id.expert < self.experts
    }

    /// The projection's class. Panics outside the catalog: callers check
    /// [`ExpertCatalog::contains`] at their boundary.
    pub fn class_of(&self, id: ProjectionId) -> KClass {
        let (gate_up, down) =
            self.formats[usize::from(id.layer) * usize::from(self.experts) + usize::from(id.expert)];
        match id.projection {
            Projection::GateUp => KClass::of(Projection::GateUp, gate_up),
            Projection::Down => KClass::of(Projection::Down, down),
        }
    }

    /// One slot of `class`, in bytes.
    pub fn slot_bytes(&self, class: KClass) -> u64 {
        self.slot_bytes[class.index()]
    }

    /// One slot of the class at `slot`, in bytes: every per-class array's
    /// position, whichever class fills it.
    pub fn slot_bytes_at(&self, slot: usize) -> u64 {
        self.slot_bytes[slot]
    }

    /// What copying this projection moves.
    pub fn bytes(&self, id: ProjectionId) -> u64 {
        self.slot_bytes(self.class_of(id))
    }

    /// How many projections each class holds, indexed by slot.
    pub fn class_counts(&self) -> [u64; KClass::COUNT] {
        let mut counts = [0u64; KClass::COUNT];
        for &(gate_up, down) in &self.formats {
            counts[KClass::of(Projection::GateUp, gate_up).index()] += 1;
            counts[KClass::of(Projection::Down, down).index()] += 1;
        }
        counts
    }

    /// Every projection's bytes: the pinned host expert pool's size, and the
    /// VRAM cache that holds every expert (a device-only load, ADR 0054).
    pub fn total_bytes(&self) -> u64 {
        self.class_counts()
            .iter()
            .zip(self.slot_bytes)
            .map(|(count, bytes)| count * bytes)
            .sum()
    }

    /// The bytes of every projection of one layer: the most a prefill chunk
    /// can touch there.
    pub fn layer_bytes(&self, layer: u16) -> u64 {
        let experts = usize::from(self.experts);
        self.formats[usize::from(layer) * experts..(usize::from(layer) + 1) * experts]
            .iter()
            .map(|&(gate_up, down)| {
                self.slot_bytes(KClass::of(Projection::GateUp, gate_up))
                    + self.slot_bytes(KClass::of(Projection::Down, down))
            })
            .sum()
    }
}
