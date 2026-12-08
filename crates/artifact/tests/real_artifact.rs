//! Integration test against the real Qwen 3.8-27B `nvfp4full` v2 artifact
//! (the 1,325-object container, ~19 GB). Skips gracefully when the file is
//! not at its machine-local path.
//!
//! Tiers (ADR 0002: the binder must consume *every* object — an unconsumed
//! object is a load failure):
//!   1. Inventory + bind-all (default, cheap — a directory walk, no I/O).
//!   2. Full `CpuDevice` materialization (gated: `IGNIS_TEST_FULL_MATERIALIZE=1`).
//!   3. `CudaDevice` upload (feature `cuda`, gated: `IGNIS_TEST_CUDA=1`; the
//!      RTX 5090 is held by the reference runner — ADR 0006, do not run).

use std::path::PathBuf;

use ignis_artifact::{
    bind_model_scope_27b, bind_model_scope_27b_with, bind_text_scope_27b, dflash2_scope_27b,
    materialize, text_scope_27b, vision_scope_27b, Binder, CpuDevice, DraftModule,
    MaterializationPlan, ModelScope, VisionResidency, NumericFormat, Object, OUT_OF_SCOPE_TEXT_NAMES, Reader,
    StorageLayout, bind_model_scope_27b_on_device, Residence, vision_host_mapped_bytes,
};
use ignis_artifact::machine_path;
#[cfg(feature = "cuda")]
use ignis_artifact::CudaDevice;

/// The fork-local model cache (the artifact the reference `ninfer-serve` loaded).
fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }

/// Open the real artifact, or `None` (with a skip note) when it is absent.
fn open_or_skip() -> Option<Reader> {
    let path = &artifact();
    if !path.exists() {
        eprintln!("skip: {} does not exist", artifact().display());
        return None;
    }
    Some(
        Reader::open(path)
            .unwrap_or_else(|e| panic!("open {}: {e}", artifact().display())),
    )
}

/// Bind every object in the directory against its own descriptor, place each
/// (device tensors -> the device arena, resources -> host-retained), and
/// finish. ADR 0002: an unconsumed object is a load failure, so `finish()`
/// must succeed (zero unconsumed, zero unplanned).
fn bind_all(reader: &Reader) -> Result<MaterializationPlan, String> {
    let mut binder = Binder::new(reader);
    for object in reader.objects() {
        match object {
            Object::Tensor(t) => {
                let handle = binder
                    .require_tensor(&t.name, t.format, t.layout, &t.shape)
                    .map_err(|e| e.to_string())?;
                binder
                    .materialize_on_device(handle)
                    .map_err(|e| e.to_string())?;
            }
            Object::Resource(r) => {
                let handle = binder
                    .require_resource(&r.name, r.encoding)
                    .map_err(|e| e.to_string())?;
                binder
                    .retain_on_host(handle)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    binder.finish().map_err(|e| e.to_string())
}

#[test]
fn real_nvfp4full_inventory_and_bind_all() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };

    // 1,319 tensors + 6 frontend resources = 1,325 objects.
    let objects = reader.objects();
    let tensors = objects.iter().filter(|o| matches!(o, Object::Tensor(_))).count();
    let resources = objects.iter().filter(|o| matches!(o, Object::Resource(_))).count();
    assert_eq!(objects.len(), 1325, "expected 1325 objects");
    assert_eq!(tensors, 1319);
    assert_eq!(resources, 6);

    assert_eq!(reader.identity().model_id, "qwen3.8-27b");

    // The 6 frontend resources carry the tokenizer + chat template (ADR 0002:
    // the engine reads them straight from the container).
    let resource_names: Vec<&str> = objects
        .iter()
        .filter_map(|o| match o {
            Object::Resource(r) => Some(r.name.as_str()),
            _ => None,
        })
        .collect();
    for expected in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
        assert!(
            resource_names.iter().any(|n| n.contains(expected)),
            "expected a resource containing '{expected}'; got {resource_names:?}"
        );
    }

    // Every NVFP4 tensor must use the blockscale layout.
    let nvfp4: Vec<&ignis_artifact::TensorDescriptor> = objects
        .iter()
        .filter_map(|o| match o {
            Object::Tensor(t) if t.format == NumericFormat::Nvfp4 => Some(t),
            _ => None,
        })
        .collect();
    assert!(!nvfp4.is_empty(), "expected NVFP4 tensors");
    for t in &nvfp4 {
        assert_eq!(
            t.layout,
            StorageLayout::BlockScaleK16M128x4V1,
            "NVFP4 tensor {} must use the blockscale layout",
            t.name
        );
    }

    // ADR 0002: bind *every* object (zero unconsumed) and finish.
    let plan = bind_all(&reader).expect("all objects consumed (ADR 0002)");
    assert_eq!(plan.object_count, 1325);
    assert_eq!(plan.device_objects.len(), 1319);
    assert_eq!(plan.host_objects.len(), 6);
    assert!(plan.device_capacity_bytes > 0);
}

/// The 27B text-scope inventory (the A1 normalization's input table,
/// `inventory.rs`) matches the container's actual directory (ADR 0002:
/// the container is the authority — the generated table must project
/// exactly the in-scope text objects: the same names, formats, and
/// shapes). Tier 1 (cheap: a directory walk, no payload I/O).
#[test]
fn real_nvfp4full_text_scope_inventory_matches() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };

    // The artifact's in-scope text tensors (the `text/*` objects minus the
    // out-of-scope draft-head pair — spec 04's v1 text scope).
    let mut actual: Vec<(String, NumericFormat, Vec<u64>)> = reader
        .objects()
        .iter()
        .filter_map(|o| match o {
            Object::Tensor(t)
                if t.name.starts_with("text/")
                    && !OUT_OF_SCOPE_TEXT_NAMES.iter().any(|n| t.name == *n) =>
            {
                Some((t.name.clone(), t.format, t.shape.clone()))
            }
            _ => None,
        })
        .collect();
    actual.sort_by(|a, b| a.0.cmp(&b.0));

    // The generated inventory (906 in-scope tensors, spec 04).
    let mut expected: Vec<(String, NumericFormat, Vec<u64>)> = text_scope_27b()
        .iter()
        .map(|e| (e.name.to_string(), e.format, e.shape.to_vec()))
        .collect();
    expected.sort_by(|a, b| a.0.cmp(&b.0));

    assert_eq!(
        expected.len(),
        actual.len(),
        "the in-scope text tensor count (the 906-tensor table)"
    );
    for (e, a) in expected.iter().zip(actual.iter()) {
        let (e_name, e_fmt, e_shape) = e;
        let (a_name, a_fmt, a_shape) = a;
        assert_eq!(e_name, a_name, "the name sets match");
        assert_eq!(
            e_fmt, a_fmt,
            "{a_name}: the format (the container's authority, ADR 0002)"
        );
        assert_eq!(
            e_shape, a_shape,
            "{a_name}: the shape (the container's authority, ADR 0002)"
        );
    }
}

/// The DFlash2 module table (`inventory::dflash2_scope_27b`, P5-02, GitHub
/// #150) matches the container's `dflash2/*` objects: the same 66 names,
/// formats, layouts and shapes. Tier 1.
#[test]
fn real_nvfp4full_dflash2_inventory_matches() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    let mut actual: Vec<(String, NumericFormat, StorageLayout, Vec<u64>)> = reader
        .objects()
        .iter()
        .filter_map(|o| match o {
            Object::Tensor(t) if t.name.starts_with("dflash2/") => {
                Some((t.name.clone(), t.format, t.layout, t.shape.clone()))
            }
            _ => None,
        })
        .collect();
    actual.sort_by(|a, b| a.0.cmp(&b.0));
    let mut expected: Vec<(String, NumericFormat, StorageLayout, Vec<u64>)> = dflash2_scope_27b()
        .iter()
        .map(|e| (e.name.to_string(), e.format, e.layout, e.shape.to_vec()))
        .collect();
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(expected, actual, "the dflash2 module table is the container's (ADR 0002)");
}

/// With the drafter selected, the plan consumes every `dflash2/*` object and
/// changes nothing about the text scope's placements; without it, the plan is
/// exactly `bind_text_scope_27b`'s (P5-02, GitHub #150). Tier 1: binding
/// plans placements, it reads no payload.
#[test]
fn real_nvfp4full_dflash2_plan_extends_the_text_plan() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    // Today's binding spelled out here, independently of the code under test
    // (which `bind_text_scope_27b` now delegates to): require + place every
    // text-scope entry in inventory order, the token embedding in mapped host
    // memory (ADR 0062).
    let mut binder = Binder::new(&reader);
    let mut text_handles = Vec::new();
    for e in text_scope_27b() {
        let handle = binder
            .require_tensor(e.name, e.format, e.layout, e.shape)
            .unwrap_or_else(|err| panic!("{}: {err}", e.name));
        if e.name == "text/token_embedding" {
            binder.place_in_host_mapped(handle).expect("place");
        } else {
            binder.materialize_on_device(handle).expect("place");
        }
        text_handles.push(handle);
    }
    let text_plan = binder.plan();
    assert_eq!(text_plan.object_count, 906);

    let (off_plan, off_handles) = bind_model_scope_27b(&reader, None).expect("bind, no drafter");
    assert_eq!(off_plan, text_plan, "no drafter: byte-identical to today's plan");
    assert_eq!(off_handles, text_handles);
    let (wrapper_plan, _) = bind_text_scope_27b(&reader).expect("bind text scope");
    assert_eq!(wrapper_plan, text_plan);

    let (plan, handles) =
        bind_model_scope_27b(&reader, Some(DraftModule::Dflash2)).expect("bind with dflash2");
    assert_eq!(plan.object_count, text_plan.object_count + 66);
    assert_eq!(&handles[..text_handles.len()], text_handles.as_slice());
    assert_eq!(
        &plan.device_objects[..text_plan.device_objects.len()],
        text_plan.device_objects.as_slice(),
        "every text placement keeps its offset"
    );
    let drafter_names: std::collections::BTreeSet<&str> = plan.device_objects
        [text_plan.device_objects.len()..]
        .iter()
        .map(|p| reader.objects()[p.handle.index].name())
        .collect();
    let every_dflash2: std::collections::BTreeSet<&str> = reader
        .objects()
        .iter()
        .map(|o| o.name())
        .filter(|n| n.starts_with("dflash2/"))
        .collect();
    assert_eq!(drafter_names, every_dflash2, "every dflash2/* object, and nothing else");

    // The shortlist proposal head: the same drafter plan, then the two
    // out-of-scope text objects, in the container's stored formats.
    let (shortlist_plan, shortlist_handles) =
        bind_model_scope_27b(&reader, Some(DraftModule::Dflash2ShortlistHead))
            .expect("bind with the shortlist head");
    assert_eq!(shortlist_plan.object_count, plan.object_count + 2);
    assert_eq!(&shortlist_handles[..handles.len()], handles.as_slice());
    assert_eq!(
        &shortlist_plan.device_objects[..plan.device_objects.len()],
        plan.device_objects.as_slice(),
        "every drafter placement keeps its offset"
    );
    let head_names: Vec<&str> = shortlist_plan.device_objects[plan.device_objects.len()..]
        .iter()
        .map(|p| reader.objects()[p.handle.index].name())
        .collect();
    assert_eq!(head_names, OUT_OF_SCOPE_TEXT_NAMES);
}

/// ADR 0062 on the real artifact: the token embedding, and only it, leaves
/// the device arena for the mapped host allocation -- the VRAM plan's weights
/// line drops by the table's 1,350,860,800 bytes (5,440 per row), while the
/// mapped allocation holds the table's aligned file span. Every other tensor
/// keeps its bytes and order. Tier 1: binding plans placements.
#[test]
fn real_nvfp4full_the_token_embedding_leaves_the_device_arena() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    const TABLE_BYTES: u64 = 248_320 * 5_440;
    for scope in [ModelScope::default(), ModelScope { draft: Some(DraftModule::Dflash2), vision: true, vision_residency: VisionResidency::Device, fp8_exceptions: false }] {
        let (mapped, handles) = bind_model_scope_27b_with(&reader, scope).expect("bind");
        let (on_device, device_handles) = bind_model_scope_27b_on_device(&reader, scope).expect("bind on device");
        assert_eq!(handles, device_handles, "the same objects, in the same order");
        assert_eq!(mapped.host_mapped_objects.len(), 1);
        let table = mapped.host_mapped_objects[0];
        assert_eq!(reader.objects()[table.handle.index].name(), "text/token_embedding");
        assert_eq!(table.bytes, TABLE_BYTES);
        assert!(
            (TABLE_BYTES..TABLE_BYTES + 8192).contains(&mapped.host_mapped_capacity_bytes),
            "the table's aligned span: {}",
            mapped.host_mapped_capacity_bytes
        );
        assert_eq!(on_device.host_mapped_capacity_bytes, 0);
        assert_eq!(mapped.device_objects.len() + 1, on_device.device_objects.len());
        let saved = on_device.device_capacity_bytes - mapped.device_capacity_bytes;
        assert!((TABLE_BYTES..TABLE_BYTES + 256).contains(&saved), "{scope:?}: {saved}");
    }
    for entry in text_scope_27b() {
        let host = entry.residence == Residence::HostMapped;
        assert_eq!(host, entry.name == "text/token_embedding", "{}", entry.name);
    }
}

/// ADR 0075 (GitHub #414) on the real artifact: under the `host` vision
/// residency the tower's 333 tensors leave the device arena for the mapped
/// host allocation beside the token embedding -- the VRAM plan's weights line
/// drops by the tower's 295,711,648 bytes (and the device arena's alignment
/// between them), and the host plan's tower line is the tower's spans with
/// their 4 KiB padding, apart from the table's. Tier 1: binding plans
/// placements.
#[test]
fn real_nvfp4full_the_host_residency_moves_the_vision_tower_to_the_mapped_allocation() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    const TOWER_BYTES: u64 = 295_711_648;
    for draft in [None, Some(DraftModule::Dflash2)] {
        let scope = |vision_residency| ModelScope { draft, vision: true, vision_residency, fp8_exceptions: false };
        let (host, host_handles) = bind_model_scope_27b_with(&reader, scope(VisionResidency::Host)).expect("bind host");
        let (device, device_handles) =
            bind_model_scope_27b_with(&reader, scope(VisionResidency::Device)).expect("bind device");
        assert_eq!(host_handles, device_handles, "the same objects, in the same order");
        let tower: Vec<_> = host
            .host_mapped_objects
            .iter()
            .filter(|o| reader.objects()[o.handle.index].name().starts_with("vision/"))
            .collect();
        assert_eq!(tower.len(), vision_scope_27b().len());
        assert_eq!(tower.iter().map(|o| o.bytes).sum::<u64>(), TOWER_BYTES, "the tower's payloads");
        let saved = device.device_capacity_bytes - host.device_capacity_bytes;
        assert!((TOWER_BYTES..TOWER_BYTES + 333 * 256).contains(&saved), "{draft:?}: {saved}");
        // The host plan's line: the tower's spans, which the token
        // embedding's line does not take.
        let spans = vision_host_mapped_bytes(&reader, &host);
        assert_eq!(spans, host.host_mapped_capacity_bytes - device.host_mapped_capacity_bytes);
        assert_eq!(spans, tower.iter().map(|o| o.span_bytes).sum::<u64>());
        assert!((TOWER_BYTES..TOWER_BYTES + 333 * 8192).contains(&spans), "{spans}");
        eprintln!("vision tower: {TOWER_BYTES} B of payload, {spans} B of spans, {saved} B off the device arena");
        assert_eq!(vision_host_mapped_bytes(&reader, &device), 0, "on the device, no host line");
    }
}

/// The vision tower's table (`inventory::vision_scope_27b`, GitHub #177)
/// matches the container's `vision/*` objects: the same 333 names, formats,
/// layouts and shapes. Tier 1.
#[test]
fn real_nvfp4full_vision_inventory_matches() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    let mut actual: Vec<(String, NumericFormat, StorageLayout, Vec<u64>)> = reader
        .objects()
        .iter()
        .filter_map(|o| match o {
            Object::Tensor(t) if t.name.starts_with("vision/") => {
                Some((t.name.clone(), t.format, t.layout, t.shape.clone()))
            }
            _ => None,
        })
        .collect();
    actual.sort_by(|a, b| a.0.cmp(&b.0));
    let mut expected: Vec<(String, NumericFormat, StorageLayout, Vec<u64>)> = vision_scope_27b()
        .iter()
        .map(|e| (e.name.to_string(), e.format, e.layout, e.shape.to_vec()))
        .collect();
    expected.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(expected, actual, "the vision table is the container's (ADR 0002)");
}

/// With vision selected, the plan consumes every `vision/*` object (none left
/// unconsumed) and moves no text or drafter placement; without it, no vision
/// object is in the plan (GitHub #177). Tier 1: binding plans placements.
#[test]
fn real_nvfp4full_vision_plan_extends_the_model_plan() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    let name_of = |plan: &MaterializationPlan, from: usize| -> std::collections::BTreeSet<String> {
        plan.device_objects[from..]
            .iter()
            .map(|p| reader.objects()[p.handle.index].name().to_owned())
            .collect()
    };
    let every_vision: std::collections::BTreeSet<String> = reader
        .objects()
        .iter()
        .map(|o| o.name().to_owned())
        .filter(|n| n.starts_with("vision/"))
        .collect();

    for draft in [None, Some(DraftModule::Dflash2)] {
        let (base_plan, base_handles) = bind_model_scope_27b(&reader, draft).expect("bind, no vision");
        assert!(
            name_of(&base_plan, 0).iter().all(|n| !n.starts_with("vision/")),
            "no vision object without the option ({draft:?})"
        );
        let (plan, handles) =
            bind_model_scope_27b_with(&reader, ModelScope { draft, vision: true, vision_residency: VisionResidency::Device, fp8_exceptions: false }).expect("bind with vision");
        assert_eq!(plan.object_count, base_plan.object_count + vision_scope_27b().len());
        assert_eq!(&handles[..base_handles.len()], base_handles.as_slice());
        assert_eq!(
            &plan.device_objects[..base_plan.device_objects.len()],
            base_plan.device_objects.as_slice(),
            "every text (and drafter) placement keeps its offset ({draft:?})"
        );
        assert_eq!(
            name_of(&plan, base_plan.device_objects.len()),
            every_vision,
            "every vision/* object, and nothing else ({draft:?})"
        );
    }
}

/// Full `CpuDevice` materialization of the whole artifact. Gated: it
/// allocates several GB of host RAM and reads the entire file, so it only
/// runs when `IGNIS_TEST_FULL_MATERIALIZE=1` is set.
#[test]
fn real_nvfp4full_full_cpu_materialization() {
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    if std::env::var("IGNIS_TEST_FULL_MATERIALIZE").is_err() {
        eprintln!("skip: set IGNIS_TEST_FULL_MATERIALIZE=1 to run the full CpuDevice materialization");
        return;
    }
    let plan = bind_all(&reader).expect("all objects consumed (ADR 0002)");
    let mut device = CpuDevice::new();
    let artifact = materialize(&reader, &plan, &mut device, None).expect("materialize");
    let stats = artifact.stats();
    assert_eq!(stats.tensor_count, 1319);
    assert_eq!(stats.resource_count, 6);
    assert!(stats.device_capacity_bytes > 0);
    assert!(stats.h2d_bytes > 0);
    assert!(stats.peak_staging_bytes > 0);
}

/// `CudaDevice` upload path (feature `cuda`). The RTX 5090 runs one process
/// at a time (ADR 0006), so this skips unless explicitly enabled with a free
/// GPU.
#[cfg(feature = "cuda")]
#[test]
fn real_nvfp4full_cuda_device() {
    if std::env::var("IGNIS_TEST_CUDA").is_err() {
        eprintln!("skip: set IGNIS_TEST_CUDA=1 (GPU must be free) to run the CudaDevice path");
        return;
    }
    let reader = match open_or_skip() {
        Some(r) => r,
        None => return,
    };
    let plan = bind_all(&reader).expect("all objects consumed (ADR 0002)");
    let mut device = CudaDevice::create(0).expect("CUDA driver available");
    let artifact = materialize(&reader, &plan, &mut device, None).expect("materialize");
    let stats = artifact.stats();
    assert!(stats.device_capacity_bytes > 0);
    assert_eq!(stats.tensor_count, 1319);
}

/// Regression test (GitHub #70's discovery, `.scratch` review 2026-09-07):
/// `ignis_device_alloc` had no `cudaFree` counterpart, so every device
/// allocation leaked for the process's life — sequential in-process model
/// loads (the `openai_http_gpu.rs` test harness) accumulated one ~19 GB
/// arena per load. Pins `Device::deallocate` actually returns memory to the
/// device instead of only checking it compiles.
#[cfg(feature = "cuda")]
#[test]
fn cuda_device_deallocate_returns_the_allocation() {
    use ignis_artifact::Device;

    if std::env::var("IGNIS_TEST_CUDA").is_err() {
        eprintln!("skip: set IGNIS_TEST_CUDA=1 (GPU must be free) to run the CudaDevice path");
        return;
    }
    let mut device = CudaDevice::create(0).expect("CUDA driver available");

    let before = device.free_bytes().expect("CUDA reports free VRAM") as i64;
    // Large enough that a leak is unmistakable against measurement noise
    // (background driver bookkeeping between the two free_bytes() calls).
    const ALLOC_BYTES: i64 = 1024 * 1024 * 1024; // 1 GiB
    let buffer = device.allocate(ALLOC_BYTES as u64).expect("allocate 1 GiB");
    let after_alloc = device.free_bytes().expect("CUDA reports free VRAM") as i64;
    assert!(
        before - after_alloc >= ALLOC_BYTES - 64 * 1024 * 1024,
        "allocating 1 GiB must reduce free VRAM by roughly that much: before={before} after={after_alloc}"
    );

    device.deallocate(buffer).expect("deallocate");
    let after_free = device.free_bytes().expect("CUDA reports free VRAM") as i64;
    // A leaked allocation would leave ~1 GiB still missing here, not noise.
    assert!(
        after_free - after_alloc >= ALLOC_BYTES - 128 * 1024 * 1024,
        "deallocate must return the allocation to the device: after_alloc={after_alloc} after_free={after_free}"
    );
}