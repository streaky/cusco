use cusco_executor::{
    ContextSlots, Error, Executor, MappingState, RgbImage, accelerator_memory, logits_identical,
};
use std::path::Path;

fn snapshot_executor(model: &str, window: u32) -> Executor {
    Executor::open_with_requirements(
        model,
        window,
        99,
        None,
        cusco_executor::SlotRequirements::Snapshots,
    )
    .unwrap()
}

#[test]
#[ignore = "requires the pinned external Gemma 4 GGUF and matching projector"]
fn vision_prefill_keeps_mapping_positions_and_rejects_stale_projectors() {
    vision_prefill_lifecycle(None);
}

#[test]
#[ignore = "requires a visible GPU and the pinned external Gemma 4 GGUF and matching projector"]
fn vision_prefill_gpu_hint_keeps_mapping_positions() {
    let devices = accelerator_memory();
    let [device] = devices.as_slice() else {
        panic!("make exactly one GPU visible to exercise mtmd GPU selection");
    };
    vision_prefill_lifecycle(Some(&device.device_id));
}

fn vision_prefill_lifecycle(projector_device: Option<&str>) {
    let model = std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name Gemma 4");
    let projector = std::env::var_os("CUSCO_TEST_PROJECTOR")
        .expect("CUSCO_TEST_PROJECTOR must name its projector");
    let projector = Path::new(&projector);
    let prefer_gpu = projector_device.is_some();
    let mut executor = match projector_device {
        Some(device) => Executor::open_with_requirements(
            &model,
            1024,
            0, // Exercise GPU projection independently of the text model.
            Some(device),
            cusco_executor::SlotRequirements::Snapshots,
        )
        .unwrap(),
        None => snapshot_executor(&model, 1024),
    };
    let root = executor.active_representation().unwrap();
    let prepared = executor.prepare_mapping_fork(&root).unwrap();
    let vision = executor.commit_mapping(prepared).unwrap();
    executor.activate_mapping(&vision).unwrap();

    let red = [255, 0, 0].repeat(96 * 96);
    let blue = [0, 0, 255].repeat(96 * 96);
    let images = [&red[..], &blue[..]].map(|pixels| RgbImage {
        width: 96,
        height: 96,
        pixels,
    });
    let prompt = "First <__cusco_image__> versus second <__cusco_image__>. Which is red?";
    executor.cancel_next_decode_for_proof();
    assert_eq!(
        executor
            .prefill_images(projector, prompt, &images, 4)
            .unwrap_err(),
        Error::Cancelled
    );
    assert_eq!(executor.context_slots().unwrap().used, 0);
    let (first, total, media) = executor
        .prefill_images_with_limit(projector, prompt, &images, 4, 1024, prefer_gpu)
        .unwrap();
    assert!(total > media && media > 0);
    let position = executor
        .describe_representation(&vision)
        .unwrap()
        .represented_position;
    assert_eq!(executor.context_slots().unwrap().used as usize, position);
    assert_eq!(position, total); // Gemma 4 does not use M-RoPE.

    let prepared = executor.prepare_mapping_fork(&vision).unwrap();
    let resumed = executor.commit_mapping(prepared).unwrap();
    let expected = executor.decode(&[first.token]).unwrap();
    executor.activate_mapping(&root).unwrap();
    assert_eq!(executor.context_slots().unwrap().used, 0);
    assert!(
        executor
            .prefill_images(&projector.join("nonexistent"), prompt, &images, 4)
            .is_err()
    );
    assert_eq!(executor.context_slots().unwrap().used, 0);
    assert_eq!(
        executor
            .prefill_images_with_limit(projector, prompt, &images, 4, total + 3, prefer_gpu)
            .unwrap_err(),
        Error::ContextLimit
    );
    assert_eq!(executor.context_slots().unwrap().used, 0);
    let (reordered, reordered_total, reordered_media) = executor
        .prefill_images_with_limit(
            projector,
            prompt,
            &[images[1], images[0]],
            4,
            1024,
            prefer_gpu,
        )
        .unwrap();
    assert_eq!(reordered_total, total);
    assert_eq!(reordered_media, media);
    assert!(!logits_identical(&reordered.logits, &first.logits));

    executor.activate_mapping(&resumed).unwrap();
    assert_eq!(executor.context_slots().unwrap().used as usize, position);
    let actual = executor.decode(&[first.token]).unwrap();
    assert_eq!(actual.token, expected.token);
    assert!(logits_identical(&actual.logits, &expected.logits));
}

#[test]
#[ignore = "requires the pinned external Gemma GGUF"]
fn displaced_host_round_trip_is_exact_and_transactional() {
    let model = std::env::var("CUSCO_TEST_MODEL")
        .expect("CUSCO_TEST_MODEL must name the pinned Gemma GGUF");
    let mut executor = snapshot_executor(&model, 4096);
    let devices = accelerator_memory();
    let allocations = executor.accelerator_allocations().unwrap();
    assert_eq!(
        executor.operating_point().device_bytes,
        allocations
            .iter()
            .map(|allocation| {
                allocation.weights_bytes + allocation.context_bytes + allocation.compute_bytes
            })
            .sum::<u64>()
    );
    if devices.is_empty() {
        assert!(allocations.is_empty());
    } else {
        assert!(allocations.iter().any(|a| a.weights_bytes > 0));
        assert!(allocations.iter().any(|a| a.context_bytes > 0));
        assert!(allocations.iter().any(|a| a.compute_bytes > 0));
        assert!(
            allocations
                .iter()
                .all(|a| devices.iter().any(|d| d.device_id == a.device_id))
        );
    }
    let replacement = executor.tokenize("unrelated displacement").unwrap();
    let mut contexts = Vec::new();
    for index in 0..4 {
        let tokens = executor
            .tokenize(&format!("deterministic prefix {index}"))
            .unwrap();
        executor.replace_state_for_proof(&tokens).unwrap();
        let checkpoint = executor.capture_checkpoint().unwrap();
        let continuation = *tokens.last().unwrap();
        let expected = executor.decode(&[continuation]).unwrap();
        contexts.push((checkpoint, continuation, expected));
    }
    for (checkpoint, continuation, expected) in &contexts {
        executor.replace_state_for_proof(&replacement).unwrap();
        let host_copy = executor
            .prepare_restore(checkpoint, checkpoint.checksum)
            .unwrap();
        executor.commit_restore(host_copy).unwrap();
        let actual = executor.decode(&[*continuation]).unwrap();
        assert_eq!(actual.token, expected.token);
        assert!(logits_identical(&actual.logits, &expected.logits));
    }
    let prior = executor.capture_checkpoint().unwrap();
    executor.cancel_next_decode_for_proof();
    assert_eq!(
        executor.decode(&[replacement[0]]).unwrap_err(),
        Error::Cancelled
    );
    assert_eq!(
        executor
            .prepare_restore(&prior, prior.checksum ^ 1)
            .unwrap_err(),
        Error::Incompatible
    );
    let prepared = executor.prepare_restore(&prior, prior.checksum).unwrap();
    executor.commit_restore(prepared).unwrap();
    assert!(executor.decode(&[replacement[0]]).is_ok());
}

#[test]
#[ignore = "requires an external GGUF and at least two GPUs"]
fn explicit_device_restricts_weights_context_and_compute() {
    let model = std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name a GGUF");
    let devices = accelerator_memory();
    // On one GPU the selected device is also the default one, which cannot
    // distinguish restriction from backend-default placement.
    assert!(
        devices.len() >= 2,
        "at least two visible GPUs are required, found {}",
        devices.len()
    );
    let id = &devices.last().unwrap().device_id;
    // Offload every layer: with one layer llama.cpp offloads only the output
    // layer, which owns no KV state, so context bytes would stay on the host.
    let mut executor = Executor::open_on_device(&model, 128, 999, id).unwrap();
    let initial = executor.accelerator_allocations().unwrap();
    assert_eq!(
        executor.operating_point().device_bytes,
        initial
            .iter()
            .map(|allocation| {
                allocation.weights_bytes + allocation.context_bytes + allocation.compute_bytes
            })
            .sum::<u64>()
    );
    let tokens = executor.tokenize("selected device").unwrap();
    executor.decode(&tokens).unwrap();
    let allocations = executor.accelerator_allocations().unwrap();
    let [allocation] = allocations.as_slice() else {
        panic!("expected one GPU allocation entry, got {allocations:?}");
    };
    assert_eq!(&allocation.device_id, id);
    assert!(allocation.weights_bytes > 0);
    assert!(allocation.context_bytes > 0);
    assert!(allocation.compute_bytes > 0);
    assert!(executor.operating_point().device_bytes > 0);
    drop(executor);

    let mut cpu = Executor::open_on_device(&model, 128, 0, id).unwrap();
    cpu.decode(&tokens).unwrap();
    assert!(cpu.accelerator_allocations().unwrap().is_empty());
    assert_eq!(cpu.operating_point().device_bytes, 0);
}

#[test]
#[ignore = "requires the pinned external Gemma GGUF"]
fn mapping_import_rejects_corruption_without_changing_active_state() {
    let model = std::env::var("CUSCO_TEST_MODEL")
        .expect("CUSCO_TEST_MODEL must name the pinned Gemma GGUF");
    let mut executor = snapshot_executor(&model, 4096);
    let prefix = executor.tokenize("transactional mapping import").unwrap();
    executor.decode(&prefix).unwrap();
    let root = executor.active_representation().unwrap();
    let prepared = executor.prepare_mapping_fork(&root).unwrap();
    let branch = executor.commit_mapping(prepared).unwrap();
    let valid = executor.export_mapping(&branch).unwrap();
    let mut corrupted = valid.clone();
    corrupted.bytes.truncate(corrupted.bytes.len() / 2);
    assert_eq!(
        executor.import_mapping(&MappingState {
            bytes: corrupted.bytes,
            position: corrupted.position,
        }),
        Err(Error::Incompatible)
    );
    assert_eq!(executor.export_mapping(&branch).unwrap(), valid);
}

#[test]
#[ignore = "requires the pinned external Gemma GGUF"]
fn mapped_fork_chain_can_use_the_full_configured_context() {
    let model = std::env::var("CUSCO_TEST_MODEL")
        .expect("CUSCO_TEST_MODEL must name the pinned Gemma GGUF");
    let mut executor = snapshot_executor(&model, 4096);
    let empty = executor.context_slots().unwrap();
    assert_eq!(empty.used, 0);
    assert!(empty.total >= 4096);
    let tokens = executor
        .tokenize(&"mapped context capacity ".repeat(256))
        .unwrap();
    assert!(tokens.len() > 512);

    let mut source = executor.active_representation().unwrap();
    let mut retained = Vec::new();
    let mut used = 0;
    for chunk in tokens[..512].chunks(32) {
        let prepared = executor.prepare_mapping_fork(&source).unwrap();
        let successor = executor.commit_mapping(prepared).unwrap();
        // A fork holds a serialized copy, not another active sequence.
        let expected = Some(ContextSlots { used, ..empty });
        assert_eq!(executor.context_slots(), expected);
        executor.activate_mapping(&successor).unwrap();
        assert_eq!(executor.context_slots(), expected);
        executor.decode(chunk).unwrap();
        used += chunk.len() as u32;
        retained.push(source);
        source = successor;
    }

    assert_eq!(
        executor
            .describe_representation(&source)
            .unwrap()
            .represented_position,
        512
    );
    assert_eq!(retained.len(), 16);
    assert_eq!(
        executor.context_slots(),
        Some(ContextSlots { used: 512, ..empty })
    );
    executor.activate_mapping(&retained[0]).unwrap();
    drop(source);
    drop(retained);
    assert_eq!(executor.context_slots(), Some(empty));
}
