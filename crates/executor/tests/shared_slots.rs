use cusco_executor::{Decode, Error, Executor, accelerator_memory, logits_identical};
use std::{sync::Barrier, thread};

fn assert_same_decode(actual: &Decode, expected: &Decode) {
    assert_eq!(actual.token, expected.token);
    assert!(logits_identical(&actual.logits, &expected.logits));
}

#[test]
fn mock_slot_starts_empty_and_keeps_its_own_cancellation() {
    let open = || Executor::open("mock://deterministic", 128, 0).unwrap();
    let mut primary = open();
    primary.decode(&[2, 3]).unwrap();
    let mut slot = primary.new_slot().unwrap();
    let cancel = primary.cancellation_handle();
    cancel.cancel();
    assert_same_decode(&slot.decode(&[5]).unwrap(), &open().decode(&[5]).unwrap());
    assert_eq!(primary.decode(&[7]).unwrap_err(), Error::Cancelled);
    drop(cancel);
    drop(primary);
    assert_same_decode(
        &slot.decode(&[7]).unwrap(),
        &open().decode(&[5, 7]).unwrap(),
    );
}

fn shared_slots_fill_independent_windows(device: Option<&str>) {
    let model = std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name a local GGUF");
    let open = || match device {
        Some(id) => Executor::open_on_device(&model, 128, 999, id).unwrap(),
        None => Executor::open(&model, 128, 0).unwrap(),
    };
    let mut primary = open();
    let capacity = primary.context_slots().unwrap().total as usize;
    assert!(capacity >= 128);
    let first_tokens = primary
        .tokenize(&"red sandstone ".repeat(capacity))
        .unwrap();
    let second_tokens = primary.tokenize(&"blue ocean ".repeat(capacity)).unwrap();
    let first_tokens = &first_tokens[..capacity];
    let second_tokens = &second_tokens[..capacity];
    assert_ne!(first_tokens, second_tokens);
    // Record baselines from independent model opens before the concurrent run.
    let first_baseline = primary.decode(first_tokens).unwrap();
    drop(primary);
    let mut standalone = open();
    let split = capacity - 1;
    let second_prefix_baseline = standalone.decode(&second_tokens[..split]).unwrap();
    let second_baseline = standalone.decode(&second_tokens[split..]).unwrap();
    drop(standalone);

    let mut primary = open();
    let primary_point = primary.operating_point();
    let buffers = primary.execution_buffers();
    assert_eq!(
        primary_point.device_bytes,
        buffers.gpu.model + buffers.gpu.context + buffers.gpu.compute,
    );
    assert_eq!(
        primary_point.host_bytes,
        buffers.non_gpu.model + buffers.non_gpu.context + buffers.non_gpu.compute,
    );
    if device.is_none() {
        assert_eq!(buffers.gpu.model, 0);
        assert_eq!(buffers.gpu.context, 0);
        assert_eq!(buffers.gpu.compute, 0);
        assert!(buffers.non_gpu.model > 0);
        assert!(buffers.non_gpu.context > 0);
        assert!(buffers.non_gpu.compute > 0);
        assert!(!primary_point.competent);
    } else {
        assert!(buffers.gpu.model > 0);
        assert!(buffers.gpu.context > 0);
        assert!(buffers.gpu.compute > 0);
        // The pinned backend keeps input weights on CPU even at full offload.
        assert!(buffers.non_gpu.model > 0);
        assert_eq!(buffers.non_gpu.context, 0);
        assert!(primary_point.competent);
    }
    let incremental = primary.slot_operating_point();
    let mut slot = primary.new_slot().unwrap();
    let secondary_point = slot.operating_point();
    assert_eq!(secondary_point.model_bytes, 0);
    assert_eq!(secondary_point.device_bytes, incremental.device_bytes);
    assert_eq!(secondary_point.host_bytes, incremental.host_bytes);
    assert_eq!(secondary_point.context_bytes, incremental.context_bytes);
    assert!(primary_point.model_bytes > 0);
    assert_eq!(primary.context_slots(), slot.context_slots());
    assert_eq!(slot.context_slots().unwrap().used, 0);

    let primary_allocations = primary.accelerator_allocations().unwrap();
    let secondary_allocations = slot.accelerator_allocations().unwrap();
    let device_weights = if let Some(id) = device {
        let [a] = primary_allocations.as_slice() else {
            panic!("expected one primary GPU");
        };
        let [b] = secondary_allocations.as_slice() else {
            panic!("expected one secondary GPU");
        };
        assert_eq!(a.device_id, id);
        assert_eq!(b.device_id, id);
        assert!(a.weights_bytes > 0 && b.context_bytes > 0 && b.compute_bytes > 0);
        assert_eq!(b.weights_bytes, 0);
        assert_eq!(
            secondary_point.device_bytes,
            b.context_bytes + b.compute_bytes
        );
        assert_eq!(
            primary_point.device_bytes,
            a.weights_bytes + a.context_bytes + a.compute_bytes
        );
        a.weights_bytes
    } else {
        assert!(primary_allocations.is_empty() && secondary_allocations.is_empty());
        assert!(secondary_point.host_bytes > 0);
        0
    };

    let oversized = [first_tokens, &first_tokens[..1]].concat();
    assert_eq!(primary.decode(&oversized).unwrap_err(), Error::ContextLimit);
    assert_eq!(primary.context_slots().unwrap().used, 0);

    let start = Barrier::new(2);
    let cancel = slot.cancellation_handle();
    thread::scope(|scope| {
        let first = scope.spawn(|| {
            start.wait();
            assert_same_decode(&primary.decode(first_tokens).unwrap(), &first_baseline);
            assert_eq!(primary.context_slots().unwrap().used as usize, capacity);
        });
        cancel.cancel();
        start.wait();
        assert_eq!(
            slot.decode(&second_tokens[..split]).unwrap_err(),
            Error::Cancelled
        );
        assert_eq!(slot.context_slots().unwrap().used, 0);
        assert_same_decode(
            &slot.decode(&second_tokens[..split]).unwrap(),
            &second_prefix_baseline,
        );
        first.join().unwrap();
    });
    drop(primary);
    assert_eq!(
        slot.operating_point().model_bytes,
        primary_point.model_bytes
    );
    assert_eq!(
        slot.accelerator_allocations()
            .unwrap()
            .iter()
            .map(|a| a.weights_bytes)
            .sum::<u64>(),
        device_weights,
    );
    assert_same_decode(
        &slot.decode(&second_tokens[split..]).unwrap(),
        &second_baseline,
    );
    assert_eq!(slot.context_slots().unwrap().used as usize, capacity);
}

#[test]
#[ignore = "requires an external GGUF"]
fn shared_cpu_slots_match_independent_full_window_baselines() {
    shared_slots_fill_independent_windows(None);
}

#[test]
#[ignore = "requires an external GGUF and a GPU with room for its weights and two contexts"]
fn shared_gpu_slots_match_independent_full_window_baselines() {
    let devices = accelerator_memory();
    let device = &devices
        .first()
        .expect("a visible GPU is required")
        .device_id;
    shared_slots_fill_independent_windows(Some(device));
}
