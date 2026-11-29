use cusco_executor::{Executor, accelerator_memory};
use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_int, c_void},
    sync::{Condvar, Mutex},
    thread,
    time::Duration,
};

// Use the public llama.cpp logger only in this standalone test binary. No
// synchronization hook is needed in the production shim or its ABI.
unsafe extern "C" {
    fn llama_log_set(
        callback: Option<unsafe extern "C" fn(c_int, *const c_char, *mut c_void)>,
        data: *mut c_void,
    );
}

const OPEN_PHASES: [&[u8]; 2] = [
    b"llama_model_loader: loaded meta data ",
    b"sched_reserve: graph splits = ",
];
static ARRIVALS: Mutex<[u8; OPEN_PHASES.len()]> = Mutex::new([0; OPEN_PHASES.len()]);
static PEER_ARRIVED: Condvar = Condvar::new();
thread_local! {
    // Only the two caller threads participate, once per phase.
    static NEXT_PHASE: Cell<usize> = const { Cell::new(OPEN_PHASES.len()) };
}

unsafe extern "C" fn synchronize_open(_: c_int, message: *const c_char, _: *mut c_void) {
    // SAFETY: llama supplies a NUL-terminated message valid for the callback.
    let message = unsafe { CStr::from_ptr(message) }.to_bytes();
    NEXT_PHASE.with(|next| {
        let phase = next.get();
        if !OPEN_PHASES
            .get(phase)
            .is_some_and(|prefix| message.starts_with(prefix))
        {
            return;
        }
        next.set(phase + 1);
        // Never panic across C. Mark a timeout and let the test thread report
        // it after both workers have returned; a late peer cannot erase it.
        let Ok(mut arrivals) = ARRIVALS.lock() else {
            return;
        };
        if arrivals[phase] > 2 {
            return;
        }
        arrivals[phase] += 1;
        if arrivals[phase] == 2 {
            PEER_ARRIVED.notify_all();
        } else if let Ok((mut arrivals, timeout)) =
            PEER_ARRIVED.wait_timeout_while(arrivals, Duration::from_secs(120), |arrivals| {
                arrivals[phase] == 1
            })
            && timeout.timed_out()
            && arrivals[phase] == 1
        {
            arrivals[phase] = 3;
        }
    });
}

#[test]
#[ignore = "requires a real GGUF and a GPU with room for two fully offloaded executors"]
fn overlapping_opens_measure_only_owned_gpu_buffers() {
    let model = std::env::var("CUSCO_TEST_MODEL").expect("CUSCO_TEST_MODEL must name a local GGUF");
    let devices = accelerator_memory();
    let device = &devices
        .first()
        .expect("a visible GPU is required")
        .device_id;
    let open = || {
        NEXT_PHASE.set(0);
        Executor::open_on_device(&model, 128, 999, device)
    };

    // With the pinned llama.cpp, metadata is logged before weights are placed
    // (after the old free-memory baseline), and graph splits are logged after
    // weight, KV and compute buffers are allocated (before the old final
    // sample). Thus both old deltas would include both executors' buffers.
    // SAFETY: the logger is installed before either worker starts and reset
    // only after both have joined. No other tests run in this binary.
    unsafe { llama_log_set(Some(synchronize_open), std::ptr::null_mut()) };
    let (first, second) = thread::scope(|scope| {
        let first = scope.spawn(open);
        let second = scope.spawn(open);
        (first.join(), second.join())
    });
    unsafe { llama_log_set(None, std::ptr::null_mut()) };
    let mut first = first
        .expect("first loader panicked")
        .expect("first GPU open failed");
    let mut second = second
        .expect("second loader panicked")
        .expect("second GPU open failed");
    assert_eq!(
        *ARRIVALS.lock().unwrap(),
        [2, 2],
        "both loads must rendezvous before and after allocating; check the pinned llama.cpp logs or whether a load stalled"
    );
    // Both models stay resident during both assertions. An empty sample or
    // CPU-only fallback cannot accidentally satisfy the accounting comparison.
    for executor in [&mut first, &mut second] {
        let allocations = executor.accelerator_allocations().unwrap();
        let [owned] = allocations.as_slice() else {
            panic!("expected allocation on exactly one GPU, got {allocations:?}");
        };
        assert_eq!(&owned.device_id, device);
        assert!(owned.weights_bytes > 0 && owned.context_bytes > 0 && owned.compute_bytes > 0);
        assert_eq!(
            executor.operating_point().device_bytes,
            owned.weights_bytes + owned.context_bytes + owned.compute_bytes,
            "the open-time device charge must include only this executor's buffers"
        );
    }
}
