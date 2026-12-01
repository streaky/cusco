"""Real-model placement proof. Run after tools/host-env.sh's cusco_host_build and cusco_host_python."""
import argparse
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import itertools
import threading
import time
import urllib.request

from openai import BadRequestError, OpenAI

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf'
TOKEN = 'isolated-slot-proof'


@contextlib.contextmanager
def service(slots, *, pressure=False, snapshot_handoff=False, constrained_storage=False, log_path=None):
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory)
        (data / 'models').symlink_to(os.getenv('CUSCO_TEST_MODEL_DIR', ROOT / 'test-models'))
        local_model = pressure or snapshot_handoff
        if local_model:
            gguf = Path(os.environ['CUSCO_TEST_MODEL']).resolve(strict=True)
            (data / 'user-models').symlink_to(gguf.parent)
            (data / 'user.yaml').write_text(json.dumps({'models': [{'name': 'local-gemma', 'path': gguf.name}]}))
        else:
            (data / 'user.yaml').write_text('models: []\n')
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        config = (ROOT / 'config/test.yaml').read_text().replace('127.0.0.1:18080', f'127.0.0.1:{port}')
        if local_model:
            config = config.replace('context_tokens: 4096', 'context_tokens: 1024').replace(
                'diagnostics_enabled: false', 'diagnostics_enabled: true')
        if constrained_storage:
            config = config.replace('storage_capacity: 64 GiB', 'storage_capacity: 10 GiB').replace(
                'context_reserve: 1 GiB', 'context_reserve: 4 GiB')
        if snapshot_handoff:
            config += '\nslot_override_peers: ["127.0.0.1"]\n'
        config += f'''\ngpu_groups:
  cards: {{match: {{name: '*'}}}}
gpu_overrides:
  - group: cards
    device_capacity: 28000 MiB
    model_overrides:
      - match: '{'local-gemma' if local_model else 'hf://*gemma-4-E2B-*-Q3_K_M.*'}'
        execution: {{slots: {slots}, publication_interval_tokens: {64 if local_model else 4096}}}
'''
        cfg = data / 'config.yaml'
        cfg.write_text(config)
        with (log_path.open('w+b') if log_path else tempfile.TemporaryFile()) as log:
            env = {**os.environ, 'CUSCO_BEARER_TOKEN': TOKEN}
            if snapshot_handoff:
                env['CUSCO_RESIDENT_KV_BRANCHES'] = '0'
            process = subprocess.Popen([os.environ['CUSCO_SERVICE_BIN'], '--config', str(cfg)], stdout=log, stderr=log,
                                       env=env)
            def request(path, payload=None):
                req = urllib.request.Request(url + path, data=json.dumps(payload).encode() if payload else None,
                                             headers={'Authorization': 'Bearer ' + TOKEN, 'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=90) as response:
                    return response.read()
            try:
                for _ in range(200):
                    if process.poll() is not None:
                        log.seek(0); raise RuntimeError(log.read().decode()[-2000:])
                    try:
                        request('/health'); break
                    except OSError:
                        time.sleep(.1)
                if not local_model:
                    request('/cusco/v1/api/pull', {'model': MODEL, 'stream': False})
                with OpenAI(base_url=url + '/openai/v1', api_key=TOKEN, max_retries=0, timeout=120) as client:
                    yield client, request
            finally:
                process.terminate(); process.wait(timeout=30)


def stream(client, word, barrier=None, cancel=False):
    message = f'Write a numbered list of 50 short facts about {word}. Include {word} in every fact.'
    # Exceed a third of the 4,096-token window: dividing one window between
    # three slots would truncate or reject a request that worked with one.
    message = (' note' * 1600) + '\n' + message
    chunks = []
    with client.chat.completions.create(model=MODEL, messages=[{'role': 'user', 'content': message}], temperature=0,
                                        max_completion_tokens=64, stream=True) as events:
        for event in events:
            for choice in event.choices:
                piece = choice.delta.content if choice.delta else None
                if not piece:
                    continue
                if not chunks and barrier:
                    barrier.wait(timeout=60)
                    if cancel:
                        return None
                chunks.append(piece)
    answer = ''.join(chunks)
    assert word.lower() in answer.lower(), (word, answer)
    return answer


def allocations(request):
    cards = json.loads(request('/cusco/v1/analytics/gpu-memory'))['devices']
    return tuple(sum(card[field] for card in cards) for field in ('model_bytes', 'context_bytes'))


def pressure_stream(client, message, limit, gate=None):
    if gate is not None:
        gate.wait(timeout=30)
    start = time.monotonic()
    first = usage = None
    pieces = []
    with client.chat.completions.create(
        model='local-gemma', messages=[{'role': 'user', 'content': message}],
        temperature=0, max_completion_tokens=limit, stream=True, stream_options={'include_usage': True},
    ) as events:
        for event in events:
            if event.usage is not None:
                usage = event.usage
            for choice in event.choices:
                piece = choice.delta.content if choice.delta else None
                if piece:
                    if first is None:
                        first = time.monotonic()
                    pieces.append(piece)
    end = time.monotonic()
    assert first is not None and usage is not None
    return ''.join(pieces), {'first_text_ms': round((first-start)*1000, 1),
                             'elapsed_ms': round((end-start)*1000, 1),
                             'prompt': usage.prompt_tokens,
                             'cached': usage.prompt_tokens_details.cached_tokens}


def resident_pressure():
    if os.getenv('CUSCO_RESIDENT_KV_BRANCHES') != '1':
        raise ValueError('set CUSCO_RESIDENT_KV_BRANCHES=1 and use the resident host build')
    trunk = ' note' * 256
    prompts = [trunk + (' ' + word) * 68 + f'\nList ten facts about {word}.' for word in ('Mars', 'Venus')]
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / 'server.log'
        with service(1, pressure=True, log_path=log) as (client, _), concurrent.futures.ThreadPoolExecutor(2) as pool:
            reference = [pressure_stream(client, p, 48)[0] for p in prompts]
            assert reference[0] != reference[1], 'reference branches must be distinguishable'
            for phase in ('warm', 'after_pressure'):
                if phase == 'after_pressure':
                    # More unrelated prompt rows than the entire single-slot pool.
                    for word in (' ash', ' oak', ' elm', ' fir'):
                        pressure_stream(client, word * 400 + '\nName this tree.', 2)
                offset = log.stat().st_size
                gate = threading.Barrier(2)
                start = time.monotonic()
                jobs = [pool.submit(pressure_stream, client, p, 48, gate) for p in prompts]
                results = [job.result() for job in jobs]
                elapsed = time.monotonic() - start
                assert [text for text, _ in results] == reference, f'{phase}: branch output changed'
                with log.open('rb') as stream_log:
                    stream_log.seek(offset)
                    ids = [json.loads(line)['execution_session_id'] for line in stream_log
                           if line.startswith(b'{"type":"scheduler_decision"')]
                switches = sum(1 for _ in itertools.groupby(ids))-1
                assert len(set(ids)) == 2 and switches >= 2, f'{phase}: no measured A/B/A: {switches} switches'
                metrics = [row for _, row in results]
                print(json.dumps({'phase': phase, 'wall_ms': round(1000*elapsed, 1),
                                  'session_switches': switches, 'streams': metrics}), flush=True)
                if phase == 'warm':
                    warm = [row['cached'] for row in metrics]
                    assert min(warm) >= 256, 'shared prompt was not warm'
                else:
                    assert any(row['cached'] < before for row, before in zip(metrics, warm)), 'no observed eviction'


def snapshot_handoff():
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / 'server.log'
        with service(2, snapshot_handoff=True, log_path=log) as (client, _):
            trunk = ' note' * 160
            for slot, word, expect_hit in [(1, 'Mars', False), (0, 'Venus', True), (0, 'Venus', True)]:
                offset = log.stat().st_size
                completion = client.chat.completions.create(
                    model='local-gemma', temperature=0, max_completion_tokens=8,
                    messages=[{'role': 'user', 'content': trunk + f'\nName one fact about {word}.'}],
                    extra_headers={'X-Cusco-Slot': str(slot)},
                )
                cached = completion.usage.prompt_tokens_details.cached_tokens
                assert cached >= 128 if expect_hit else cached == 0, (slot, cached)
                with log.open('rb') as stream_log:
                    stream_log.seek(offset)
                    actual = {json.loads(line)['slot'] for line in stream_log
                              if line.startswith(b'{"type":"scheduler_decision"')}
                assert actual == {slot}, (slot, actual)
                print(f'requested slot {slot}, observed {actual}, cached {cached}/{completion.usage.prompt_tokens}')
            # Range is resolved by the real model scheduler, not the HTTP adapter.
            for create, body in [
                (client.responses.create, {'input': 'hello', 'max_output_tokens': 1}),
                (client.chat.completions.create, {
                    'messages': [{'role': 'user', 'content': 'hello'}], 'max_completion_tokens': 1}),
            ]:
                try:
                    create(model='local-gemma', extra_headers={'X-Cusco-Slot': '2'}, **body)
                except BadRequestError as error:
                    assert 'slot 2 is out of range' in str(error), error
                else:
                    raise AssertionError('scheduler accepted an unavailable slot')


def capacity_fallback():
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / 'server.log'
        with service(3, snapshot_handoff=True, constrained_storage=True, log_path=log) as (client, request):
            body = {'model': 'local-gemma', 'messages': [{'role': 'user', 'content': 'Hello'}],
                    'max_completion_tokens': 2}
            result = client.chat.completions.create(**body, extra_headers={'X-Cusco-Slot': '1'})
            assert result.usage.completion_tokens > 0
            occupancy = json.loads(request('/cusco/v1/analytics/gpu-memory'))['residency']['context_slots']
            assert occupancy['total'] == 2048, occupancy
            try:
                client.chat.completions.create(**body, extra_headers={'X-Cusco-Slot': '2'})
            except BadRequestError as error:
                assert 'slot 2 is out of range' in str(error), error
            else:
                raise AssertionError('scheduler offered a slot that did not fit')
            print('10 GiB admitted two full windows at 4 GiB spill reserve each; slot 1 served, slot 2 rejected.')
        for line in log.read_text().splitlines():
            if 'storage' in line.lower() and 'slot' in line.lower():
                print(line)


def main():
    words = ('Mars', 'Venus', 'Jupiter')
    with service(1) as (client, request):
        reference = [stream(client, word) for word in words]
        weights, context = allocations(request)
        assert weights > 0 and context > 0
    with service(3) as (client, request), concurrent.futures.ThreadPoolExecutor(3) as pool:
        for cancel_first in (False, True):
            gate = threading.Barrier(3)
            jobs = [pool.submit(stream, client, word, gate, cancel_first and i == 0) for i, word in enumerate(words)]
            for i, job in enumerate(jobs):
                expected = None if cancel_first and i == 0 else reference[i]
                actual = job.result()
                assert actual == expected, (words[i], cancel_first, expected, actual)
        new_weights, new_context = allocations(request)
        assert (new_weights, new_context) == (weights, 3 * context), (weights, context, new_weights, new_context)
        print(f'1→3 slots: GPU weights {weights}→{new_weights}; context {context}→{new_context} bytes. '
              'Three streams matched single-slot answers; closing one preserved both peers.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resident-pressure', action='store_true')
    modes.add_argument('--snapshot-handoff', action='store_true')
    modes.add_argument('--capacity-fallback', action='store_true')
    args = parser.parse_args()
    if args.snapshot_handoff:
        snapshot_handoff()
    elif args.capacity_fallback:
        capacity_fallback()
    elif args.resident_pressure:
        resident_pressure()
    else:
        main()
