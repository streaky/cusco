"""Real-model placement proof. Run after tools/host-env.sh's cusco_host_build and cusco_host_python."""
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf'
TOKEN = 'isolated-slot-proof'


@contextlib.contextmanager
def service(slots):
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory)
        (data / 'models').symlink_to(os.getenv('CUSCO_TEST_MODEL_DIR', ROOT / 'test-models'))
        (data / 'user.yaml').write_text('models: []\n')
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        config = (ROOT / 'config/test.yaml').read_text().replace('127.0.0.1:18080', f'127.0.0.1:{port}')
        config += f'''\ngpu_groups:
  cards: {{match: {{name: '*'}}}}
gpu_overrides:
  - group: cards
    device_capacity: 28000 MiB
    model_overrides:
      - match: 'hf://*gemma-4-E2B-*-Q3_K_M.*'
        execution: {{slots: {slots}, publication_interval_tokens: 4096}}
'''
        cfg = data / 'config.yaml'
        cfg.write_text(config)
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen([os.environ['CUSCO_SERVICE_BIN'], '--config', str(cfg)], stdout=log, stderr=log,
                                       env={**os.environ, 'CUSCO_BEARER_TOKEN': TOKEN})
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
    main()
