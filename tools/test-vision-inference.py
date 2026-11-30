"""Exercise an already-running Cusco model with an installed vision projector."""
import argparse
import base64
import json
import os
import struct
import urllib.request
import zlib

from openai import BadRequestError, OpenAI


def image_uri(rgb, *, truncate_pixels=False):
    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data)))

    size = 112
    rows = (b'\0' + bytes(rgb) * size) * size
    header = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
    pixels = chunk(b'IDAT', zlib.compress(rows))
    # Keep the full IHDR and IDAT header, but cut the compressed payload short.
    png = header + (pixels[:10] if truncate_pixels else pixels + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def check_invalid_pixels(client, model):
    uri = image_uri((255, 0, 0), truncate_pixels=True)
    for protocol in ('chat', 'responses'):
        try:
            if protocol == 'chat':
                client.chat.completions.create(model=model, max_completion_tokens=1, messages=[
                    {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}}]},
                ])
            else:
                client.responses.create(model=model, store=False, input=[
                    {'role': 'user', 'content': [{'type': 'input_image', 'image_url': uri}]},
                ])
        except BadRequestError as error:
            assert error.status_code == 400 and error.code == 'invalid_request', error
            assert 'image_malformed: invalid image pixels' in error.message, error
        else:
            raise AssertionError(f'{protocol}: accepted a PNG with truncated pixels')
        print(f'{protocol}: truncated PNG pixels returned HTTP 400', flush=True)


def check_warm_continuation_usage(client, model):
    context_request = urllib.request.Request(
        str(client.base_url).removesuffix('/openai/v1/') + '/cusco/v1/contexts',
        method='POST', headers={'Authorization': 'Bearer ' + client.api_key},
    )
    call = client.chat.completions.create
    common = dict(model=model, temperature=0, max_completion_tokens=1)
    messages = [{'role': 'user', 'content': 'Continue.'}]
    standalone = call(**common, messages=messages).usage
    for stream in (False, True):
        with urllib.request.urlopen(context_request, timeout=30) as response:
            context_id = json.load(response)['id']
        extra = {'context_id': context_id}
        call(**common, extra_body=extra, messages=[
            {'role': 'user', 'content': 'Context for the follow-up:' + ' note' * 256},
        ])
        if stream:
            with call(**common, messages=messages, extra_body=extra, stream=True,
                      stream_options={'include_usage': True}) as events:
                report = [event.usage for event in events if event.usage is not None]
            assert len(report) == 1, report
            usage = report[0]
        else:
            result = call(**common, messages=messages, extra_body=extra)
            usage = result.usage
            prefill = result.model_extra['cusco']['usage']['prefill']
            assert usage.prompt_tokens == prefill['total_tokens'], (usage, prefill)
            assert usage.prompt_tokens_details.cached_tokens == prefill['cached_tokens'], (usage, prefill)
        cached = usage.prompt_tokens_details.cached_tokens
        assert standalone.prompt_tokens < cached <= usage.prompt_tokens, (standalone, usage)
        assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens, usage
        print(f'chat stream={stream}: {cached}/{usage.prompt_tokens} cached prompt tokens', flush=True)


def check(client, model):
    colors = {'red': image_uri((255, 0, 0)), 'blue': image_uri((0, 0, 255))}
    question = 'What color is this image? Reply with only the color name.'
    common = dict(model=model, temperature=0, prompt_cache_key='vision-color-check')
    for protocol in ('chat', 'responses'):
        for index, expected in enumerate(('red', 'blue', 'red')):
            uri = colors[expected]
            if protocol == 'chat':
                payload = dict(**common, messages=[{'role': 'user', 'content': [
                    {'type': 'text', 'text': question}, {'type': 'image_url', 'image_url': {'url': uri}}]}], max_completion_tokens=32)
                if index == 2:
                    with client.chat.completions.create(**payload, stream=True) as events:
                        text = ''.join(c.delta.content or '' for e in events for c in e.choices if c.delta is not None)
                else:
                    text = client.chat.completions.create(**payload).choices[0].message.content
            else:
                payload = dict(**common, input=[{'role': 'user', 'content': [
                    {'type': 'input_text', 'text': question}, {'type': 'input_image', 'image_url': uri}]}], store=False, max_output_tokens=32)
                if index == 2:
                    with client.responses.stream(**payload) as events:
                        text = events.get_final_response().output_text
                else:
                    text = client.responses.create(**payload).output_text
            answer = (text or '').strip().lower().rstrip('.!')
            assert answer == expected, f'{protocol}: expected {expected}, got {text!r}'
            print(f'{protocol} {index + 1}: {answer}', flush=True)
    parts = [{'type': 'input_text', 'text': 'Name the two image colors in order, separated by a space. Only give the colors.'}]
    parts.extend({'type': 'input_image', 'image_url': colors[color]} for color in ('blue', 'red'))
    result = client.responses.create(**common, input=[{'role': 'user', 'content': parts}], store=False, max_output_tokens=32)
    answer = result.output_text.strip().lower()
    assert 'blue' in answer and 'red' in answer and answer.index('blue') < answer.index('red'), answer
    print('ordered pair:', answer, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.environ.get('CUSCO_TEST_BASE_URL', '').rstrip('/') + '/openai/v1',
                        help='OpenAI-compatible base URL (defaults to the host-test service)')
    parser.add_argument('--model', default=os.environ.get('CUSCO_TEST_MODEL_URI'))
    parser.add_argument('--regressions-only', action='store_true',
                        help='Run only the truncated pixel and warm continuation checks')
    args = parser.parse_args()
    with OpenAI(base_url=args.base_url, api_key=os.getenv('CUSCO_TEST_TOKEN') or os.environ['CUSCO_BEARER_TOKEN'],
                max_retries=0) as client:
        check_invalid_pixels(client, args.model)
        check_warm_continuation_usage(client, args.model)
        if not args.regressions_only:
            check(client, args.model)
