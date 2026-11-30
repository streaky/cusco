"""Exercise an already-running Cusco model with an installed vision projector."""
import argparse
import base64
import os
import struct
import zlib

from openai import OpenAI


def image_uri(rgb):
    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data)))

    size = 112
    rows = (b'\0' + bytes(rgb) * size) * size
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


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
    args = parser.parse_args()
    check(OpenAI(base_url=args.base_url, api_key=os.getenv('CUSCO_TEST_TOKEN') or os.environ['CUSCO_BEARER_TOKEN'],
                 max_retries=0), args.model)
