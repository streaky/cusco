#!/usr/bin/env python3
"""Inventory the pinned llama.cpp factories and Cusco resident paging admission, offline."""
import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = r'LLM_ARCH_\w+'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def block(text, declaration):
    # Upstream top-level functions and tables close at column zero. Delimit the
    # declaration before scanning it, so unrelated switches cannot supply rows.
    match = re.search(declaration + r'[^\n]*\{(.*?)^\}', text, re.M | re.S)
    require(match, f'cannot locate {declaration}; review inventory extractor')
    return match[1]


def cases(text):
    return re.findall(r'\bcase (' + ARCH + r')\s*:', text)


def inventory(checkout, pin):
    def git(*args):
        return subprocess.check_output(['git', '-C', checkout, *args], text=True).strip()

    revision = git('rev-parse', '--verify', f'refs/tags/{pin}^{{commit}}')
    def source(name):
        text = git('show', f'{revision}:src/{name}')
        return re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S)

    arch, model = source('llama-arch.cpp'), source('llama-model.cpp')
    table = block(arch, r'^static const [^\n]+ LLM_ARCH_NAMES = ')
    names = dict(re.findall(r'\{\s*(' + ARCH + r')\s*,\s*"([^"]+)"\s*\}', table))
    factory = block(model, r'^static llama_model \* llama_model_mapping\(')
    builders = {}
    for labels, builder in re.findall(r'((?:\s*case ' + ARCH + r':)+)\s*return new (\w+)\(', factory):
        builders.update(dict.fromkeys(cases(labels), builder))
    require(builders and set(builders) == set(cases(factory)) and builders.keys() <= names.keys(),
            'unrecognized factory cases or missing architecture names')

    memory = block(model, r'^llama_memory_i \* llama_model::create_memory\(')
    routes = {}
    chunks = re.split(r'((?:\s*case ' + ARCH + r':)+|\bdefault:)', memory)
    def stores(body):
        assignments = re.findall(r'\bres\s*=\s*([^;]+);', body)
        result = set()
        for rhs in assignments:
            constructor = re.match(r'new\s+(\w+)\s*\(', rhs)
            require(constructor or rhs.strip() == 'nullptr', 'unknown memory assignment: ' + rhs[:80])
            result.add(constructor[1] if constructor else 'none')
        require(result, 'memory factory case without a recognized result')
        return sorted(result)

    require(chunks[-2] == 'default:', 'unknown memory switch layout')
    defaults = stores(chunks[-1])
    for labels, body in zip(chunks[1:-2:2], chunks[2:-1:2]):
        outcomes = stores(body)
        if '[[fallthrough]]' in body:
            outcomes.append('default-selection')
        routes.update(dict.fromkeys(cases(labels), ','.join(outcomes)))
    require(routes.keys() <= builders.keys(), 'memory cases missing from model factory')
    recurrent, hybrid = [set(cases(block(arch, rf'^bool llm_arch_is_{kind}\(')))
                         for kind in ('recurrent', 'hybrid')]
    # This is a model-factory shortlist, not an emulation of graph admission.
    kv = {'llama_kv_cache', 'llama_kv_cache_iswa'}

    yield f'# llama.cpp {pin} {revision}'
    yield '# default-selection constructors (runtime alternatives): ' + ','.join(defaults)
    yield 'architecture\tmodel_factory\tupstream_trait\tmemory_factory_route\tcusco_resident'
    for key, builder in sorted(builders.items(), key=lambda kv: names[kv[0]]):
        trait = 'recurrent' if key in recurrent else 'hybrid' if key in hybrid else '-'
        route = routes.get(key, 'default-selection')
        choices = set(route.split(','))
        candidate = trait == '-' and ('default-selection' in choices or bool(kv & choices))
        yield '\t'.join([names[key], builder, trait, route, 'kv-candidate' if candidate else 'not-admitted'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, help='local llama.cpp git checkout containing the pinned tag')
    args = parser.parse_args()
    pin = (ROOT / 'llama.cpp-version.txt').read_text().strip()
    try:
        print('\n'.join(inventory(args.checkout or ROOT / 'target/llama-src' / pin, pin)))
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        parser.exit(1, f'inventory failed: {exc}\n')


if __name__ == '__main__':
    main()
