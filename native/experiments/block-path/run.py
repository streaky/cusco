#!/usr/bin/env python3
"""Run the GPU block-path proof on a local Gemma GGUF after ./run-host.trn --build-only.

Usage: CUDA_VISIBLE_DEVICES=0 python3 native/experiments/block-path/run.py MODEL.gguf
Uses the pinned CUDA Ninja build; never modifies its sources, objects, or libraries.
"""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    tag = (ROOT / 'llama.cpp-version.txt').read_text().strip()
    src = ROOT / 'target/llama-src' / tag
    revision = output('git', '-C', src, 'rev-parse', f'{tag}^{{commit}}')
    if output('git', '-C', src, 'rev-parse', 'HEAD') != revision or output('git', '-C', src, 'status', '--porcelain'):
        parser.error('requires the clean pinned llama.cpp checkout')
    build = ROOT / f'target/host-ON/{tag}-{revision}/llama'
    libs = build / 'bin'
    soname = (libs / 'libllama.so').resolve(strict=True).name
    stock_obj = 'src/CMakeFiles/llama.dir/llama-kv-cache.cpp.o'

    def recipe(target):
        return shlex.split(output('ninja', '-C', build, '-t', 'commands', '-s', target))

    with tempfile.TemporaryDirectory(prefix='cusco-block-path-') as tmp:
        work = Path(tmp)
        source = work / 'llama-kv-cache.cpp'
        obj = work / 'llama-kv-cache.o'
        library = work / 'libllama.so.0'
        shutil.copyfile(src / 'src' / source.name, source)
        subprocess.run(['patch', '--batch', '--fuzz=0', source, '-i', HERE / 'placement.patch'], cwd=work, check=True)

        # Keep the exact host ABI/compile flags; redirect every compiler output.
        compile_cmd = recipe(stock_obj)
        if Path(compile_cmd[0]).name == 'sccache':
            compile_cmd.pop(0)
        for flag, value in [('-c', source), ('-o', obj), ('-MF', work / 'dep.d'), ('-MT', obj)]:
            compile_cmd[compile_cmd.index(flag) + 1] = str(value)
        subprocess.run([*compile_cmd, '-I', HERE], cwd=build, check=True)

        # Reuse the other host objects, not a second CUDA build or an installed llama.
        link = recipe(f'bin/{soname}')
        if link[:2] != [':', '&&'] or link[-2:] != ['&&', ':']:
            raise RuntimeError('unexpected CMake shared-library link rule')
        link = [x for x in link[2:-2] if not x.startswith('-Wl,--dependency-file=')]
        link[link.index(stock_obj)] = str(obj)
        link[link.index('-o') + 1] = str(library)
        subprocess.run(link, cwd=build, check=True)
        proof = work / 'proof'
        subprocess.run([compile_cmd[0], '-std=c++17', '-O2', '-Wall', '-Wextra',
                        '-I', src / 'include', '-I', src / 'ggml/include', HERE / 'proof.cpp',
                        library, '-L', libs, '-lggml', '-lggml-base', '-o', proof], check=True)
        print(f'llama.cpp {tag} {revision}; model {model.name}', flush=True)
        env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([tmp, str(libs), os.environ.get('LD_LIBRARY_PATH', '')]).rstrip(':'))
        subprocess.run([proof, model], env=env, check=True)


if __name__ == '__main__':
    main()
