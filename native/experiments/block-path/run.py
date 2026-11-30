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

from stock_reader import prepare_stock_reader


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--benchmark', action='store_true', help='time long shared trunks and sparse physical placement')
    modes.add_argument('--page-sweep', action='store_true', help='vary page size without changing physical token rows')
    modes.add_argument('--gap-sweep', action='store_true', help='vary the width of one gap halfway through prefill')
    modes.add_argument('--reader-benchmark', action='store_true', help='compare packed and shuffled KV with direct GPU attention')
    modes.add_argument('--stock-reader', action='store_true', help='test stock CUDA attention with logical-to-physical page addressing')
    args = parser.parse_args()
    reader = args.stock_reader or args.reader_benchmark
    sweep = ['--gap-sweep'] if args.gap_sweep else ['--page-sweep'] if args.page_sweep else []
    model = args.model.resolve(strict=True)
    tag = (ROOT / 'llama.cpp-version.txt').read_text().strip()
    src = ROOT / 'target/llama-src' / tag
    revision = output('git', '-C', src, 'rev-parse', f'{tag}^{{commit}}')
    if output('git', '-C', src, 'rev-parse', 'HEAD') != revision or output('git', '-C', src, 'status', '--porcelain'):
        parser.error('requires the clean pinned llama.cpp checkout')
    build = ROOT / f'target/host-ON/{tag}-{revision}/llama'
    libs = build / 'bin'

    def recipe(target):
        return shlex.split(output('ninja', '-C', build, '-t', 'commands', '-s', target))

    def library_link(name, dest):
        target = (libs / name).resolve(strict=True).name
        link = recipe(f'bin/{target}')
        if link[:2] != [':', '&&'] or link[-2:] != ['&&', ':']:
            raise RuntimeError('unexpected CMake shared-library link rule')
        link = [x for x in link[2:-2] if not x.startswith('-Wl,--dependency-file=')]
        link[link.index('-o') + 1] = str(dest)
        return link

    stock_obj = 'src/CMakeFiles/llama.dir/llama-kv-cache.cpp.o'

    def compile_object(target, source, obj, *flags):
        cmd = recipe(target)
        if Path(cmd[0]).name == 'sccache':
            cmd.pop(0)
        for flag, value in [('-c', source), ('-o', obj), ('-MF', obj.with_suffix('.d')), ('-MT', obj)]:
            cmd[cmd.index(flag) + 1] = str(value)
        subprocess.run([*cmd, *flags], cwd=build, check=True)
        return cmd[0]

    with tempfile.TemporaryDirectory(prefix='cusco-block-path-') as tmp:
        work = Path(tmp)
        source = work / 'llama-kv-cache.cpp'
        obj = work / 'llama-kv-cache.o'
        library = work / 'libllama.so.0'
        shutil.copyfile(src / 'src' / source.name, source)
        subprocess.run(['patch', '--batch', '--fuzz=0', source, '-i', HERE / 'placement.patch'], cwd=work, check=True)

        cuda_lib = []
        flags = ['-I', HERE]
        if reader:
            patch = 'stock-reader.patch' if args.stock_reader else 'reader.patch'
            subprocess.run(['patch', '--batch', '--fuzz=0', source, '-i', HERE / patch], cwd=work, check=True)
            flags.append('-DCUSCO_EXPERIMENT_PAGED_READER')
            cuda_lib = [work / 'libggml-cuda.so.0']
            cu_obj = work / 'reader.o'
            dispatch = work / 'dispatch.o'
            cu_src = HERE / 'reader.cu'
            cuda_flags = []
            if args.stock_reader:
                generated = prepare_stock_reader(src, work)
                cu_src = HERE / 'stock-reader.cu'
                cuda_flags = ['-I', generated, '-I', src / 'ggml/src/ggml-cuda']
            compile_object('ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/fattn.cu.o', cu_src, cu_obj, *cuda_flags)
            compile_object(stock_obj, HERE / 'reader-dispatch.cpp', dispatch)
            cuda_link = library_link('libggml-cuda.so', cuda_lib[0])
            cuda_link[1:1] = [cu_obj, dispatch, '-Wl,--wrap=_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor']
            subprocess.run(cuda_link, cwd=build, check=True)

        compiler = compile_object(stock_obj, source, obj, *flags)
        link = library_link('libllama.so', library)
        link[link.index(stock_obj)] = str(obj)
        link.extend(cuda_lib)
        subprocess.run(link, cwd=build, check=True)
        proof = work / 'proof'
        driver = 'reader-bench.cpp' if reader else 'bench.cpp' if args.benchmark or sweep else 'proof.cpp'
        driver_flags = ['-DCUSCO_STOCK_PAGING'] if args.stock_reader else []
        subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', *driver_flags,
                        '-I', src / 'include', '-I', src / 'ggml/include', HERE / driver,
                        library, *cuda_lib, '-L', libs, '-lggml', '-lggml-base', '-o', proof], check=True)
        print(f'llama.cpp {tag} {revision}; model {model.name}', flush=True)
        env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([tmp, str(libs), os.environ.get('LD_LIBRARY_PATH', '')]).rstrip(':'))
        if reader:
            env['GGML_CUDA_DISABLE_GRAPHS'] = '1'
        try:
            status = subprocess.run([proof, model, *sweep], env=env).returncode
        except KeyboardInterrupt:
            return 130
        # subprocess represents signal exits as negative signal numbers.
        return status if status >= 0 else 128 - status


if __name__ == '__main__':
    raise SystemExit(main())
