"""v43 (from the JSRF/MC3 ports): links default.xex with /LTCG, taking out of /GL the files on which the VS2010
compiler has an internal error during the link's code generation. The list goes to x360/tools/ltcg_skip.txt, which
build_gen.ps1 reads.   python -I x360/tools/ltcg_loop.py [rounds]
Run after regs_build.py (the generated code compiled) and build_runtime.ps1."""
import os
import re
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
x360 = os.path.dirname(here)
skip = os.path.join(here, 'ltcg_skip.txt')
ICE = re.compile(r'x86_recomp\.(\d+)\.cpp\(\d+\) : fatal error C1001')


def run(script, *a):
    return subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', os.path.join(x360, script)] +
                          list(a), capture_output=True, text=True)


for attempt in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
    r = run('build_gen.ps1', '-Ltcg')
    if r.returncode:
        print('build_gen failed', (r.stdout + r.stderr)[-1500:])
        sys.exit(1)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else '', flush=True)
    r = run('build_xex.ps1')
    out = r.stdout + r.stderr
    print('round', attempt, 'link', r.returncode, flush=True)
    if r.returncode == 0:
        print(out.strip().splitlines()[-1] if out.strip() else '')
        sys.exit(0)
    m = ICE.search(out)
    if not m:
        print(out[-2000:])
        sys.exit(1)
    with open(skip, 'a') as f:
        f.write(m.group(1) + '\n')
    print('without /GL from now on: x86_recomp.%s.cpp' % m.group(1), flush=True)
sys.exit(1)
