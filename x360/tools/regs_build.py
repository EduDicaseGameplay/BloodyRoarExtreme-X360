"""Builds the recompiled game for the Xbox 360 with its registers in locals (regs_local.py), adding any function the
VS2010 optimizer fails on (C1001) to regs_skip.txt and building again, until it compiles.

  python x360/tools/regs_build.py [--x87] [--no-fsw] [--no-rdata] [--no-calls] [--check] [--pc]

--x87 also keeps the top of the x87 stack in locals (x87_local.py).
v42 passes, after those two, each with a switch to leave it out (to find which one a fault comes from):
  fsw_local.py    the status word of a compare in a local for the fnstsw after it   (--no-fsw)
  rdata_const.py  float constants of the XBE's read-only .rdata as host constants   (--no-rdata)
  calls_local.py  stores to ctx only of the registers that changed, direct calls     (--no-calls)
--check  the PC reference build's checks of fsw_local and calls_local (never for the 360)
--pc     only writes the code into pc-recomp/generated/game, for the PC build (x360/tools/build_pc.cmd); no 360 compile

The functions the runtimes replace (hooks_360.txt, hooks_pc.txt beside this script) come from their objects:
x360/tools/hooks_list.ps1 writes them; build_xex.ps1 stops if the 360 runtime replaces one the code calls directly.
"""
import os
import re
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, '..', '..'))
gen = os.path.join(root, 'pc-recomp', 'generated')
orig, regs, game = os.path.join(gen, 'game_orig'), os.path.join(gen, 'game_regs'), os.path.join(gen, 'game')
skip_file = os.path.join(here, 'regs_skip.txt')
ICE = re.compile(r'x86_recomp\.(\d+)\.cpp\((\d+)\) : fatal error C1001')
args = sys.argv[1:]
check = ['--check'] if '--check' in args else []


def tool(name, *a):
    subprocess.check_call([sys.executable, '-I', os.path.join(here, name)] + list(a))


def passes():
    tool('regs_local.py', orig, regs)
    if '--x87' in args:
        tool('x87_local.py', regs)
    if '--no-fsw' not in args:
        tool('fsw_local.py', regs, *check)
    if '--no-rdata' not in args:
        tool('rdata_const.py', regs, os.path.join(root, 'pc-recomp', 'assets', 'default.xbe'))
    else:  # main360.cpp includes it: nothing folded
        with open(os.path.join(regs, 'x86_rdata_fold.h'), 'w') as h:
            h.write('#pragma once\n#define X86_RDATA_FOLD_LO 0u\n#define X86_RDATA_FOLD_HI 0u\n'
                    '#define X86_RDATA_FOLD_READS 0u\n#define X86_RDATA_FOLD_CONSTS 0u\n')
    if '--no-calls' not in args:
        tool('calls_local.py', regs, os.path.join(root, 'pc-recomp', 'config', 'game.toml'),
             '--hooks', os.path.join(here, 'hooks_360.txt'), '--hooks', os.path.join(here, 'hooks_pc.txt'), *check)
    else:
        for name in ('x86_imp_decls.h', 'hooks.txt'):
            if os.path.exists(os.path.join(regs, name)):
                os.remove(os.path.join(regs, name))
    # v43 profile builds: the running function marked in ctx.prof_fn (prof_mark.py), sampled by app/main360.cpp
    prof = '--prof' in args
    if prof:
        tool('prof_mark.py', regs)
    # which passes made this code: app/main360.cpp writes it to the log, so a console log names the variant it ran.
    # The runtime reads X86_PROFILE from here too: rebuild all of it (build_runtime.ps1, no -Only) after a change.
    used = ['regs'] + (['x87'] if '--x87' in args else []) + \
           [n for n, s in (('fsw', '--no-fsw'), ('rdata', '--no-rdata'), ('calls', '--no-calls')) if s not in args]
    with open(os.path.join(regs, 'x86_build_info.h'), 'w') as h:
        h.write('#pragma once\n#define X86_CODE_PASSES "%s"\n#define X86_PROFILE %d\n'
                % (' '.join(used + (['check'] if check else []) + (['prof'] if prof else [])), 1 if prof else 0))
    for name in os.listdir(regs):
        if re.match(r'x86_recomp\.\d+\.cpp$|x86_imp_decls\.h$|x86_rdata_fold\.h$|x86_build_info\.h$|hooks\.txt$', name):
            with open(os.path.join(regs, name), 'rb') as a, open(os.path.join(game, name), 'wb') as b:
                b.write(a.read())
    for name in ('x86_imp_decls.h', 'hooks.txt'):
        if not os.path.exists(os.path.join(regs, name)) and os.path.exists(os.path.join(game, name)):
            os.remove(os.path.join(game, name))


if '--pc' in args:
    passes()
    print('code for the PC build written to', game)
    sys.exit(0)
if check:
    sys.exit('--check is for the PC build only (use it with --pc)')

for attempt in range(8):
    passes()
    r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                        os.path.join(root, 'x360', 'build_gen.ps1')], capture_output=True, text=True)
    out = r.stdout + r.stderr
    if r.returncode == 0:
        print(out.strip().splitlines()[-1] if out.strip() else 'ok')
        sys.exit(0)
    found = []
    for f, line in ICE.findall(out):
        name = None
        with open(os.path.join(game, 'x86_recomp.%s.cpp' % f), encoding='utf-8') as src:
            for i, text in enumerate(src, 1):
                if text.startswith('X86_FUNC('):
                    name = text[len('X86_FUNC('):text.index(')')]
                if i == int(line):
                    break
        if name:
            found.append(name)
    if not found:
        print(out[-3000:])
        sys.exit(1)
    with open(skip_file, 'a') as s:
        for n in found:
            s.write(n + '\n')
    print('attempt %d: %d more functions left alone: %s' % (attempt + 1, len(found), ' '.join(found)))
sys.exit(1)
