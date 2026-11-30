"""v43 profile builds only: each recompiled function marks itself in ctx.prof_fn (the last pass, after calls_local).

The sampler of app/main360.cpp walked the guest stack from ctx.esp for a return address. With the registers in locals
ctx.esp is only as new as the last call, so the time of a function lands on whatever return address is above it: the
v42 logs put 28-32% on the return of D3DDevice_Swap while the timed parts of the step left no room for that (see
releases/MELHOR_v42_codigo_rapido). This pass gives the exact running function, as the Luigi's Mansion port's profiler
does (KNOWN_ISSUES LM360-19): its own address at its entry and again after every call it makes, so after a callee
returns the time is its caller's again. The HLE and the kernel set bit 31 or 30 while they run (xdk/hle.h,
cpu/dispatch.cpp, X86_PROFILE). The cost is a store of a constant per entry and per call: a measuring build only.

  python prof_mark.py <dir>     (rewrites x86_recomp.*.cpp in place)
"""
import os
import re
import sys

FUNC_RE = re.compile(r'^X86_FUNC\(__imp__sub_([0-9A-F]{8})\) \{\n', re.M)
# a call statement to guest code or the runtime's call paths
CALL_RE = re.compile(r'\b(?:sub_[0-9A-F]{8}|__imp__sub_[0-9A-F]{8}|x86_icall|x86_kernel|x86_resume)\(ctx\b[^;]*\);')

HEADER = '''
// prof_mark.py: the running function in ctx.prof_fn, for the sampler (profile builds only, see x360/tools/prof_mark.py)
#define X86_PROF(a) (ctx.prof_fn = (a))
'''


def main():
    d = sys.argv[1]
    entries = calls = 0
    for name in sorted(os.listdir(d)):
        if not re.match(r'x86_recomp\.\d+\.cpp$', name):
            continue
        p = os.path.join(d, name)
        text = open(p, encoding='utf-8').read()
        out = []
        pos = 0
        for m in FUNC_RE.finditer(text):
            end = text.index('\n}\n', m.end())
            mark = 'X86_PROF(0x%su);' % m.group(1)
            body = text[m.end():end + 1]
            body, n = CALL_RE.subn(lambda c: c.group(0) + ' ' + mark, body)
            calls += n
            entries += 1
            out.append(text[pos:m.end()])
            out.append('\t' + mark + '\n' + body)
            pos = end + 1
        out.append(text[pos:])
        text = ''.join(out)
        inc = text.rfind('#include')
        eol = text.index('\n', inc) + 1
        text = text[:eol] + HEADER + text[eol:]
        with open(p, 'w', encoding='utf-8', newline='\n') as o:
            o.write(text)
    print('prof_mark: %d functions mark their entry, %d calls mark the return' % (entries, calls))


if __name__ == '__main__':
    main()
