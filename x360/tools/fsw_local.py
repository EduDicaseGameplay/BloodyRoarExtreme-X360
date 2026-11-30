"""v42: the x87 status word of a compare read from a local by the fnstsw after it (after x87_local.py).

MSVC compiles a float comparison as fcom/fcomp, fnstsw ax, test ah, N and a jump. In the generated code that is
x87_compare(ctx, ...), which stores ctx.fsw, then x87_status_at(ctx, d), which loads ctx.fsw a few instructions
later: on the Xenon a load-hit-store (tens of cycles) in every float comparison (v41 .cod: the lhz of ctx+0x46 right
after the compare). 1182 of these reads in Bloody Roar Extreme.

Within a run of code with no label, call or return between them, the value the compare stored is the value the read
loads: the compare also keeps it in a local (x87_fsw_), and the read takes the local. The compare still stores ctx.fsw,
so everything else (callees, code after a label, fxam, fnstenv) sees the same ctx as before. A run ends at a label (a
branch may come in), at any call or return (the callee or caller may change or read ctx.fsw), and at anything else that
touches ctx.fsw or the x87 environment.

--check (PC reference build only) compares the local with ctx.fsw at every read it replaces.

  python fsw_local.py <dir> [--check]     (rewrites x86_recomp.*.cpp in place)
"""
import os
import re
import sys

FUNC_RE = re.compile(r'^(X86_FUNC\([^)]*\)) \{\n', re.M)
LABEL_RE = re.compile(r'^loc_[0-9A-F]+:')
# a run ends at any of these
BARRIER_RE = re.compile(r'\b(?:sub_[0-9A-Fa-f]{8}|__imp__sub_[0-9A-Fa-f]{8}|x86_icall|x86_kernel|x86_rep_movs|x86_rep_stos|'
                        r'x86_trap|x86_priv|x86_resume|x86_trace|x86_cpuid)\(|\breturn;|ctx\.fsw|x87_examine\(|'
                        r'X86_SAVE_REGS\(\)|X86_RELOAD_REGS\(\)')
TOKEN_RE = re.compile(r'x87_compare\(ctx, |x87_status_at\(ctx, (\d+)u\)|x87_status\(ctx\)')

HEADER = '''
// fsw_local.py: the status word of a compare kept in a local for the fnstsw after it (see x360/tools/fsw_local.py)
#ifdef _XBOX
#define X86_FSW_INLINE __forceinline
#else
#define X86_FSW_INLINE inline
#endif
X86_FSW_INLINE uint16_t x87_compare_r(X86Context& ctx, uint16_t prev, double a, double b) {
    uint16_t c;
    if (a > b) c = 0;
    else if (a < b) c = 0x0100;
    else if (a == b) c = 0x4000;
    else c = 0x4500;  // unordered: a NaN
    const uint16_t f = uint16_t((prev & ~0x4500) | c);
    ctx.fsw = f;
    return f;
}
#ifdef X86_FSW_CHECK
void x86_fsw_check_failed(uint16_t local, uint16_t ctx_fsw);
#endif
X86_FSW_INLINE uint16_t x87_status_l(X86Context& ctx, uint16_t fsw, unsigned depth) {
#ifdef X86_FSW_CHECK
    if (fsw != ctx.fsw) x86_fsw_check_failed(fsw, ctx.fsw);
#endif
    return uint16_t((fsw & ~0x3800) | (((ctx.top - depth) & 7) << 11));
}
'''


def paren_end(text, i):
    """index of the ')' closing the '(' just before i"""
    depth = 1
    while i < len(text):
        c = text[i]
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError('unbalanced: ' + text[:80])


def rewrite_body(body, stats):
    out = []
    known = False
    used = False
    for line in body.split('\n'):
        if LABEL_RE.match(line):
            known = False
            out.append(line)
            continue
        res = []
        pos = 0
        while True:
            m = TOKEN_RE.search(line, pos)
            b = BARRIER_RE.search(line, pos)
            if b and (not m or b.start() < m.start()):
                known = False
                res.append(line[pos:b.end()])
                pos = b.end()
                continue
            if not m:
                break
            res.append(line[pos:m.start()])
            if m.group(0).startswith('x87_compare'):
                end = paren_end(line, m.end())
                args = line[m.end():end]
                # the arguments are the stack values and memory reads: no call or ctx.fsw inside
                if BARRIER_RE.search(args):
                    raise ValueError('barrier inside a compare: ' + line.strip()[:120])
                res.append('(x87_fsw_ = x87_compare_r(ctx, %s, %s))' % ('x87_fsw_' if known else 'ctx.fsw', args))
                known = True
                used = True
                stats['compares'] += 1
                pos = end + 1
            else:
                depth = m.group(1) or '0'
                if known:
                    res.append('x87_status_l(ctx, x87_fsw_, %su)' % depth)
                    stats['local'] += 1
                else:
                    res.append(m.group(0))
                    stats['kept'] += 1
                pos = m.end()
        res.append(line[pos:])
        out.append(''.join(res))
    text = '\n'.join(out)
    if used:
        text = '\tuint16_t x87_fsw_ = 0;\n' + text
    return text


def main():
    d = sys.argv[1]
    check = '--check' in sys.argv[2:]
    stats = {'compares': 0, 'local': 0, 'kept': 0}
    for name in sorted(os.listdir(d)):
        if not re.match(r'x86_recomp\.\d+\.cpp$', name):
            continue
        p = os.path.join(d, name)
        text = open(p, encoding='utf-8').read()
        out = []
        pos = 0
        for m in FUNC_RE.finditer(text):
            end = text.index('\n}\n', m.end())
            out.append(text[pos:m.end()])
            out.append(rewrite_body(text[m.end():end + 1], stats))
            pos = end + 1
        out.append(text[pos:])
        text = ''.join(out)
        inc = text.rfind('#include')
        eol = text.index('\n', inc) + 1
        text = text[:eol] + ('\n#define X86_FSW_CHECK 1' if check else '') + HEADER + text[eol:]
        with open(p, 'w', encoding='utf-8', newline='\n') as o:
            o.write(text)
    print('fsw_local: %d compares keep the status in a local, %d status reads from it, %d still from ctx%s'
          % (stats['compares'], stats['local'], stats['kept'], ', with checks' if check else ''))


if __name__ == '__main__':
    main()
