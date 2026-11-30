"""v42: cheaper calls between recompiled functions (after regs_local, x87_local and rdata_const).

regs_local.py stores all eight guest registers to ctx before every call and return and loads all eight after each
call. In the v41 .cod of sub_0001CEF0 a call is 8 stw, bl, 8 lwz, and the next call stores the same values again. On
the Xenon a load of a value stored a few cycles before is a load-hit-store (tens of cycles): the callee's entry loads
read what the caller has just stored. Two changes, neither changes what the code computes:

  1. A store only for the registers that may differ from ctx at that point: written since the last point where the
     locals and ctx were the same (the entry, a reload after a call, an earlier store). A forward, may-dirty data flow
     over the function's gotos and labels (as x87_local.py walks them), to a fixed point. A register that is not
     dirty holds what ctx holds, so not storing it changes nothing. Code no walk reaches keeps the full store.
     (JSRF/MC3 call_local.py stored the registers written anywhere in the function; this is the same rule per point.)
  2. A direct call to the recompiled body __imp__sub_X when neither runtime replaces sub_X: the weak name is resolved
     only by the linker, so the compiler could never expand a small function in its caller (JSRF call_local.py).
     The replaced functions are read from the runtimes' objects (dumpbin/llvm-nm lists, --hooks) and every symbol of
     config/game.toml is kept on the weak name as well.

--check emits, at each store that leaves a register out, a test that the register left out holds what ctx holds
(X86_SAVE_CHECK, defined by the PC build's x86_ops.h): the PC reference build run with it proves point 1 on the code
it runs. The 360 build never has --check.

  python calls_local.py <generated dir> <game.toml> --hooks <file> [--hooks <file>...] [--check]
"""
import os
import re
import sys

REGS = ['eax', 'ecx', 'edx', 'ebx', 'esp', 'ebp', 'esi', 'edi']
ALL = 0xFF
REG_ALT = '|'.join(REGS)
# what moves the state, in the order it appears on a line
TOKEN_RE = re.compile(r'X86_SAVE_REGS\(\)|X86_RELOAD_REGS\(\)|X86_LOAD_REGS\(\)|\bgoto (loc_[0-9A-F]+);|\breturn;|'
                      r'X86_PUSH32\(|'
                      r'\b(' + REG_ALT + r')_\s*(?:=(?!=)|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=|\+\+|--)|'
                      r'(?:\+\+|--)\s*(' + REG_ALT + r')_\b')
# a register used any other way that could write it: none in the v41 code (checked by this script, see below)
ADDR_RE = re.compile(r'&\s*(' + REG_ALT + r')_\b')
LABEL_RE = re.compile(r'^(loc_[0-9A-F]+):')
INSN_RE = re.compile(r'^\t// [0-9A-F]{8} (\w+)')
FUNC_RE = re.compile(r'^X86_FUNC\(__imp__sub_([0-9A-F]{8})\) \{\n', re.M)
CALL_RE = re.compile(r'(?<![A-Za-z0-9_])sub_([0-9A-F]{8})\(ctx, base\)')
NO_FALL = ('jmp', 'ret', 'retn', 'retf', 'iret', 'iretd')

HEADER = '''
// calls_local.py: stores of the registers that may differ from ctx only (see x360/tools/calls_local.py)
#define X86_SV1(m, i, r) ((m) & (1u << (i)) ? (void)(ctx.r = r##_) : (void)0)
#define X86_SAVE_M(m) (X86_SV1(m, 0, eax), X86_SV1(m, 1, ecx), X86_SV1(m, 2, edx), X86_SV1(m, 3, ebx), \\
    X86_SV1(m, 4, esp), X86_SV1(m, 5, ebp), X86_SV1(m, 6, esi), X86_SV1(m, 7, edi), (void)0)
'''
CHECK_HEADER = '''
// --check: a register left out of a store must hold what ctx holds (PC reference build only)
void x86_save_check_failed(const char* func, unsigned site, unsigned mask, unsigned bad);
#define X86_CK1(m, i, r) ((m) & (1u << (i)) || ctx.r == r##_ ? 0u : (1u << (i)))
#define X86_SAVE_CHECK(f, s, m) do { unsigned bad_ = X86_CK1(m, 0, eax) | X86_CK1(m, 1, ecx) | X86_CK1(m, 2, edx) | \\
    X86_CK1(m, 3, ebx) | X86_CK1(m, 4, esp) | X86_CK1(m, 5, ebp) | X86_CK1(m, 6, esi) | X86_CK1(m, 7, edi); \\
    if (bad_) x86_save_check_failed(f, s, m, bad_); } while (0)
'''


def bit(name):
    return 1 << REGS.index(name)


def parse(body):
    """items as x87_local.py makes them: ['label', name, line] | ['insn', mnemonic, [lines]] | ['line', None, line]"""
    items = []
    for line in body.split('\n'):
        lm = LABEL_RE.match(line)
        im = INSN_RE.match(line)
        if lm:
            items.append(['label', lm.group(1), line])
        elif im:
            items.append(['insn', im.group(1), [line]])
        elif items and items[-1][0] == 'insn':
            items[-1][2].append(line)
        else:
            items.append(['line', None, line])
    return items


IF_RE = re.compile(r'\bif \(')


def match_close(text, i, open_c, close_c):
    """index of the close_c matching the open_c at text[i]"""
    depth = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == '\\' else 1
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError('unbalanced: ' + text[:100])


def union(a, b):
    """may-dirty union, None = cannot get here"""
    if a is None:
        return b
    if b is None:
        return a
    return a | b


class Walk:
    def __init__(self, items):
        self.items = items
        self.label = {}  # label -> may-dirty mask on entry (from every branch and fallthrough seen)
        self.saves = {}  # save index -> mask (None: never reached)
        self.changed = False

    def seq(self, text, i, end, cur, record):
        """text[i:end] as a C statement sequence; returns the state after it (None: it never falls through).
        The generated code has no else, no loop with a store or a register write that matters here, and switches
        only at line level (handled by the caller): an if is the only branch inside a line. Its body runs on a copy
        of the state, and after it the two ways join (v42 fix: the divide error traps and the conditional tail
        calls store and reload inside an if; taking those as unconditional left registers out on the other way)."""
        while i < end:
            m = TOKEN_RE.search(text, i, end)
            f = IF_RE.search(text, i, end)
            if f and (not m or f.start() < m.start()):
                c_open = f.end() - 1
                c_close = match_close(text, c_open, '(', ')')
                cur = self.seq(text, c_open + 1, c_close, cur, record)  # the condition: reads only, in practice
                k = c_close + 1
                while k < end and text[k] == ' ':
                    k += 1
                if k < end and text[k] == '{':
                    b_end = match_close(text, k, '{', '}')
                    body_cur = self.seq(text, k + 1, b_end, cur, record)
                    i = b_end + 1
                else:  # a single statement, up to its ';'
                    b_end = text.index(';', k)
                    body_cur = self.seq(text, k, b_end + 1, cur, record)
                    i = b_end + 1
                cur = union(cur, body_cur) if cur is not None else None
                continue
            if not m:
                break
            t = m.group(0)
            i = m.end()
            if t == 'X86_SAVE_REGS()':
                if record:
                    k = self.save_no
                    self.save_no += 1
                    self.saves[k] = cur
                if cur is not None:
                    cur = 0
            elif t in ('X86_RELOAD_REGS()', 'X86_LOAD_REGS()'):
                if cur is not None:
                    cur = 0
            elif t == 'return;':
                cur = None
            elif m.group(1):  # goto: the rest of this sequence is not reached from here
                if cur is not None:
                    old = self.label.get(m.group(1))
                    new = cur if old is None else old | cur
                    if new != old:
                        self.label[m.group(1)] = new
                        self.changed = True
                cur = None
            elif t == 'X86_PUSH32(':
                if cur is not None:
                    cur |= bit('esp')
            else:
                r = m.group(2) or m.group(3)
                if cur is not None:
                    cur |= bit(r)
        return cur

    def run_line(self, line, cur, record):
        """one line: returns the state after it. cur: mask, or None where no walk has reached yet."""
        self.changed = False
        cur = self.seq(line, 0, len(line), cur, record)
        return cur, self.changed

    def once(self, record):
        changed = False
        cur = 0
        self.save_no = 0
        for kind, name, payload in self.items:
            if kind == 'label':
                known = self.label.get(name)
                if cur is not None:
                    new = cur if known is None else known | cur
                    if new != known:
                        self.label[name] = new
                        changed = True
                cur = self.label.get(name)
                continue
            lines = [payload] if kind == 'line' else payload
            switch_state = None
            for line in lines:
                s = line.lstrip()
                if s.startswith('switch ('):
                    switch_state = cur
                elif switch_state is not None and (s.startswith('case ') or s.startswith('default:')):
                    cur = switch_state
                cur, c = self.run_line(line, cur, record)
                changed |= c
            if kind == 'insn' and name in NO_FALL:
                cur = None
        return changed

    def solve(self):
        for _ in range(200):
            if not self.once(False):
                break
        else:
            raise RuntimeError('no fixed point')
        self.saves = {}
        self.once(True)
        return self.saves


def rewrite_function(addr, body, check, hooks, defined, stats):
    if 'X86_LOAD_REGS()' in body:
        if ADDR_RE.search(body):
            raise RuntimeError('sub_%s takes a register address: the analysis does not cover it' % addr)
        items = parse(body)
        saves = Walk(items).solve()
        n = [0]

        def save(m):
            k = n[0]
            n[0] += 1
            mask = saves.get(k)
            if mask is None:
                mask = ALL  # no walk reaches it: the full store
            stats['saves'] += 1
            stats['stores'] += bin(mask).count('1')
            if check and mask != ALL:
                return 'X86_SAVE_CHECK("sub_%s", %du, 0x%02Xu); X86_SAVE_M(0x%02Xu)' % (addr, k, mask, mask)
            return 'X86_SAVE_M(0x%02Xu)' % mask

        body = re.sub(r'X86_SAVE_REGS\(\)', save, body)
        if n[0] != len(saves):
            raise RuntimeError('sub_%s: %d stores, %d analysed' % (addr, n[0], len(saves)))

    def direct(m):
        if m.group(1) in defined and m.group(1) not in hooks:
            stats['direct'] += 1
            return '__imp__sub_%s(ctx, base)' % m.group(1)
        stats['weak'] += 1
        return m.group(0)

    return CALL_RE.sub(direct, body)


def main():
    args = sys.argv[1:]
    check = '--check' in args
    hook_files = [args[i + 1] for i, a in enumerate(args) if a == '--hooks']
    pos = [a for i, a in enumerate(args) if not a.startswith('--') and (i == 0 or args[i - 1] != '--hooks')]
    gen, toml_path = pos[0], pos[1]
    hooks = set()
    for f in hook_files:
        hooks.update(re.findall(r'sub_([0-9A-F]{8})', open(f).read()))
    for line in open(toml_path, encoding='utf-8'):
        m = re.match(r'\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*0x([0-9A-Fa-f]+)', line)
        if m and int(m.group(1), 16):
            hooks.add('%08X' % int(m.group(1), 16))
    files = sorted(f for f in os.listdir(gen) if re.match(r'x86_recomp\.\d+\.cpp$', f))
    defined = set()
    for f in files:
        defined.update(FUNC_RE.findall(open(os.path.join(gen, f), encoding='utf-8').read()))
    with open(os.path.join(gen, 'x86_imp_decls.h'), 'w', encoding='utf-8', newline='\n') as h:
        h.write('// written by x360/tools/calls_local.py: the recompiled bodies, for direct calls\n#pragma once\n')
        h.write(''.join('X86_EXTERN_FUNC(__imp__sub_%s);\n' % a for a in sorted(defined)))
    stats = {'saves': 0, 'stores': 0, 'direct': 0, 'weak': 0}
    for f in files:
        path = os.path.join(gen, f)
        text = open(path, encoding='utf-8').read()
        out = []
        pos_ = 0
        for m in FUNC_RE.finditer(text):
            end = text.index('\n}\n', m.end())
            out.append(text[pos_:m.end()])
            out.append(rewrite_function(m.group(1), text[m.end():end + 1], check, hooks, defined, stats))
            pos_ = end + 1
        out.append(text[pos_:])
        text = ''.join(out)
        inc = text.rfind('#include')
        eol = text.index('\n', inc) + 1
        text = text[:eol] + '#include "x86_imp_decls.h"\n' + HEADER + (CHECK_HEADER if check else '') + text[eol:]
        with open(path, 'w', encoding='utf-8', newline='\n') as o:
            o.write(text)
    with open(os.path.join(gen, 'hooks.txt'), 'w', encoding='ascii', newline='\n') as o:
        o.write('\n'.join('sub_' + a for a in sorted(hooks)) + '\n')
    print('calls_local: %d stores of %d registers kept of %d (%.0f%%), %d direct calls, %d through the weak name, '
          '%d functions kept on it%s' % (stats['saves'], stats['stores'], stats['saves'] * 8,
                                         100.0 * stats['stores'] / max(1, stats['saves'] * 8), stats['direct'],
                                         stats['weak'], len(hooks), ', with checks' if check else ''))


if __name__ == '__main__':
    main()
