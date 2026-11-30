"""v42: float constants the game reads from its read-only .rdata become host constants (after regs_local/x87_local).

The x87 code reads its constants from absolute addresses in .rdata (fld [0x0013FC68], fmul [0x0013FC70], fcomp
[0x0013FC68]...): about 4400 places in Bloody Roar Extreme. Each read took the guest path: the folded address, a byte
reversed load into a general register, a store to the stack and a float load from there. On the Xenon that last step
is a load-hit-store (tens of cycles) every time (v41 .cod of x86_recomp.1: lwbrx, stw, lfs on one stack slot). .rdata
is not writable in the XBE (section flags without bit 0), so the value is the one in the file: this pass puts it in a
host constant, a static const union initialised with the same bits, read with one plain float load.

Only these reads are changed: X86_MEMF32(ea) or X86_MEMF64(ea) on an instruction line whose ea is a constant inside a
non-writable section with initialised data, past the kernel thunk table (the runtime writes that table at boot), and
never an address the generated code stores to with a constant ea. A store through a register cannot be seen here, so
the runtime compares the folded range with the XBE file every 10 s and logs any change (x86_rdata_fold.h, written
here, read by app/main360.cpp): the proof that the folded values stayed the ones the game reads.

  python rdata_const.py <generated dir> <default.xbe>
"""
import os
import re
import struct
import sys

LINE_RE = re.compile(r'^(\t\{ uint32_t ea = \(uint32_t\)\(0x([0-9A-F]+)u\); )(.*)$')
READ_RE = re.compile(r'X86_MEMF(32|64)\(ea\)(?!\s*(?:=(?!=)|\+=|-=|\*=|/=))')
# anything that may write through ea on a constant-ea line
STORE_RE = re.compile(r'X86_MEM(?:8|16|32|64|F32|F64)\(ea[^)]*\)\s*(?:=(?!=)|\+=|-=|\*=|/=|&=|\|=|\^=|<<=|>>=|\+\+|--)|'
                      r'x86_stxmm\(base, ea|x87_store80\(base, ea|x86_xs_st[a-z]*\(base, ea|X86_ATOMIC_[A-Z]+\([^,]+, ea')
EA_REASSIGN_RE = re.compile(r'\bea\s*(?:=(?!=)|\+=|-=|\+\+|--)')


def xbe_sections(path):
    d = open(path, 'rb').read()
    base = struct.unpack_from('<I', d, 0x104)[0]
    count = struct.unpack_from('<I', d, 0x11C)[0]
    headers = struct.unpack_from('<I', d, 0x120)[0] - base
    out = []
    for i in range(count):
        flags, va, vsize, raw, rsize, name_va = struct.unpack_from('<IIIIII', d, headers + i * 56)
        n = name_va - base
        name = d[n:d.index(b'\0', n)].decode('ascii', 'replace')
        data = d[raw:raw + min(rsize, vsize)] + b'\0' * max(0, vsize - rsize)
        out.append((name, flags, va, vsize, data))
    return out


def kernel_thunk(gen):
    text = open(os.path.join(gen, 'x86_func_mapping.cpp'), encoding='utf-8').read()
    return int(re.search(r'X86KernelThunk = 0x([0-9A-Fa-f]+)u', text).group(1), 16)


def main():
    gen, xbe = sys.argv[1], sys.argv[2]
    sections = xbe_sections(xbe)
    thunk = kernel_thunk(gen)
    # the read-only sections with data; the one holding the thunk table starts past its zero terminator
    ranges = []
    for name, flags, va, vsize, data in sections:
        # .rdata only: not writable (bit 0) and preloaded (bit 1), so it is in memory as in the file from the start
        if name != '.rdata' or flags & 1 or not flags & 2:
            continue
        lo = va
        if va <= thunk < va + vsize:
            k = thunk - va
            while k + 4 <= vsize and struct.unpack_from('<I', data, k)[0]:
                k += 4
            lo = va + k + 4
        ranges.append((name, lo, va + vsize, va, data))
    if not ranges:
        sys.exit('no read-only data section found')

    def section_of(a, size):
        for name, lo, hi, va, data in ranges:
            if lo <= a and a + size <= hi:
                return data, va
        return None, None

    files = sorted(f for f in os.listdir(gen) if re.match(r'x86_recomp\.\d+\.cpp$', f))
    texts = {f: open(os.path.join(gen, f), encoding='utf-8').read() for f in files}
    # addresses stored to with a constant ea anywhere: never folded
    written = set()
    for text in texts.values():
        for line in text.split('\n'):
            m = LINE_RE.match(line)
            if m and STORE_RE.search(m.group(3)):
                a = int(m.group(2), 16)
                written.update(range(a, a + 16))
    folded = lines = 0
    addrs = set()
    for f in files:
        text = texts[f]
        consts = {}
        out = []
        for line in text.split('\n'):
            m = LINE_RE.match(line)
            if not m or EA_REASSIGN_RE.search(m.group(3)) or STORE_RE.search(m.group(3)):
                out.append(line)
                continue
            a = int(m.group(2), 16)

            def fold(r):
                global_size = 4 if r.group(1) == '32' else 8
                if any(x in written for x in range(a, a + global_size)):
                    return r.group(0)
                data, va = section_of(a, global_size)
                if data is None:
                    return r.group(0)
                if global_size == 4:
                    bits = struct.unpack_from('<I', data, a - va)[0]
                    name = 'x86_rdf_%08X' % a
                    consts[name] = 'static const X86RdF32 %s = {0x%08Xu};' % (name, bits)
                else:
                    bits = struct.unpack_from('<Q', data, a - va)[0]
                    name = 'x86_rdd_%08X' % a
                    consts[name] = 'static const X86RdF64 %s = {0x%016Xull};' % (name, bits)
                addrs.add(a)
                return name + '.f'

            body, n = READ_RE.subn(fold, m.group(3))
            if body != m.group(3):
                lines += 1
                folded += n
            out.append(m.group(1) + body)
        text = '\n'.join(out)
        if consts:
            header = ('\n// rdata_const.py: guest .rdata float constants as host constants (see x360/tools/rdata_const.py)\n'
                      'union X86RdF32 { uint32_t u; float f; };\nunion X86RdF64 { uint64_t u; double f; };\n' +
                      '\n'.join(consts[k] for k in sorted(consts)) + '\n')
            inc = text.rfind('#include')
            eol = text.index('\n', inc) + 1
            text = text[:eol] + header + text[eol:]
        with open(os.path.join(gen, f), 'w', encoding='utf-8', newline='\n') as o:
            o.write(text)
    # the folded range for the runtime's check: from the lowest to the highest folded byte
    lo = min(addrs) if addrs else 0
    hi = max(addrs) + 8 if addrs else 0
    with open(os.path.join(gen, 'x86_rdata_fold.h'), 'w', encoding='utf-8', newline='\n') as h:
        h.write('// written by x360/tools/rdata_const.py: the guest range whose float constants the generated code reads\n'
                '// as host constants; app/main360.cpp compares it with the XBE every 10 s\n#pragma once\n'
                '#define X86_RDATA_FOLD_LO 0x%08Xu\n#define X86_RDATA_FOLD_HI 0x%08Xu\n#define X86_RDATA_FOLD_READS %du\n'
                '#define X86_RDATA_FOLD_CONSTS %du\n' % (lo, hi, folded, len(addrs)))
    print('rdata_const: %d reads on %d lines now host constants (%d addresses, %08X..%08X), %d bytes excluded as stored to'
          % (folded, lines, len(addrs), lo, hi, len(written)))


if __name__ == '__main__':
    main()
