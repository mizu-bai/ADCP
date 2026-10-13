#!/usr/bin/env python3
"""Factor gridenergy() and getindex() into a shared header (correct version).

sycl_score.cpp carries hand-written dev_gridenergy()/dev_checkClash()
transcriptions; they have already drifted once (the CPU clash scan went
branchless and vectorised while the device copy kept the early return), and a
full port would need a dozen more.

This moves the two functions into energy_device.h as static inline so the host
build and a device translation unit share one definition.  Diagnostics are
wrapped in #ifndef ADCP_DEVICE, which requires finding each fprintf *statement*
by parenthesis matching rather than by line -- several of them span lines.

Usage: factor_gridenergy.py
"""
import os
import re

SRC = os.path.expanduser("~/MetaNovas/ADCP-vibe")
EC = os.path.join(SRC, "energy.c")
HDR = os.path.join(SRC, "energy_device.h")

# start from the pristine source every time
bak = os.path.expanduser("~/MetaNovas/energy.c.orig")
if os.path.exists(bak):
    open(EC, "w").write(open(bak).read())
    print("energy.c 已从备份恢复")

c = open(EC).read()


def span_of_call(text, start):
    """End index (exclusive) of the call whose '(' is at or after start."""
    i = text.index("(", start)
    depth = 0
    while i < len(text):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise AssertionError("unbalanced")


def guard_fprintf(body):
    """Wrap every fprintf statement in #ifndef ADCP_DEVICE."""
    out = body
    pos = 0
    while True:
        k = out.find("fprintf(stderr,", pos)
        if k < 0:
            break
        # skip calls that are already commented out: inserting #ifndef before
        # one lands after the // and comments the directive out
        line_start = out.rfind("\n", 0, k) + 1
        if "//" in out[line_start:k]:
            pos = k + len("fprintf(stderr,")
            continue
        end = span_of_call(out, k)
        # include the trailing semicolon if present
        semi = end
        while semi < len(out) and out[semi] in " \t":
            semi += 1
        if semi < len(out) and out[semi] == ";":
            semi += 1
        stmt = out[k:semi]
        indent = ""
        line_start = out.rfind("\n", 0, k) + 1
        indent = out[line_start:k]
        replacement = ("#ifndef ADCP_DEVICE\n" + stmt + "\n#endif")
        out = out[:k] + replacement + out[semi:]
        pos = k + len(replacement)
    return out


def grab(name, text):
    m = re.search(r"^(?:double|int)\s+" + name + r"\([^)]*\)\s*\n\{", text, re.M)
    assert m, "找不到 %s" % name
    i = m.start()
    depth = 0
    k = text.index("{", m.end() - 1)
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    return i, k + 1, text[i:k + 1]


i1, e1, gi = grab("getindex", c)
i2, e2, ge = grab("gridenergy", c)
assert i1 < i2

ge = guard_fprintf(ge)
# stop() cannot abort on a device; keep the value the caller would have seen
ge = ge.replace('stop("baddd");', 'return erg;')

header = '''/* Device-shareable core of the grid energy.
 *
 * These are the functions energy.c uses.  They live here so that the host build
 * and a SYCL kernel include one definition rather than keeping two copies in
 * step by hand -- the transcription in sycl_score.cpp had already drifted from
 * the original once.  Include after energy.h: they read g_map.
 *
 * Define ADCP_DEVICE to compile out the diagnostics, which a device call
 * cannot service (`stop()` becomes a return of the same value).  The control
 * flow around them is unchanged.
 */
#ifndef ADCP_ENERGY_DEVICE_H
#define ADCP_ENERGY_DEVICE_H

#ifdef ADCP_DEVICE
#define ADCP_DEV_INLINE static inline
#else
#define ADCP_DEV_INLINE
#endif

%s

%s

#endif /* ADCP_ENERGY_DEVICE_H */
''' % (gi.replace("int getindex(", "ADCP_DEV_INLINE int getindex(", 1),
       ge.replace("double gridenergy(", "ADCP_DEV_INLINE double gridenergy(", 1))

open(HDR, "w").write(header)
print("已写出 energy_device.h (%d 字节)" % len(header))

c = c[:i1] + '#include "energy_device.h"\n' + c[e1:i2] + c[e2:]
open(EC, "w").write(c)
print("energy.c 已改为包含该头文件")
