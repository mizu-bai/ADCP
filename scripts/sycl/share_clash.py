#!/usr/bin/env python3
"""Share the clash test between host and device, as two named variants.

checkClash has two shapes and both are there for a reason:

    clash_query   SoA layout, branchless, auto-vectorised to AVX2   (host)
    clash_scan    interleaved setCoords, branchless                 (device)

The device cannot use the SoA form without transposing setCoords on every call,
which is not worth it for twenty-odd atoms.  The point is not to collapse them
into one algorithm but to give each *one definition* in energy_device.h with the
predicate constant shared, so they cannot drift apart again.  They did drift:
when the host scan was made branchless and vectorised, the device copy kept the
early-return loop, and nothing caught it because nothing tested it.

Inserted after the ADCP_DEV_INLINE definition, which is what the first attempt
got wrong.
"""
import os
import re

SRC = os.path.expanduser("~/MetaNovas/ADCP-vibe")
HDR = os.path.join(SRC, "energy_device.h")
EC = os.path.join(SRC, "energy.c")
SC = os.path.join(SRC, "sycl_score.cpp")

# start from the committed state
for src, bak in ((HDR, "/tmp/edh.bak"), (EC, "/tmp/ec.bak"), (SC, "/tmp/sc.bak")):
    if os.path.exists(bak):
        open(src, "w").write(open(bak).read())
print("已从备份恢复三个文件")

h = open(HDR).read()
assert "clash_query" not in h

macro = ("#ifdef ADCP_DEVICE\n"
         "#define ADCP_DEV_INLINE static inline\n"
         "#else\n"
         "#define ADCP_DEV_INLINE\n"
         "#endif\n")
assert h.count(macro) == 1, "宏锚点 = %d" % h.count(macro)

block = '''
#ifndef CLASH_R2
#define CLASH_R2 4.84
#endif

/* --- clash test ------------------------------------------------------------
 *
 * Two shapes, both needed.  The host builds an SoA copy of setCoords once per
 * scoring call and scans it branchlessly, which the compiler vectorises to
 * AVX2; the device reads setCoords where it lies, interleaved, and cannot
 * afford the transpose for twenty-odd atoms.  Both are defined here so there is
 * one copy of each -- they drifted apart once already, when the host scan
 * gained vectorisation and the device copy kept an early return.
 */
struct clash_state {
	const double *sx;
	const double *sy;
	const double *sz;
	int n4;		/* padded to a multiple of four for the vector loop */
	int valid;
};

/* SoA, branchless.  Caller guarantees cs->valid. */
ADCP_DEV_INLINE int clash_query(const struct clash_state *cs,
				double x, double y, double z)
{
	int i, hit = 0;

	for (i = 0; i < cs->n4; i++) {
		double dx = x - cs->sx[i];
		double dy = y - cs->sy[i];
		double dz = z - cs->sz[i];
		hit |= (dx * dx + dy * dy + dz * dz) < CLASH_R2;
	}
	return hit;
}

/* Interleaved setCoords, branchless, no transpose needed. */
ADCP_DEV_INLINE int clash_scan(double x, double y, double z,
			       const double *setCoords, int ind)
{
	int i, hit = 0;

	for (i = 0; i < ind; i += 3) {
		double dx = x - setCoords[i];
		double dy = y - setCoords[i + 1];
		double dz = z - setCoords[i + 2];
		hit |= (dx * dx + dy * dy + dz * dz) < CLASH_R2;
	}
	return hit;
}

'''
h = h.replace(macro, macro + block, 1)
open(HDR, "w").write(h)
print("energy_device.h: clash_state / clash_query / clash_scan 已加入宏定义之后")

c = open(EC).read()
m = re.search(r"#define CLASH_R2\s+[0-9.]+[^\n]*\n", c)
assert m, "找不到 CLASH_R2"
c = c[:m.start()] + c[m.end():]
print("energy.c: CLASH_R2 已移出")

m = re.search(r"int checkClash\(double x, double y, double z, double \*setCoords, int ind\)\s*\n\{", c)
assert m, "找不到 checkClash"
j = c.index("{", m.end() - 1)
depth, k = 0, j
while k < len(c):
    if c[k] == "{":
        depth += 1
    elif c[k] == "}":
        depth -= 1
        if depth == 0:
            break
    k += 1
c = c[:m.start()] + '''int checkClash(double x, double y, double z, double *setCoords, int ind)
{
	/* Both forms live in energy_device.h so the device uses the same code. */
	struct clash_state cs;

	cs.sx = g_sx; cs.sy = g_sy; cs.sz = g_sz; cs.n4 = g_sn4; cs.valid = g_svalid;
	if (cs.valid)
		return clash_query(&cs, x, y, z);
	return clash_scan(x, y, z, setCoords, ind);
}''' + c[k + 1:]
open(EC, "w").write(c)
print("energy.c: checkClash 已改为调用共享实现")

s = open(SC).read()
if "dev_checkClash" in s:
    i = s.index("inline int dev_checkClash")
    j = s.index("{", i)
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    end = k + 1
    while end < len(s) and s[end] == "\n":
        end += 1
    s = s[:i] + s[end:]
    s = s.replace("if (dev_checkClash(t[0], t[1], t[2], d_set, ind))",
                  "if (clash_scan(t[0], t[1], t[2], d_set, ind))")
    open(SC, "w").write(s)
    print("sycl_score.cpp: dev_checkClash 已删除，改用 clash_scan")
