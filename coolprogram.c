// coolprogram
//
//   build:  make  → ./coolprogram        make gpu  → ./coolprogram-gpu  (OpenCL)
//   run:    ./coolprogram   in kitty, the bigger the window the better. press ? for keys.
//   see AGENTS.md for notes on the code

#ifndef __OPENCL_C_VERSION__
#define HOST 1
#define _GNU_SOURCE
#include <math.h>
#include <omp.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#ifdef GPU
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#endif
#define SCN_
#define SC_
#define CONST_ static const
#else
#define HOST 0
typedef uint uint32_t;
#define CONST_ __constant
#define dot dot3
#define cross cross3
static inline float sinf(float x) { return sin(x); }
static inline float cosf(float x) { return cos(x); }
static inline float tanf(float x) { return tan(x); }
static inline float atanf(float x) { return atan(x); }
static inline float atan2f(float y, float x) { return atan2(y, x); }
static inline float sqrtf(float x) { return sqrt(x); }
static inline float expf(float x) { return exp(x); }
static inline float powf(float x, float y) { return pow(x, y); }
static inline float fabsf(float x) { return fabs(x); }
static inline float floorf(float x) { return floor(x); }
static inline float fminf(float a, float b) { return fmin(a, b); }
static inline float fmaxf(float a, float b) { return fmax(a, b); }
static inline float hypotf(float a, float b) { return hypot(a, b); }
#endif

typedef struct { float x, y, z; } v3;
static inline v3 V(float x, float y, float z) { v3 r = {x, y, z}; return r; }
static inline v3 add(v3 a, v3 b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline v3 sub(v3 a, v3 b) { return V(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline v3 mul(v3 a, float s) { return V(a.x * s, a.y * s, a.z * s); }
static inline v3 mulv(v3 a, v3 b) { return V(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len(v3 a) { return sqrtf(dot(a, a)); }
static inline v3 norm(v3 a) { return mul(a, 1.0f / (len(a) + 1e-20f)); }
static inline v3 cross(v3 a, v3 b) { return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline v3 vmix(v3 a, v3 b, float k) { return add(a, mul(sub(b, a), k)); }
static inline float clampf(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static inline float mixf(float a, float b, float k) { return a + (b - a) * k; }
static inline float smooth(float a, float b, float x) { float t = clampf((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }
static inline v3 reflect(v3 d, v3 n) { return sub(d, mul(n, 2 * dot(d, n))); }
static inline float hash1(float n) { float s = sinf(n) * 43758.5453f; return s - floorf(s); }
#if HOST
static inline float frand(void) { return (float)rand() / (float)RAND_MAX; }
static inline float frange(float a, float b) { return a + (b - a) * frand(); }
#endif

typedef struct {
    v3 skyTop, skyHor, mist, moon, key, fill, fillDir, amb, waterDeep, lantern, mount, snow;
    float moonSize, exposure, keyI;
    float day, cloud, sunYaw, sunPitch;
} Pal;

#define NPAL 5
#if HOST
static const char *PALNAME[NPAL][2] = {{"夜", "night"}, {"夕", "dusk"}, {"霓", "neon"}, {"昼", "day"}, {"朝", "morning"}};
static const Pal PALS[NPAL] = {
    {{0.0015f, 0.002f, 0.007f}, {0.010f, 0.011f, 0.030f}, {0.018f, 0.018f, 0.045f},
     {1.0f, 0.95f, 0.85f}, {0.62f, 0.72f, 1.0f}, {1.0f, 0.55f, 0.28f}, {0.55f, 0.35f, 0.75f},
     {0.030f, 0.032f, 0.060f}, {0.004f, 0.006f, 0.016f}, {1.0f, 0.52f, 0.20f}, {0.030f, 0.032f, 0.070f},
     {0.30f, 0.33f, 0.45f}, 0.050f, 1.0f, 1.6f, 0, 0, -2.95f, 0.20f},
    {{0.004f, 0.003f, 0.012f}, {0.13f, 0.03f, 0.035f}, {0.09f, 0.03f, 0.04f},
     {1.0f, 0.62f, 0.30f}, {1.0f, 0.50f, 0.25f}, {1.0f, 0.42f, 0.32f}, {0.55f, 0.35f, 0.75f},
     {0.05f, 0.025f, 0.05f}, {0.010f, 0.005f, 0.015f}, {1.0f, 0.60f, 0.25f}, {0.10f, 0.035f, 0.07f},
     {0.70f, 0.40f, 0.40f}, 0.075f, 1.1f, 2.0f, 0, 0, -2.95f, 0.20f},
    {{0.003f, 0.0f, 0.009f}, {0.05f, 0.008f, 0.07f}, {0.045f, 0.008f, 0.06f},
     {1.0f, 0.35f, 0.75f}, {0.45f, 0.85f, 1.0f}, {1.0f, 0.22f, 0.55f}, {0.55f, 0.30f, 0.75f},
     {0.03f, 0.02f, 0.06f}, {0.006f, 0.0f, 0.016f}, {0.25f, 0.95f, 1.0f}, {0.06f, 0.01f, 0.09f},
     {0.55f, 0.25f, 0.65f}, 0.065f, 1.2f, 1.8f, 0, 0, -2.95f, 0.20f},
    // 昼
    {{0.07f, 0.17f, 0.52f}, {0.48f, 0.62f, 0.84f}, {0.22f, 0.26f, 0.32f},
     {1.0f, 0.96f, 0.88f}, {1.0f, 0.93f, 0.80f}, {0.36f, 0.46f, 0.72f}, {-0.4f, 0.6f, 0.5f},
     {0.17f, 0.24f, 0.40f}, {0.012f, 0.040f, 0.055f}, {1.0f, 0.55f, 0.22f}, {0.26f, 0.35f, 0.52f},
     {0.95f, 0.97f, 1.0f}, 0.030f, 0.75f, 3.0f, 1.0f, 0.85f, 0.95f, 0.82f},
    // 朝
    {{0.09f, 0.14f, 0.33f}, {0.80f, 0.56f, 0.44f}, {0.42f, 0.32f, 0.32f},
     {1.0f, 0.80f, 0.55f}, {1.0f, 0.70f, 0.46f}, {0.30f, 0.36f, 0.62f}, {0.4f, 0.5f, 0.6f},
     {0.13f, 0.14f, 0.26f}, {0.018f, 0.026f, 0.05f}, {1.0f, 0.55f, 0.22f}, {0.34f, 0.31f, 0.46f},
     {1.0f, 0.84f, 0.78f}, 0.040f, 0.85f, 2.6f, 0.8f, 0.5f, -2.45f, 0.13f},
};
static int palIdx = 0;
#define P (PALS[palIdx])
#endif

#define MAXLANT 16
typedef struct {
    float x, z, y, ph, bright, born, yaw;
    int glyph;
    v3 ux, uy, uz;
} Lantern;

#define MAXRIP 48
typedef struct { float x, z, t0, amp; } Ripple;

#define NGATE 6
#define GATE_GAP 5.5f
typedef struct { float x, z, c, s; } Gate;

#define MAXTREE 12
#define MAXSEG 2800
#define MAXCL 2600
#define MAXBL 56000
#define CANOPY_FAR 6.0f
typedef struct { v3 a, b, lo, hi; float ra, rb; int skip, c0, c1; } Seg;
typedef struct { v3 c; float R, tint; int b0, b1; } Cluster;
typedef struct { v3 c, n, t1, t2; float s, rot, tint; } Blossom;
typedef struct {
    int s0, s1, b0, b1;
    v3 r1c, r1r, r2c, r2r, rlo, rhi;
    v3 lo, hi;
    float shed, heads;
} Tree;

typedef struct { v3 col; float dd; int c; } Sample;

typedef struct {
    Pal pal;
    float T;
    v3 L, ro, fwd, rgt, upv;
    float focal, aspectX;
    int COLS, ROWS, nlant, nrip, ntree, nseg, showTree;
    Lantern lant[MAXLANT];
    Ripple rip[MAXRIP];
    Gate gate[NGATE];
    float pillar[NGATE * 2][2];
    Tree tree[MAXTREE];
} Scene;

#if HOST
static float T = 0;
static v3 L;
static Lantern lant[MAXLANT];
static int nlant = 0;
static Ripple rip[MAXRIP];
static int nrip = 0;
static Gate gate[NGATE];
static float pillar[NGATE * 2][2];
static Seg seg[MAXSEG];
static Cluster clu[MAXCL];
static Blossom blo[MAXBL];
static Tree tree[MAXTREE];
static int nseg = 0, nclu = 0, nblo = 0, ntree = 0, showTree = 1, showTreePetals = 1;
static v3 ro;
static _Thread_local int coarse = 0;
static v3 fwd, rgt, upv;
static float focal, aspectX;
static int COLS = 80, ROWS = 24;
static float moonYaw = -2.95f, moonPitch = 0.20f, moonYawT = -2.95f, moonPitchT = 0.20f;

static void add_ripple(float x, float z, float amp) {
    if (nrip == MAXRIP) { memmove(rip, rip + 1, sizeof(Ripple) * (MAXRIP - 1)); nrip--; }
    rip[nrip++] = (Ripple){x, z, T, amp};
}

static void add_lantern(float x, float z) {
    if (nlant == MAXLANT) { memmove(lant, lant + 1, sizeof(Lantern) * (MAXLANT - 1)); nlant--; }
    float yaw = frange(0, 6.28f);
    lant[nlant++] = (Lantern){x, z, 0, frange(0, 6.28f), frange(0.85f, 1.1f), T, yaw, rand() % 3,
                              V(cosf(yaw), 0, -sinf(yaw)), V(0, 1, 0), V(sinf(yaw), 0, cosf(yaw))};
    add_ripple(x, z, 0.8f);
}
#else
typedef struct {
    __global const Scene *s;
    __global const Seg *seg;
    __global const Cluster *clu;
    __global const Blossom *blo;
    int coarse;
} Ctx;
#undef SCN_
#undef SC_
#define SCN_ Ctx *cx,
#define SC_ cx,
#define P (cx->s->pal)
#define T (cx->s->T)
#define L (cx->s->L)
#define ro (cx->s->ro)
#define fwd (cx->s->fwd)
#define rgt (cx->s->rgt)
#define upv (cx->s->upv)
#define focal (cx->s->focal)
#define aspectX (cx->s->aspectX)
#define COLS (cx->s->COLS)
#define ROWS (cx->s->ROWS)
#define nlant (cx->s->nlant)
#define nrip (cx->s->nrip)
#define ntree (cx->s->ntree)
#define nseg (cx->s->nseg)
#define showTree (cx->s->showTree)
#define lant (cx->s->lant)
#define rip (cx->s->rip)
#define gate (cx->s->gate)
#define pillar (cx->s->pillar)
#define tree (cx->s->tree)
#define seg (cx->seg)
#define clu (cx->clu)
#define blo (cx->blo)
#define coarse (cx->coarse)
#endif

static inline v3 lantern_local(const Lantern *l, v3 p) {
    v3 d = V(p.x - l->x, p.y - l->y, p.z - l->z);
    return V(dot(d, l->ux), dot(d, l->uy), dot(d, l->uz));
}
static inline v3 lantern_center(const Lantern *l) { return add(V(l->x, l->y, l->z), mul(l->uy, 0.19f)); }
static inline float lantern_power(SCN_ const Lantern *l) {
    float fade = smooth(0, 1.2f, T - l->born);
    float f = 1.0f + 0.05f * sinf(T * 9.1f + l->ph) + 0.035f * sinf(T * 23.7f + l->ph * 3) + 0.03f * sinf(T * 4.3f + l->ph * 5);
    f -= 0.12f * powf(fmaxf(0, sinf(T * 0.7f + l->ph * 7)), 40);
    return l->bright * fade * f;
}
static inline v3 flame_pos(SCN_ const Lantern *l) {
    return V(0.005f * sinf(T * 3.1f + l->ph) + 0.002f * sinf(T * 11.3f + l->ph), 0.128f,
             0.005f * cosf(T * 2.7f + l->ph * 2) + 0.002f * sinf(T * 13.1f));
}
static inline v3 lantern_emit(SCN_ float e) {
    v3 deep = mulv(P.lantern, P.lantern);
    v3 hot = vmix(P.lantern, V(1, 0.96f, 0.88f), 0.72f);
    return mul(vmix(deep, hot, smooth(0.5f, 2.0f, e)), e);
}

static inline float sdBox(v3 p, v3 b) {
    v3 q = V(fabsf(p.x) - b.x, fabsf(p.y) - b.y, fabsf(p.z) - b.z);
    v3 m = V(fmaxf(q.x, 0), fmaxf(q.y, 0), fmaxf(q.z, 0));
    return len(m) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0);
}
static inline float sdRBox(v3 p, v3 b, float r) { return sdBox(p, V(b.x - r, b.y - r, b.z - r)) - r; }

enum { M_NONE, M_RED, M_BLACK, M_PLAQUE, M_WOOD, M_BARK, M_ROCK, M_PETAL, M_CANOPY, M_PAPER, M_WAX, M_FLAME };

#define PILLAR_X 1.30f
#define LEAN 0.032f

static float torii(v3 p, int *m) {
    float ax = fabsf(p.x), d, e;
    int mm;
    // hashira
    float px = PILLAR_X - LEAN * p.y;
    float r = 0.165f - 0.012f * p.y;
    d = fmaxf(hypotf(ax - px, p.z) - r, fmaxf(-(p.y + 0.6f), p.y - 2.78f));
    mm = M_RED;
    // kamaki
    e = fmaxf(hypotf(ax - PILLAR_X, p.z) - 0.205f, fabsf(p.y - 0.12f) - 0.34f);
    if (e < d) { d = e; mm = M_BLACK; }
    // daiwa
    e = fmaxf(hypotf(ax - (PILLAR_X - LEAN * 2.68f), p.z) - 0.185f, fabsf(p.y - 2.68f) - 0.065f);
    if (e < d) { d = e; mm = M_BLACK; }
    // nuki
    e = sdRBox(V(p.x, p.y - 2.2f, p.z), V(1.84f, 0.10f, 0.075f), 0.018f);
    if (e < d) { d = e; mm = M_RED; }
    // kusabi
    e = sdBox(V(ax - (PILLAR_X - LEAN * 2.2f), p.y - 2.2f, p.z), V(0.045f, 0.112f, 0.20f));
    if (e < d) { d = e; mm = M_BLACK; }
    // gakuzuka
    e = sdBox(V(p.x, p.y - 2.52f, p.z), V(0.075f, 0.24f, 0.06f));
    if (e < d) { d = e; mm = M_RED; }
    // gaku
    e = sdRBox(V(p.x, p.y - 2.52f, p.z - 0.088f), V(0.175f, 0.20f, 0.032f), 0.012f);
    if (e < d) { d = e; mm = M_PLAQUE; }
    // shimaki
    float by = 0.022f * p.x * p.x;
    e = sdRBox(V(p.x, p.y - 2.85f - by, p.z), V(1.96f, 0.085f, 0.105f), 0.014f) * 0.9f;
    if (e < d) { d = e; mm = M_RED; }
    // kasagi
    float tip = fmaxf(ax - 1.5f, 0);
    float ky = 0.035f * p.x * p.x + 0.24f * tip * tip;
    v3 kp = V(p.x, p.y - 3.05f - ky, p.z);
    e = sdRBox(kp, V(2.32f, 0.115f, 0.155f + 0.025f * tip), 0.022f) * 0.82f;
    if (e < d) { d = e; mm = kp.y > 0.012f ? M_BLACK : M_RED; }
    *m = mm;
    return d;
}

static inline float path_x(float z) { return -3.4f * (1 - cosf(z * 0.075f)); }
static inline v3 gate_local(const Gate *g, v3 p) {
    float qx = p.x - g->x, qz = p.z - g->z;
    return V(qx * g->c - qz * g->s, p.y, qx * g->s + qz * g->c);
}
#if HOST
static void gates_build(void) {
    for (int i = 0; i < NGATE; i++) {
        float z = -GATE_GAP * i, a = atanf(-3.4f * 0.075f * sinf(z * 0.075f));
        Gate *g = &gate[i];
        *g = (Gate){path_x(z), z, cosf(a), sinf(a)};
        for (int k = 0; k < 2; k++) {
            float lx = k ? PILLAR_X : -PILLAR_X;
            pillar[i * 2 + k][0] = g->x + lx * g->c, pillar[i * 2 + k][1] = g->z - lx * g->s;
        }
    }
}
#endif
static inline float gate_box(v3 q) { return sdBox(V(q.x, q.y - 1.45f, q.z), V(2.55f, 2.25f, 0.45f)); }
static float gates_map(SCN_ v3 p, int *m) {
    float d = 1e9f;
    int mm = M_NONE;
    for (int i = 0; i < NGATE; i++) {
        v3 q = gate_local(&gate[i], p);
        float b = gate_box(q);
        if (b >= d) continue;
        if (b > 0.25f) { d = b, mm = M_NONE; continue; }
        int gm;
        b = torii(q, &gm);
        if (b < d) d = b, mm = gm;
    }
    *m = mm;
    return d;
}
static v3 nearest_gate_local(SCN_ v3 p) {
    int bi = 0;
    float bd = 1e9f;
    for (int i = 0; i < NGATE; i++) {
        float dx = p.x - gate[i].x, dz = p.z - gate[i].z;
        if (dx * dx + dz * dz < bd) bd = dx * dx + dz * dz, bi = i;
    }
    return gate_local(&gate[bi], p);
}

static float lantern_sdf(v3 q, v3 fl, int *m) {
    v3 c = V(q.x, q.y - 0.19f, q.z);
    float d = fmaxf(sdBox(c, V(0.112f, 0.15f, 0.112f)), -sdBox(c, V(0.106f, 0.2f, 0.106f)));
    int mm = M_PAPER;
    float e = sdRBox(V(q.x, q.y - 0.012f, q.z), V(0.152f, 0.024f, 0.152f), 0.01f);
    if (e < d) { d = e; mm = M_WOOD; }
    float cx = fabsf(q.x) - 0.114f, cz = fabsf(q.z) - 0.114f;
    e = fmaxf(sdBox(V(cx, 0, cz), V(0.01f, 1, 0.01f)), fabsf(q.y - 0.2f) - 0.165f);
    if (e < d) { d = e; mm = M_WOOD; }
    v3 r = V(q.x, q.y - 0.348f, q.z);
    e = fmaxf(sdBox(r, V(0.124f, 0.011f, 0.124f)), -sdBox(r, V(0.098f, 0.05f, 0.098f)));
    if (e < d) { d = e; mm = M_WOOD; }
    e = fmaxf(hypotf(q.x, q.z) - 0.019f, fabsf(q.y - 0.07f) - 0.034f);
    if (e < d) { d = e; mm = M_WAX; }
    v3 f = sub(q, fl);
    e = (len(V(f.x / 0.011f, f.y / 0.027f, f.z / 0.011f)) - 1) * 0.011f;
    if (e < d) { d = e; mm = M_FLAME; }
    *m = mm;
    return d;
}

#if HOST
typedef struct {
    float droop, weep, spread0, spread1, len0, len1, p3, cscale, tint0, tintR;
    v3 reach;
    int midFrom, prune;
} TreeGen;
static TreeGen G;

static uint32_t trs = 0x5a4b3c2du;
static float tr(void) { trs = trs * 1664525u + 1013904223u; return (trs >> 8) * (1.0f / 16777216.0f); }
static float trr(float a, float b) { return a + (b - a) * tr(); }
static v3 trv(void) { v3 d; do d = V(trr(-1, 1), trr(-1, 1), trr(-1, 1)); while (dot(d, d) > 1 || dot(d, d) < 0.05f); return norm(d); }
#endif
static inline v3 vmin(v3 a, v3 b) { return V(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
static inline v3 vmax(v3 a, v3 b) { return V(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
static inline float aabb_dist(v3 p, v3 lo, v3 hi) {
    v3 q = vmax(vmax(sub(lo, p), sub(p, hi)), V(0, 0, 0));
    return len(q);
}
static inline float aabb_dist2(v3 p, v3 lo, v3 hi) {
    v3 q = vmax(vmax(sub(lo, p), sub(p, hi)), V(0, 0, 0));
    return dot(q, q);
}

#if HOST
static void add_cluster(v3 c, float R) {
    if (nclu >= MAXCL) return;
    R *= G.cscale;
    Cluster *C = &clu[nclu];
    C->c = c, C->b0 = nblo;
    int nb = (int)(R * R * 600) + 6;
    float ext = 0, tsum = 0;
    for (int i = 0; i < nb && nblo < MAXBL; i++) {
        v3 d = trv();
        d.y = d.y * 0.8f + 0.15f;
        d = norm(d);
        Blossom *B = &blo[nblo++];
        B->c = add(c, mul(d, R * trr(0.55f, 1.0f)));
        B->n = norm(add(d, mul(trv(), 0.45f)));
        v3 h = fabsf(B->n.y) < 0.9f ? V(0, 1, 0) : V(1, 0, 0);
        B->t1 = norm(cross(h, B->n));
        B->t2 = cross(B->n, B->t1);
        B->s = trr(0.042f, 0.058f);
        B->rot = tr();
        B->tint = G.tint0 + G.tintR * tr();
        tsum += B->tint;
        ext = fmaxf(ext, len(sub(B->c, c)) + B->s * 1.15f + 0.006f);
    }
    C->R = ext, C->b1 = nblo, C->tint = tsum / fmaxf(C->b1 - C->b0, 1);
    nclu++;
}

static int add_seg(v3 a, v3 b, float ra, float rb) {
    Seg *S = &seg[nseg];
    S->a = a, S->b = b, S->ra = ra, S->rb = rb, S->c0 = S->c1 = nclu, S->skip = nseg + 1;
    return nseg++;
}

static inline int in_corridor(v3 b) { return b.y < 3.7f && fabsf(b.x - path_x(b.z)) < 2.6f; }

static void grow(v3 a, v3 dir, float L, float r, int depth) {
    if (nseg + 2 > MAXSEG) return;
    const int MAXD = 4;
    v3 bend = norm(add(dir, mul(trv(), 0.32f)));
    if (depth >= 2) bend.y -= G.droop * (depth - 1), bend = norm(bend);
    v3 mid = add(a, mul(dir, L * 0.5f)), b = add(mid, mul(bend, L * 0.5f));
    if (G.prune && depth > 0 && (in_corridor(b) || in_corridor(mid))) {
        float away = a.x > path_x(a.z) ? 1.0f : -1.0f;
        dir.x = away * fabsf(dir.x) + away * 0.25f, dir = norm(dir);
        bend.x = away * fabsf(bend.x) + away * 0.25f, bend = norm(bend);
        mid = add(a, mul(dir, L * 0.5f)), b = add(mid, mul(bend, L * 0.5f));
        if (in_corridor(b) || in_corridor(mid)) return;
    }
    if (G.prune && depth > 0 && b.y < 0.45f) return;
    float re = r * 0.68f;
    int s0 = add_seg(a, mid, r, r * 0.84f);
    int s1 = add_seg(mid, b, r * 0.84f, re);
    seg[s1].c0 = nclu;
    if (depth >= G.midFrom) add_cluster(add(mid, add(mul(bend, L * 0.3f), mul(trv(), 0.05f))), trr(0.13f, 0.19f));
    if (depth == MAXD) {
        add_cluster(add(b, mul(bend, 0.06f)), trr(0.17f, 0.24f));
        if (tr() < 0.6f) add_cluster(add(b, add(mul(trv(), 0.18f), V(0, -0.06f, 0))), trr(0.13f, 0.18f));
    }
    seg[s1].c1 = nclu;
    if (depth < MAXD) {
        int nc = depth == 0 ? 3 : tr() < G.p3 ? 3 : 2;
        float az0 = trr(0, 6.28f);
        for (int i = 0; i < nc; i++) {
            float az = az0 + 6.28f * i / nc + trr(-0.4f, 0.4f);
            v3 side = V(cosf(az), 0, sinf(az));
            v3 d = norm(add(mul(bend, 1.0f), mul(side, trr(G.spread0, G.spread1))));
            d = norm(add(d, V(G.reach.x, depth == 0 ? 0.15f : 0, G.reach.z)));
            if (depth >= 1 && G.weep > 0) d = norm(add(d, V(0, -G.weep * depth, 0)));
            grow(b, d, L * trr(G.len0, G.len1), re * (nc == 2 ? 0.88f : 0.78f), depth + 1);
        }
    }
    seg[s0].skip = seg[s1].skip = nseg;
}

static const struct { float z, off, size, tint; int weep; uint32_t seed; } TREES[] = {
    {  0.55f, -3.6f, 1.00f,  0.0f, 0, 0x5a4b3c2du },
    { -2.4f,   4.6f, 0.80f,  0.45f, 0, 0x9e3779b9u },
    { -7.3f,  -4.3f, 1.05f,  0.95f, 1, 0x7f4a7c15u },
    { -9.6f,  -6.9f, 0.62f,  0.25f, 0, 0x2545f491u },
    {-11.9f,   4.2f, 1.18f, -0.25f, 0, 0x6c8e9cf5u },
    {-15.2f,   6.2f, 0.70f,  0.40f, 0, 0x3c6ef372u },
    {-17.8f,  -4.4f, 1.10f,  0.30f, 0, 0xa54ff53au },
    {-21.6f,   4.5f, 1.00f,  0.85f, 1, 0x510e527fu },
    {-24.9f,  -5.4f, 0.88f,  0.10f, 0, 0x1f83d9abu },
    {-28.7f,   4.0f, 0.95f,  0.55f, 0, 0x5be0cd19u },
    {-31.2f,  -4.0f, 1.00f,  0.30f, 0, 0xcbbb9d5du },
};

static void tree_finish(Tree *R) {
    for (int i = R->s1 - 1; i >= R->s0; i--) {
        Seg *S = &seg[i];
        float r = fmaxf(S->ra, S->rb);
        v3 lo = sub(vmin(S->a, S->b), V(r, r, r)), hi = add(vmax(S->a, S->b), V(r, r, r));
        for (int c = S->c0; c < S->c1; c++) {
            v3 e = V(clu[c].R, clu[c].R, clu[c].R);
            lo = vmin(lo, sub(clu[c].c, e)), hi = vmax(hi, add(clu[c].c, e));
        }
        for (int j = i + 1; j < S->skip; j++) lo = vmin(lo, seg[j].lo), hi = vmax(hi, seg[j].hi);
        S->lo = lo, S->hi = hi;
    }
    v3 m = V(0.1f, 0.1f, 0.1f);
    R->rlo = sub(vmin(sub(R->r1c, R->r1r), sub(R->r2c, R->r2r)), m);
    R->rhi = add(vmax(add(R->r1c, R->r1r), add(R->r2c, R->r2r)), m);
    R->lo = vmin(R->rlo, seg[R->s0].lo), R->hi = vmax(R->rhi, seg[R->s0].hi);
}

static void tree_build(void) {
    nseg = nclu = nblo = ntree = 0;
    for (int t = 0; t < (int)(sizeof TREES / sizeof TREES[0]) && ntree < MAXTREE; t++) {
        Tree *R = &tree[ntree];
        float sz = TREES[t].size, side = TREES[t].off < 0 ? 1.0f : -1.0f;
        float bz = TREES[t].z, bx = path_x(bz) + TREES[t].off;
        trs = TREES[t].seed;
        v3 base, dir;
        float L0, r0;
        if (t == 0) {
            G = (TreeGen){0.12f, 0, 0.55f, 0.95f, 0.66f, 0.80f, 0.35f, 1, 0, 1, {0.22f, 0, 0.05f}, 3, 0};
            R->r1c = V(bx, -0.05f, bz), R->r1r = V(1.02f, 0.44f, 0.82f);
            R->r2c = V(bx + 0.78f, -0.08f, bz + 0.62f), R->r2r = V(0.40f, 0.26f, 0.34f);
            base = V(bx - 0.1f, 0.05f, bz - 0.05f), dir = norm(V(0.30f, 1, 0.12f)), L0 = 1.4f, r0 = 0.13f;
        } else {
            int weep = TREES[t].weep;
            G = (TreeGen){weep ? 0.30f : trr(0.06f, 0.18f), weep ? 0.32f : 0, trr(0.45f, 0.65f), trr(0.8f, 1.05f),
                          weep ? 0.72f : trr(0.62f, 0.70f), weep ? 0.90f : trr(0.76f, 0.84f), trr(0.2f, 0.5f),
                          0.85f + 0.15f * sz, TREES[t].tint, 0.55f,
                          {side * trr(0.12f, 0.24f), 0, trr(-0.08f, 0.08f)}, weep ? 2 : 3, 1};
            float rs = sz * trr(0.85f, 1.1f);
            R->r1c = V(bx, -0.05f, bz);
            R->r1r = V(1.02f * rs * trr(0.85f, 1.15f), 0.44f * (0.7f + 0.3f * sz) * trr(0.85f, 1.1f), 0.82f * rs * trr(0.85f, 1.15f));
            float a = trr(0, 6.28f), k = trr(0.7f, 1.3f);
            R->r2c = add(R->r1c, V(cosf(a) * R->r1r.x * 0.8f, -0.03f, sinf(a) * R->r1r.z * 0.8f));
            R->r2r = V(0.40f * k, 0.26f * k, 0.34f * k);
            base = V(bx + trr(-0.15f, 0.15f), 0.05f, bz + trr(-0.15f, 0.15f));
            dir = norm(V(side * trr(0.1f, 0.35f), 1, trr(-0.2f, 0.2f)));
            L0 = (weep ? 1.75f : 1.4f) * sz * trr(0.9f, 1.1f), r0 = 0.13f * sz * trr(0.85f, 1.15f);
        }
        R->s0 = nseg, R->b0 = nblo, R->shed = R->heads = 0;
        grow(base, dir, L0, r0, 0);
        R->s1 = nseg, R->b1 = nblo;
        if (R->s1 == R->s0 || R->b1 == R->b0) continue;
        tree_finish(R);
        ntree++;
    }
}
#endif

static inline float sd_limb(v3 p, const Seg *S) {
    v3 ba = sub(S->b, S->a), pa = sub(p, S->a);
    float h = clampf(dot(pa, ba) / dot(ba, ba), 0, 1);
    return len(sub(pa, mul(ba, h))) - mixf(S->ra, S->rb, h);
}

static inline float petal_outline(float u, float v, float rot, float *px) {
    float a = atan2f(v, u) * (5 / 6.2831853f) + rot;
    float x = a - floorf(a) - 0.5f;
    if (px) *px = x;
    float c = cosf(3.14159f * x);
    return 0.30f + 0.70f * sqrtf(fmaxf(c, 0)) - 0.17f * expf(-x * x * 260);
}

static inline float sd_blossom(v3 p, const Blossom *B, int lod) {
    v3 d = sub(p, B->c);
    float u = dot(d, B->t1), v = dot(d, B->t2), w = dot(d, B->n);
    float rho = sqrtf(u * u + v * v);
    float R = B->s * (lod ? 0.82f : petal_outline(u, v, B->rot, 0));
    float w0 = 0.42f * rho * rho / B->s;
    return fmaxf((rho - R) * 0.55f, fabsf(w - w0) - 0.0045f) * 0.75f;
}

static inline float ellip(v3 p, v3 c, v3 r) {
    v3 q = sub(p, c);
    float k0 = len(V(q.x / r.x, q.y / r.y, q.z / r.z)), k1 = len(V(q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)));
    return k0 * (k0 - 1) / k1;
}
static float rock_sdf(v3 p, const Tree *R) {
    float d = ellip(p, R->r1c, R->r1r), d2 = ellip(p, R->r2c, R->r2r);
    float h = clampf(0.5f + 0.5f * (d2 - d) / 0.18f, 0, 1);
    d = mixf(d2, d, h) - 0.18f * h * (1 - h);
    d += 0.045f * sinf(p.x * 4.1f + 1.3f) * sinf(p.z * 3.3f) * sinf(p.y * 5.0f + 2.0f) +
         0.018f * sinf(p.x * 11.0f + p.z * 7.0f) * sinf(p.y * 9.0f - p.z * 6.0f);
    return d * 0.8f;
}
#if HOST
static int in_rock(v3 p) {
    for (int t = 0; t < ntree; t++)
        if (aabb_dist(p, tree[t].rlo, tree[t].rhi) <= 0 && rock_sdf(p, &tree[t]) < 0) return 1;
    return 0;
}
#endif

static inline float sd_canopy(v3 p, const Cluster *C) {
    v3 q = sub(p, C->c);
    float bump = sinf(p.x * 17 + C->c.z * 9) * sinf(p.y * 15 + C->c.x * 7) * sinf(p.z * 16 + C->c.y * 5);
    return (len(q) - C->R * (0.74f + 0.1f * bump)) * 0.7f;
}

static float tree_map(SCN_ v3 p, float cut, int *m) {
    v3 de = sub(p, ro);
    int lod = dot(de, de) > 2.2f * 2.2f;
    float best = 1e9f;
    int bm = M_NONE;
    for (int t = 0; t < ntree; t++) {
        const Tree *R = &tree[t];
        float th = fminf(best, cut), q2 = aabb_dist2(p, R->lo, R->hi);
        if (q2 >= th * th) continue;
        if (q2 > 0.3f * 0.3f) { best = sqrtf(q2), bm = M_NONE; continue; }
        float rb = aabb_dist(p, R->rlo, R->rhi);
        if (rb < fminf(best, cut)) {
            if (rb > 0.3f) best = rb, bm = M_NONE;
            else {
                float e = rock_sdf(p, R);
                if (e < best) best = e, bm = M_ROCK;
            }
        }
        float tb = aabb_dist(p, seg[R->s0].lo, seg[R->s0].hi);
        if (tb >= fminf(best, cut)) continue;
        if (tb > 0.25f) { best = tb, bm = M_NONE; continue; }
        for (int i = R->s0; i < R->s1;) {
            const Seg *S = &seg[i];
            float th = fminf(best, cut);
            if (aabb_dist(p, S->lo, S->hi) >= th) { i = S->skip; continue; }
            float e = sd_limb(p, S);
            if (e < best) best = e, bm = M_BARK;
            for (int c = S->c0; c < S->c1; c++) {
                const Cluster *C = &clu[c];
                v3 dc = sub(p, C->c);
                float ec = len(dc) - C->R;
                if (ec >= fminf(best, cut)) continue;
                if (ec > 0.06f) { best = ec, bm = M_NONE; continue; }
                v3 ec2 = sub(C->c, ro);
                if (coarse || dot(ec2, ec2) > CANOPY_FAR * CANOPY_FAR) {
                    e = sd_canopy(p, C);
                    if (e < best) best = e, bm = M_CANOPY;
                    continue;
                }
                for (int k = C->b0; k < C->b1; k++) {
                    const Blossom *B = &blo[k];
                    float eb = len(sub(p, B->c)) - B->s * 1.15f - 0.006f;
                    if (eb >= fminf(best, cut)) continue;
                    if (eb > 0.012f) { best = eb, bm = M_NONE; continue; }
                    e = fmaxf(sd_blossom(p, B, lod), eb);
                    if (e < best) best = e, bm = M_PETAL;
                }
            }
            i++;
        }
    }
    *m = bm;
    return best;
}

static const Blossom *nearest_blossom(SCN_ v3 p, float *ao) {
    const Blossom *nb = &blo[0];
    float bd = 1e9f;
    *ao = 1;
    for (int i = 0; i < nseg;) {
        if (aabb_dist(p, seg[i].lo, seg[i].hi) > 0.02f) { i = seg[i].skip; continue; }
        for (int c = seg[i].c0; c < seg[i].c1; c++) {
        if (len(sub(p, clu[c].c)) > clu[c].R + 0.02f) continue;
        for (int k = clu[c].b0; k < clu[c].b1; k++) {
            float e = fabsf(sd_blossom(p, &blo[k], 0));
            if (e < bd) bd = e, nb = &blo[k], *ao = 0.45f + 0.55f * smooth(0.2f, 0.85f, len(sub(blo[k].c, clu[c].c)) / clu[c].R);
        }
        }
        i++;
    }
    return nb;
}

static const Cluster *nearest_cluster(SCN_ v3 p) {
    const Cluster *nc = &clu[0];
    float bd = 1e9f;
    for (int i = 0; i < nseg;) {
        if (aabb_dist(p, seg[i].lo, seg[i].hi) > 0.05f) { i = seg[i].skip; continue; }
        for (int c = seg[i].c0; c < seg[i].c1; c++) {
            float e = fabsf(sd_canopy(p, &clu[c]));
            if (e < bd) bd = e, nc = &clu[c];
        }
        i++;
    }
    return nc;
}

static float map(SCN_ v3 p, int *m) {
    int mm;
    float d = gates_map(SC_ p, &mm);
    if (showTree) {
        int tm;
        float e = tree_map(SC_ p, d, &tm);
        if (e < d) { d = e; mm = tm; }
    }
    for (int i = 0; i < nlant; i++) {
        v3 lc = sub(p, lantern_center(&lant[i]));
        float b2 = dot(lc, lc);
        if (b2 >= (d + 0.32f) * (d + 0.32f)) continue;
        float b = sqrtf(b2) - 0.32f;
        if (b > 0.15f) { if (b < d) { d = b; mm = M_NONE; } continue; }
        int lm;
        float e = lantern_sdf(lantern_local(&lant[i], p), flame_pos(SC_ &lant[i]), &lm);
        if (e < d) { d = e; mm = lm; }
    }
    *m = mm;
    return d;
}

static float march(SCN_ v3 o, v3 rd, float tmax, int *m, int maxSteps) {
    float t = 0.01f;
    for (int i = 0; i < maxSteps; i++) {
        int mm;
        float d = map(SC_ add(o, mul(rd, t)), &mm);
        if (d < 0.0012f + 0.0009f * t) {
            if (mm == M_NONE) { t += 0.02f; continue; }
            *m = mm;
            return t;
        }
        t += d;
        if (t > tmax) break;
    }
    *m = M_NONE;
    return -1;
}

static v3 normal(SCN_ v3 p) {
    const float h = 0.0015f;
    int m;
    v3 k1 = V(1, -1, -1), k2 = V(-1, -1, 1), k3 = V(-1, 1, -1), k4 = V(1, 1, 1);
    v3 n = add(add(mul(k1, map(SC_ add(p, mul(k1, h)), &m)), mul(k2, map(SC_ add(p, mul(k2, h)), &m))),
               add(mul(k3, map(SC_ add(p, mul(k3, h)), &m)), mul(k4, map(SC_ add(p, mul(k4, h)), &m))));
    return norm(n);
}

static float softshadow(SCN_ v3 o, v3 rd, int steps) {
    float res = 1, t = 0.03f;
    for (int i = 0; i < steps; i++) {
        int m;
        float h = map(SC_ add(o, mul(rd, t)), &m);
        if (m >= M_PAPER) h = fmaxf(h, 0.05f);
        res = fminf(res, 10 * h / t);
        t += clampf(h, 0.015f, 0.45f);
        if (res < 0.002f || t > 14) break;
    }
    return clampf(res, 0, 1);
}

static float ambocc(SCN_ v3 p, v3 n) {
    float o = 0, s = 1;
    for (int i = 1; i <= 5; i++) {
        float h = 0.03f + 0.07f * i;
        int m;
        o += (h - map(SC_ add(p, mul(n, h)), &m)) * s;
        s *= 0.75f;
    }
    return clampf(1 - 2.2f * o, 0, 1);
}

#define FUJI_AZ (-2.60f)

static inline float vhash(int x, int y) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float)(h ^ (h >> 16)) * (1.0f / 4294967296.0f);
}
static float vnoise(float x, float y) {
    float fx = floorf(x), fy = floorf(y);
    int ix = (int)fx, iy = (int)fy;
    float u = x - fx, v = y - fy;
    u = u * u * (3 - 2 * u), v = v * v * (3 - 2 * v);
    return mixf(mixf(vhash(ix, iy), vhash(ix + 1, iy), u), mixf(vhash(ix, iy + 1), vhash(ix + 1, iy + 1), u), v);
}
static float fbm(float x, float y, int oct) {
    float s = 0, a = 0.5f;
    for (int i = 0; i < oct; i++) { s += a * vnoise(x, y); x = x * 2.03f + 1.7f; y = y * 2.01f - 0.9f; a *= 0.5f; }
    return s;
}

static inline float wrapf(float a) { while (a > 3.14159f) a -= 6.28318f; while (a < -3.14159f) a += 6.28318f; return a; }

enum { C_SKY, C_WATER, C_OBJ, C_GLOW, C_MOON, C_MOUNT, C_BLOOM, NCLS };

static v3 sky(SCN_ v3 rd, int *cls) {
    float y = rd.y;
    v3 c = vmix(P.skyHor, P.skyTop, powf(clampf(y, 0, 1), 0.42f));
    c = add(c, mul(P.mist, expf(-fabsf(y) * 22) * 0.8f));
    *cls = C_SKY;
    float md = dot(rd, L);

    if (P.day > 0) {
        float g = fmaxf(md, 0);
        c = add(c, mul(P.moon, (powf(g, 5) * 0.10f + powf(g, 60) * 0.45f) * P.day));
    }
    float cov = 0;
    if (P.cloud > 0 && y > 0.004f) {
        float k = 1.0f / (y + 0.06f);
        float u = rd.x * k * 0.8f + T * 0.010f, v = rd.z * k * 0.8f + T * 0.004f;
        float n = fbm(u, v, 5);
        cov = smooth(0.62f - 0.22f * P.cloud, 0.88f - 0.12f * P.cloud, n) * smooth(0.0f, 0.12f, y);
        if (cov > 0.002f) {
            float n2 = fbm(u + L.x * 0.22f, v + L.z * 0.22f, 5);
            float lit = clampf(0.6f + (n - n2) * 5.0f, 0, 1);
            v3 shadeC = add(mul(P.skyHor, 0.62f), mul(P.skyTop, 0.3f));
            v3 cc = vmix(shadeC, mul(P.moon, 1.05f), lit);
            cc = add(cc, mul(P.moon, powf(fmaxf(md, 0), 12) * (1 - cov) * 1.6f));
            cc = vmix(cc, P.skyHor, 1 - smooth(0.0f, 0.3f, y));
            c = vmix(c, cc, cov * 0.96f);
        }
    }

    float az = atan2f(rd.x, rd.z);
    float hf = 0.032f + 0.014f * sinf(az * 5 + 1) + 0.008f * sinf(az * 11 + 2) + 0.004f * sinf(az * 23 + 0.5f);
    float df = fabsf(wrapf(az - FUJI_AZ));
    float hj = 0.125f * powf(fmaxf(0, 1 - df / 0.48f), 1.6f);
    hj = fminf(hj, 0.118f + 0.002f * sinf(az * 140));
    float hn = 0.012f + 0.010f * sinf(az * 7 + 4) + 0.006f * sinf(az * 17 + 1) + 0.003f * sinf(az * 41);
    if (y > -0.02f && y < fmaxf(hf, hj)) {
        float lit = 0.5f + 0.5f * clampf(-wrapf(az - atan2f(L.x, L.z)) * 3.0f, -1, 1);
        v3 mc = vmix(P.mount, P.skyHor, 0.35f * expf(-(fmaxf(hf, hj) - y) * 40));
        if (hj > hf && y > hj * 0.66f + 0.008f * sinf(az * 90) + 0.006f * sinf(az * 37)) {
            mc = vmix(mul(P.snow, 0.25f), P.snow, lit);
            mc = mul(mc, 0.35f + 0.65f * smooth(-0.2f, 0.6f, md));
        }
        c = mc;
        *cls = C_MOUNT;
    }
    if (y > -0.02f && y < hn) { c = mul(P.mount, 0.45f); *cls = C_MOUNT; }

    float cs = cosf(P.moonSize);
    if (md > cs && *cls == C_SKY) {
        v3 up = fabsf(L.y) < 0.99f ? V(0, 1, 0) : V(1, 0, 0);
        v3 mu = norm(cross(L, up)), mv = cross(mu, L);
        float u = dot(rd, mu) / sinf(P.moonSize), v = dot(rd, mv) / sinf(P.moonSize);
        float r2 = u * u + v * v;
        float limb = sqrtf(fmaxf(0, 1 - r2));
        float mare = 0.72f + 0.12f * sinf(u * 7 + 1) * sinf(v * 6 - 0.5f) + 0.1f * sinf(u * 13 + v * 9)
                   + 0.08f * sinf(u * 23 - v * 17);
        c = mul(P.moon, (0.45f + 0.55f * limb) * mare * 1.5f);
        if (P.day > 0) c = vmix(mul(P.moon, 28 * (0.75f + 0.25f * limb)), c, cov * 0.85f);
        *cls = C_MOON;
    }
    if (*cls != C_MOUNT) {
        float g = fmaxf(md, 0);
        c = add(c, mul(P.moon, powf(g, 900) * 0.35f + powf(g, 120) * 0.05f + powf(g, 10) * 0.012f));
    }
    return c;
}

static float water_h(SCN_ float x, float z, float atten) {
    float h = (0.0045f * sinf(x * 1.7f + T * 1.1f) + 0.0035f * sinf(z * 2.3f - T * 0.9f + x * 0.6f)
             + 0.0018f * sinf((x - z) * 5.1f + T * 2.0f)) * atten
             + 0.0009f * sinf((x * 0.8f + z) * 11.0f - T * 3.1f) * atten * atten;
    for (int i = 0; i < NGATE * 2; i++) {
        float dx = x - pillar[i][0], dz = z - pillar[i][1];
        if (dx * dx + dz * dz > 16) continue;
        float r = sqrtf(dx * dx + dz * dz);
        h += 0.006f * sinf(r * 11 - T * 2.6f) * expf(-r * 1.3f) * smooth(0.18f, 0.3f, r);
    }
    for (int i = 0; i < nlant; i++) {
        float r = hypotf(x - lant[i].x, z - lant[i].z);
        if (r < 3) h += 0.0035f * sinf(r * 14 - T * 3 + lant[i].ph) * expf(-r * 2.2f) * smooth(0.12f, 0.22f, r);
    }
    for (int i = 0; i < nrip; i++) {
        float age = T - rip[i].t0;
        float r = hypotf(x - rip[i].x, z - rip[i].z);
        float f = r - age * 1.15f;
        if (f > -2.5f && f < 0.6f)
            h += rip[i].amp * 0.03f * expf(-age * 0.75f) * expf(-f * f * 4) * sinf(f * 15);
    }
    return h;
}

static v3 lantern_glow(SCN_ v3 o, v3 rd, float tHit) {
    v3 g = V(0, 0, 0);
    for (int i = 0; i < nlant; i++) {
        v3 c = lantern_center(&lant[i]);
        v3 v = sub(c, o);
        float tc = dot(v, rd);
        if (tc < 0 || tc > tHit + 0.35f) continue;
        v3 off = sub(v, mul(rd, tc));
        float d2 = dot(off, off);
        g = add(g, mul(P.lantern, lantern_power(SC_ &lant[i]) * (1 - 0.85f * P.day) * 0.0045f / (d2 + 0.0065f)));
    }
    return g;
}

static v3 lantern_light(SCN_ v3 p, v3 n) {
    v3 acc = V(0, 0, 0);
    for (int i = 0; i < nlant; i++) {
        v3 lp = sub(lantern_center(&lant[i]), p);
        float d2 = dot(lp, lp);
        if (d2 > 30) continue;
        float d = sqrtf(d2);
        float diff = fmaxf(dot(n, mul(lp, 1 / d)), 0);
        acc = add(acc, mul(P.lantern, lantern_power(SC_ &lant[i]) * diff * 0.45f / (1 + d2 * 2.5f)));
    }
    return acc;
}

// 光 · 心 · 火
CONST_ float INK[3][8][4] = {
    {{0, .80f, 0, .30f}, {-.45f, .70f, -.28f, .42f}, {.45f, .70f, .28f, .42f}, {-.70f, .18f, .70f, .18f},
     {-.22f, .18f, -.55f, -.75f}, {.22f, .18f, .22f, -.62f}, {.22f, -.62f, .68f, -.66f}, {0}},
    {{-.68f, .05f, -.55f, -.30f}, {-.32f, .30f, -.28f, -.62f}, {-.28f, -.62f, .45f, -.62f}, {.45f, -.62f, .55f, -.35f},
     {-.02f, .55f, .10f, .25f}, {.42f, .45f, .62f, .05f}, {0}, {0}},
    {{-.55f, .45f, -.38f, .12f}, {.55f, .45f, .38f, .12f}, {0, .82f, 0, -.05f}, {0, -.05f, -.6f, -.78f},
     {0, -.05f, .62f, -.78f}, {0}, {0}, {0}},
};

static v3 shade_obj(SCN_ v3 p, v3 rd, int m, float t, int cheap) {
    v3 n = normal(SC_ p);
    v3 alb;
    float spec = 0.3f, shin = 40, petalAO = 1;
    if (m == M_RED) {
        alb = V(0.62f, 0.075f, 0.03f);
        float grain = 0.92f + 0.08f * sinf(p.y * 38 + sinf(p.x * 7 + p.z * 5) * 2.5f);
        alb = mul(alb, grain * (0.55f + 0.45f * smooth(-0.2f, 0.9f, p.y)));
        spec = 0.35f, shin = 45;
    } else if (m == M_BLACK) {
        alb = V(0.022f, 0.018f, 0.02f);
        spec = 0.7f, shin = 90;
    } else if (m == M_PLAQUE) {
        v3 g = nearest_gate_local(SC_ p);
        float lx = fabsf(g.x), ly = fabsf(g.y - 2.52f);
        int border = lx > 0.135f || ly > 0.16f;
        float gy = p.y - 2.52f;
        int glyph = !border && lx < 0.07f && fabsf(fabsf(gy) - 0.075f) < 0.055f &&
                    (fabsf(g.x) < 0.012f || fabsf(fabsf(gy) - 0.075f) < 0.01f ||
                     fabsf(fabsf(gy) - 0.075f) > 0.045f || fabsf(lx - 0.055f) < 0.01f);
        alb = (border || glyph) ? V(0.75f, 0.52f, 0.16f) : V(0.02f, 0.015f, 0.018f);
        spec = (border || glyph) ? 0.9f : 0.6f, shin = (border || glyph) ? 25 : 80;
    } else if (m == M_WOOD) {
        alb = V(0.10f, 0.055f, 0.03f);
    } else if (m == M_BARK) {
        float band = smooth(0.72f, 0.95f, sinf(p.y * 64 + sinf(p.x * 11 + p.z * 9) * 2.2f));
        alb = mul(V(0.085f, 0.052f, 0.045f), 0.85f + 0.15f * sinf(p.x * 31 + p.z * 27) + 0.6f * band);
        spec = 0.12f, shin = 18;
    } else if (m == M_ROCK) {
        float nz = 0.75f + 0.25f * sinf(p.x * 9 + sinf(p.z * 7) * 2) * sinf(p.z * 8 + p.y * 6);
        alb = mul(V(0.10f, 0.095f, 0.09f), nz);
        alb = vmix(alb, V(0.04f, 0.075f, 0.028f), smooth(0.45f, 0.8f, n.y) * smooth(0.05f, 0.2f, p.y));
        alb = mul(alb, 0.55f + 0.45f * smooth(-0.05f, 0.12f, p.y));
        spec = 0.15f, shin = 12;
    } else if (m == M_PETAL) {
        const Blossom *B = nearest_blossom(SC_ p, &petalAO);
        v3 dd = sub(p, B->c);
        float u = dot(dd, B->t1), v = dot(dd, B->t2), px;
        float rr = sqrtf(u * u + v * v) / B->s;
        petal_outline(u, v, B->rot, &px);
        v3 tip = vmix(V(1.0f, 0.86f, 0.90f), V(1.0f, 0.72f, 0.82f), B->tint);
        alb = vmix(V(0.86f, 0.28f, 0.45f), tip, smooth(0.12f, 0.55f, rr));
        alb = mul(alb, 0.93f + 0.07f * sinf(px * 40 + rr * 25));
        float ang = (px + 0.5f) * 3.14159f * 4;
        float anther = (1 - smooth(0.03f, 0.07f, fabsf(rr - 0.34f))) * smooth(0.3f, 0.9f, cosf(ang));
        alb = vmix(alb, V(0.95f, 0.78f, 0.30f), anther * 0.85f);
        alb = mul(alb, 0.6f);
        spec = 0.1f, shin = 10;
    } else if (m == M_CANOPY) {
        const Cluster *C = nearest_cluster(SC_ p);
        v3 tip = vmix(V(1.0f, 0.86f, 0.90f), V(1.0f, 0.72f, 0.82f), C->tint);
        float mot = 0.5f + 0.5f * sinf(p.x * 31 + sinf(p.y * 23) * 2) * sinf(p.z * 29 + p.y * 17);
        alb = mul(vmix(V(0.86f, 0.28f, 0.45f), tip, 0.72f + 0.16f * mot), 0.6f);
        petalAO = 0.45f + 0.55f * smooth(0.55f, 0.9f, len(sub(p, C->c)) / C->R);
        spec = 0.1f, shin = 10;
    } else {
        const Lantern *l = &lant[0];
        float bd = 1e9;
        for (int i = 0; i < nlant; i++) {
            float dd = len(sub(p, lantern_center(&lant[i])));
            if (dd < bd) { bd = dd; l = &lant[i]; }
        }
        float pw = lantern_power(SC_ l);
        v3 q = lantern_local(l, p), fl = flame_pos(SC_ l);
        if (m == M_FLAME) {
            float tip = smooth(0.105f, 0.155f, q.y);
            return mul(vmix(V(1, 0.95f, 0.85f), mul(P.lantern, 0.8f), tip), pw * 7.0f);
        }
        if (m == M_WAX) {
            float k = smooth(0.03f, 0.104f, q.y);
            return add(mul(V(0.95f, 0.85f, 0.65f), pw * (0.5f + 1.6f * k)), mul(P.lantern, 0.2f * pw));
        }
        v3 nl = V(dot(n, l->ux), dot(n, l->uy), dot(n, l->uz));
        int xface = fabsf(q.x) > fabsf(q.z);
        v3 fn = xface ? V(q.x > 0 ? 1 : -1, 0, 0) : V(0, 0, q.z > 0 ? 1 : -1);
        int inner = dot(nl, fn) < 0;
        v3 tf = sub(fl, q);
        float d2 = dot(tf, tf);
        float cosang = fabsf(dot(mul(tf, 1 / sqrtf(d2)), fn));
        float E = 0.16f + 0.028f * cosang / (d2 + 0.004f);
        float u = (xface ? q.z * (q.x > 0 ? -1 : 1) : q.x * (q.z > 0 ? 1 : -1)) / 0.106f;
        float v = (q.y - 0.19f) / 0.15f;
        float rib = 1 - 0.4f * (1 - smooth(0.02f, 0.06f, fabsf(v - 0.33f))) - 0.4f * (1 - smooth(0.02f, 0.06f, fabsf(v + 0.33f)));
        rib *= 1 - 0.3f * (1 - smooth(0.82f, 0.93f, 1 - fabsf(v)));
        float fib = 0.9f + 0.06f * sinf(u * 41 + sinf(v * 23) * 3) + 0.04f * sinf(v * 67 + u * 13);
        float ink = 0;
        if (!xface) {
            float bu = u * (q.z > 0 ? 1 : -1);
            for (int s = 0; s < 8; s++) {
                float g0 = INK[l->glyph][s][0], g1 = INK[l->glyph][s][1], g2 = INK[l->glyph][s][2], g3 = INK[l->glyph][s][3];
                if (g0 == 0 && g1 == 0 && g2 == 0 && g3 == 0) break;
                float ax = g2 - g0, ay = g3 - g1;
                float h = clampf(((bu - g0) * ax + (v - g1) * ay) / (ax * ax + ay * ay), 0, 1);
                float dx = bu - g0 - ax * h, dy = v - g1 - ay * h;
                float w = 0.075f * (1.15f - 0.5f * h);
                ink = fmaxf(ink, 1 - smooth(w * 0.6f, w, sqrtf(dx * dx + dy * dy)));
            }
        }
        E *= rib * fib * (1 - 0.88f * ink) * pw * (inner ? 1.5f : 1.0f);
        v3 col = lantern_emit(SC_ E * 1.15f);
        if (!inner) {
            v3 washi = V(0.8f, 0.76f, 0.68f);
            col = add(col, mul(mulv(washi, P.key), (0.05f + 0.3f * P.day * P.keyI) * fmaxf(dot(n, L), 0) * (1 - ink)));
            col = add(col, mul(mulv(washi, P.amb), 1.2f * P.day * (1 - 0.8f * ink)));
        }
        return col;
    }

    int bloom = m == M_PETAL || m == M_CANOPY;
    float ao = cheap || bloom ? 0.8f : ambocc(SC_ p, n);
    float ndl = dot(n, L);
    v3 col;
    float sh;
    if (bloom) {
        ao = petalAO;
        float w = (fabsf(ndl) + 0.35f) / 1.35f;
        sh = cheap ? 0.7f : softshadow(SC_ add(p, mul(n, ndl > 0 ? 0.004f : -0.004f)), L, 14);
        sh = 0.35f + 0.65f * sh;
        col = mul(mulv(alb, P.key), w * sh * P.keyI * 0.5f);
        col = add(col, mul(mulv(alb, add(mul(P.key, 0.10f), mul(P.amb, 2.0f))), ao));
        sh *= 0.3f;
    } else {
        coarse += m != M_BARK;
        sh = ndl > 0 ? softshadow(SC_ add(p, mul(n, 0.004f)), L, cheap ? 18 : 40) : 0;
        coarse -= m != M_BARK;
        col = mul(mulv(alb, P.key), fmaxf(ndl, 0) * sh * P.keyI);
    }

    v3 h = norm(sub(L, rd));
    float fres = 0.04f + 0.96f * powf(1 - fmaxf(dot(n, mul(rd, -1)), 0), 5);
    col = add(col, mul(P.key, spec * powf(fmaxf(dot(n, h), 0), shin) * sh * P.keyI * (0.4f + fres)));

    v3 fd = norm(P.fillDir);
    col = add(col, mul(mulv(alb, P.fill), (0.5f + 0.5f * dot(n, fd)) * 0.6f * ao));

    col = add(col, mul(mulv(alb, P.amb), (0.6f + 0.4f * n.y) * ao * 2.0f));
    col = add(col, mul(mulv(alb, mul(P.key, 0.06f)), fmaxf(-n.y, 0) * ao));

    float rim = powf(1 - fmaxf(dot(n, mul(rd, -1)), 0), 3) * smooth(-0.2f, 0.8f, dot(rd, L));
    col = add(col, mul(P.key, rim * 0.55f * ao));

    v3 ll = lantern_light(SC_ p, n);
    col = add(col, mulv(ll, add(alb, V(0.08f, 0.08f, 0.08f))));
    col = add(col, mul(ll, spec * 0.5f * powf(fmaxf(dot(reflect(rd, n), norm(sub(V(0, 0.3f, 0), p))), 0), 8)));

    float fog = 1 - expf(-t * 0.028f);
    return vmix(col, P.skyHor, fog * 0.8f);
}

static v3 shade_water(SCN_ v3 o, v3 rd, float t, v3 *outN) {
    v3 p = add(o, mul(rd, t));
    float atten = 1.0f / (1.0f + t * 0.06f);
    float e = 0.012f + t * 0.002f;
    float hx = water_h(SC_ p.x + e, p.z, atten) - water_h(SC_ p.x - e, p.z, atten);
    float hz = water_h(SC_ p.x, p.z + e, atten) - water_h(SC_ p.x, p.z - e, atten);
    v3 n = norm(V(-hx / (2 * e), 1, -hz / (2 * e)));
    *outN = n;

    v3 r = reflect(rd, n);
    if (r.y < 0.004f) r.y = 0.004f, r = norm(r);
    int m;
    v3 po = V(p.x, 0.004f, p.z);
    coarse++;
    float tr = march(SC_ po, r, 40, &m, 130);
    v3 rc;
    if (tr > 0) rc = shade_obj(SC_ add(po, mul(r, tr)), r, m, t + tr, 1);
    else {
        int cls;
        rc = sky(SC_ r, &cls);
        tr = 1e9;
    }
    coarse--;
    rc = add(rc, lantern_glow(SC_ po, r, tr));

    float fres = 0.02f + 0.98f * powf(1 - fmaxf(dot(n, mul(rd, -1)), 0), 5);
    float k = mixf(0.6f, 1.0f, fres);
    v3 col = add(mul(P.waterDeep, 1 - k), mul(rc, k));

    for (int i = 0; i < nlant; i++) {
        float dx = p.x - lant[i].x, dz = p.z - lant[i].z;
        float d2 = dx * dx + dz * dz;
        if (d2 < 9) col = add(col, mul(P.lantern, lantern_power(SC_ &lant[i]) * (1 - 0.8f * P.day) * 0.05f / (1 + d2 * 6)));
    }
    float fog = 1 - expf(-t * 0.028f);
    return vmix(col, P.skyHor, fog * 0.75f);
}

static v3 ray_dir(SCN_ float fx, float fy) {
    float sx = (2 * fx / COLS - 1) * aspectX, sy = 1 - 2 * fy / ROWS;
    return norm(add(add(mul(fwd, focal), mul(rgt, sx)), mul(upv, sy)));
}

static void render_sample(SCN_ float fx, float fy, Sample *o) {
    v3 rd = ray_dir(SC_ fx, fy);
    float tw = rd.y < -1e-4f ? -ro.y / rd.y : 1e9f;
    int mm, c;
    float t = march(SC_ ro, rd, fminf(tw, 60), &mm, 140);
    v3 col;
    float dd;
    if (t > 0) {
        col = shade_obj(SC_ add(ro, mul(rd, t)), rd, mm, t, 0);
        c = mm >= M_PAPER ? C_GLOW : (mm == M_PETAL || mm == M_CANOPY) ? C_BLOOM : C_OBJ;
        dd = t;
    } else if (tw < 1e8f) {
        v3 n;
        col = shade_water(SC_ ro, rd, tw, &n);
        c = C_WATER, dd = tw;
    } else {
        col = sky(SC_ rd, &c);
        dd = 1e9f;
    }
    o->col = add(col, lantern_glow(SC_ ro, rd, dd));
    o->dd = dd;
    o->c = c;
}

#if HOST
typedef struct { float yaw, pitch, x, y, z; } Cam;
#define EYE_MIN_Y 0.04f
#define WORLD_R 40.0f
#define PITCH_MAX 1.45f
static Cam cam, camT;
static float cellAspect = 0.5f;

static void cam_clamp(Cam *c) {
    c->pitch = clampf(c->pitch, -PITCH_MAX, PITCH_MAX);
    c->x = clampf(c->x, -WORLD_R, WORLD_R);
    c->z = clampf(c->z, -WORLD_R, WORLD_R);
    c->y = clampf(c->y, EYE_MIN_Y, 15);
}

static Cam cam_orbit(float yaw, float pitch, float dist, float tx, float ty, float tz) {
    float cp = cosf(pitch);
    Cam c = {yaw, -pitch, tx + cp * sinf(yaw) * dist, ty + sinf(pitch) * dist, tz + cp * cosf(yaw) * dist};
    cam_clamp(&c);
    return c;
}
static Cam cam_home(void) { return cam_orbit(0.38f, 0.07f, 7.4f, 0, 1.95f, 0); }

static void cam_update(void) {
    float cp = cosf(cam.pitch);
    ro = V(cam.x, cam.y, cam.z);
    fwd = V(-cp * sinf(cam.yaw), sinf(cam.pitch), -cp * cosf(cam.yaw));
    rgt = norm(cross(fwd, V(0, 1, 0)));
    upv = cross(rgt, fwd);
    focal = 1.0f / tanf(0.5f * 52.0f * 3.14159f / 180.0f);
    aspectX = COLS * cellAspect / ROWS;
}

static int project(v3 p, float *fx, float *fy, float *dist) {
    v3 v = sub(p, ro);
    float z = dot(v, fwd);
    if (z < 0.15f) return 0;
    float sx = dot(v, rgt) / z * focal, sy = dot(v, upv) / z * focal;
    *fx = (sx / aspectX + 1) * 0.5f * COLS;
    *fy = (1 - sy) * 0.5f * ROWS;
    *dist = len(v);
    return 1;
}

#define MAXPET 2600
enum { K_SKY, K_TREE, K_HEAD };
typedef struct { v3 p, v; float ph, spin, life; int floating, tint, kind; } Petal;
static Petal pet[MAXPET];
static int npet = 0;
static float gust = 0, storm = 0;
static v3 windDir = {0.55f, 0, 0.25f};
static int mouseCX = -1, mouseCY = -1;

static const v3 PETAL_TINT[4] = {{1.0f, 0.45f, 0.62f}, {1.0f, 0.60f, 0.74f}, {0.92f, 0.36f, 0.56f}, {1.0f, 0.75f, 0.84f}};

static void spawn_petal(v3 p, v3 v) {
    if (npet >= MAXPET) return;
    pet[npet++] = (Petal){p, v, frange(0, 6.28f), frange(1.5f, 5), 0, 0, rand() % 4, K_SKY};
}

static void spawn_sky_petal(int anywhere) {
    v3 p = V(ro.x + frange(-9, 9) - windDir.x * 4, anywhere ? frange(0.2f, 6.5f) : frange(5, 7.5f), ro.z + frange(-9, 9) - windDir.z * 4);
    spawn_petal(p, V(0, -0.3f, 0));
}

static void spawn_tree_petal(const Tree *R, float speed) {
    if (npet >= MAXPET) return;
    const Blossom *B = &blo[R->b0 + rand() % (R->b1 - R->b0)];
    spawn_petal(add(B->c, mul(B->n, B->s + 0.03f)), add(mul(B->n, speed * frange(0.3f, 1)), V(0, -0.15f, 0)));
    pet[npet - 1].kind = K_TREE;
}
static void spawn_tree_head(const Tree *R) {
    if (npet >= MAXPET) return;
    const Blossom *B = &blo[R->b0 + rand() % (R->b1 - R->b0)];
    spawn_petal(add(B->c, mul(B->n, B->s + 0.04f)), add(mul(B->n, 0.15f), V(0, -0.4f, 0)));
    pet[npet - 1].kind = K_HEAD, pet[npet - 1].spin = frange(0.8f, 2.0f);
}
static int tree_near(const Tree *R, float dist) {
    v3 c = mul(add(seg[R->s0].lo, seg[R->s0].hi), 0.5f);
    return (c.x - ro.x) * (c.x - ro.x) + (c.z - ro.z) * (c.z - ro.z) < dist * dist;
}

static void petal_burst(v3 at, int n, float speed) {
    for (int i = 0; i < n; i++) {
        v3 d = norm(V(frange(-1, 1), frange(-0.3f, 1), frange(-1, 1)));
        spawn_petal(at, mul(d, speed * frange(0.4f, 1)));
    }
}

#define NSTARS 1100
static v3 stars[NSTARS];
static float starB[NSTARS], starPh[NSTARS];

static void init_world(void) {
    gates_build();
    tree_build();
    for (int i = 0; i < NSTARS; i++) {
        v3 d;
        do d = V(frange(-1, 1), frange(0.0f, 1), frange(-1, 1)); while (len(d) > 1 || len(d) < 0.2f);
        d = norm(d);
        if (d.y < 0.03f) { i--; continue; }
        stars[i] = d;
        float b = frand();
        starB[i] = b * b * b;
        starPh[i] = frange(0, 6.28f);
    }
    float lp[][2] = {{-2.6f, 2.2f}, {2.4f, 1.6f}, {-4.5f, -1.5f}, {0.9f, 3.6f}, {4.6f, -2.2f}, {-1.4f, 5.2f}, {3.3f, 4.4f},
                     {0.5f, -8.2f}, {-0.7f, -13.4f}, {2.2f, -16.6f}, {0.3f, -19.6f}, {-1.9f, -23.5f}, {0.8f, -26.4f}};
    for (int i = 0; i < (int)(sizeof lp / sizeof lp[0]); i++) {
        float x = i < 7 ? lp[i][0] : path_x(lp[i][1]) + lp[i][0];
        add_lantern(x, lp[i][1]);
        lant[i].born = -10;
    }
    nrip = 0;
    for (int i = 0; i < 320; i++) spawn_sky_petal(1);
}

static void sim(float dt) {
    float k = 1 - expf(-7 * dt);
    cam.yaw += (camT.yaw - cam.yaw) * k;
    cam.pitch += (camT.pitch - cam.pitch) * k;
    cam_clamp(&camT);
    cam.x += (camT.x - cam.x) * k;
    cam.y += (camT.y - cam.y) * k;
    cam.z += (camT.z - cam.z) * k;
    moonYaw += (moonYawT - moonYaw) * k;
    moonPitch += (moonPitchT - moonPitch) * k;
    L = norm(V(cosf(moonPitch) * sinf(moonYaw), sinf(moonPitch), cosf(moonPitch) * cosf(moonYaw)));
    cam_update();

    for (int i = 0; i < nlant; i++) {
        Lantern *l = &lant[i];
        l->x += (0.07f + 0.03f * sinf(T * 0.2f + l->ph)) * dt;
        l->z += (0.02f * sinf(T * 0.13f + l->ph * 3)) * dt;
        for (int s = 0; s < NGATE * 2; s++) {
            float dx = l->x - pillar[s][0], dz = l->z - pillar[s][1], d = hypotf(dx, dz);
            if (d < 0.6f) { l->x += dx / d * (0.6f - d) * 0.5f; l->z += dz / d * (0.6f - d) * 0.5f; }
        }
        for (int t = 0; showTree && t < ntree; t++) {
            const Tree *R = &tree[t];
            float ax = R->r1r.x + 0.33f, az = R->r1r.z + 0.33f;
            float dx = (l->x - R->r1c.x) / ax, dz = (l->z - R->r1c.z) / az, d = fmaxf(hypotf(dx, dz), 1e-3f);
            if (d < 1) { l->x += dx / d * (1 - d) * ax * 0.5f; l->z += dz / d * (1 - d) * az * 0.5f; }
        }
        if (ro.y < 0.8f) {
            float dx = l->x - ro.x, dz = l->z - ro.z, d = fmaxf(hypotf(dx, dz), 1e-3f), R = 0.5f;
            if (d < R) { l->x += dx / d * (R - d) * 0.35f; l->z += dz / d * (R - d) * 0.35f; }
        }
        l->y = 0.008f * sinf(T * 1.3f + l->ph) + water_h(l->x, l->z, 1) * 0.8f - 0.006f;
        float sx = (water_h(l->x + 0.15f, l->z, 1) - water_h(l->x - 0.15f, l->z, 1)) / 0.3f;
        float sz = (water_h(l->x, l->z + 0.15f, 1) - water_h(l->x, l->z - 0.15f, 1)) / 0.3f;
        float tx = clampf(-sx * 0.8f + 0.035f * sinf(T * 1.1f + l->ph), -0.35f, 0.35f);
        float tz = clampf(-sz * 0.8f + 0.03f * sinf(T * 0.9f + l->ph * 1.7f), -0.35f, 0.35f);
        l->yaw += 0.03f * sinf(T * 0.17f + l->ph) * dt;
        v3 ux0 = V(cosf(l->yaw), 0, -sinf(l->yaw));
        l->uy = norm(V(-tx, 1, -tz));
        l->ux = norm(sub(ux0, mul(l->uy, dot(ux0, l->uy))));
        l->uz = cross(l->ux, l->uy);
        if (l->x - path_x(l->z) > 11) { l->z = frange(-30, 6); l->x = path_x(l->z) - 11; l->born = T; }
    }
    int j = 0;
    for (int i = 0; i < nrip; i++) if (T - rip[i].t0 < 5) rip[j++] = rip[i];
    nrip = j;

    gust *= expf(-1.1f * dt);
    storm = fmaxf(0, storm - dt);
    v3 wind = mul(windDir, 0.7f + 0.4f * sinf(T * 0.31f) + 0.2f * sinf(T * 1.1f) + gust);
    int target = 320 + (storm > 0 ? 900 : 0);
    if (storm > 0) for (int i = 0; i < 12; i++) spawn_sky_petal(0);

    v3 mro = ro, mrd = V(0, 0, 0);
    int hasMouse = mouseCX >= 0;
    if (hasMouse) mrd = ray_dir(mouseCX + 0.5f, mouseCY + 0.5f);

    j = 0;
    for (int i = 0; i < npet; i++) {
        Petal *q = &pet[i];
        int dead = 0;
        if (!q->floating) {
            v3 flutter = V(sinf(T * 2.3f + q->ph) * 0.35f, -0.42f + sinf(T * 3.1f + q->ph * 2) * 0.18f, cosf(T * 1.7f + q->ph) * 0.35f);
            v3 vt = add(wind, flutter);
            if (q->kind == K_HEAD)
                vt = add(mul(wind, 0.35f), V(sinf(T * 1.3f + q->ph) * 0.12f, -0.9f, cosf(T * 1.1f + q->ph) * 0.12f));
            q->v = add(q->v, mul(sub(vt, q->v), fminf(1, dt * 1.8f)));
            if (hasMouse) {
                v3 w = sub(q->p, mro);
                float tc = dot(w, mrd);
                if (tc > 0) {
                    v3 off = sub(w, mul(mrd, tc));
                    float d = len(off), rr = 0.07f * tc;
                    if (d < rr) q->v = add(q->v, mul(off, (rr - d) / (d + 1e-3f) * 18 * dt));
                }
            }
            q->p = add(q->p, mul(q->v, dt));
            int mm;
            float sd = map(q->p, &mm);
            if (sd < 0.02f && mm != M_NONE) q->p = add(q->p, mul(normal(q->p), 0.03f - sd));
            if (q->p.y <= 0.0f) {
                q->floating = 1, q->life = q->kind == K_HEAD ? frange(16, 26) : frange(8, 14), q->p.y = 0.0f;
                if (q->kind == K_HEAD) add_ripple(q->p.x, q->p.z, 0.35f);
                else if (frand() < 0.35f) add_ripple(q->p.x, q->p.z, 0.18f);
            }
            if (fabsf(q->p.x - ro.x) > 20 || fabsf(q->p.z - ro.z) > 20 || q->p.y > 12) dead = 1;
        } else {
            q->p.x += (0.07f + wind.x * 0.05f) * dt;
            q->p.z += wind.z * 0.05f * dt;
            q->p.y = water_h(q->p.x, q->p.z, 1);
            q->life -= dt;
            if (q->life <= 0) dead = 1;
            if (showTree && in_rock(q->p)) dead = 1;
        }
        if (!dead) pet[j++] = *q;
    }
    npet = j;
    int airborne = 0;
    for (int i = 0; i < npet; i++) airborne += !pet[i].floating && pet[i].kind == K_SKY;
    while (airborne < target && npet < MAXPET) { spawn_sky_petal(0); airborne++; }
    if (showTree && showTreePetals) {
        float blow = 1 + gust * 1.5f + (storm > 0 ? 3 : 0);
        for (int t = 0; t < ntree; t++) {
            Tree *R = &tree[t];
            if (!tree_near(R, 16)) continue;
            float size = (R->b1 - R->b0) / 4400.0f;
            for (R->shed += dt * 22 * size * blow; R->shed >= 1; R->shed--) spawn_tree_petal(R, 0.25f);
            for (R->heads += dt * 0.7f * size * blow; R->heads >= 1; R->heads--) spawn_tree_head(R);
        }
    }
}

typedef struct {
    char ch[8];
    uint8_t fg[3], bg[3];
    uint8_t skip;
} Cell;

static Cell *cells;
static Sample *samp;
static v3 *lin, *objl, *bloomA, *bloomB, *localA;
static float *depth;
static uint8_t *cls, *mask;
static char *out;
static size_t outCap;

static void alloc_buffers(void) {
    size_t n = (size_t)COLS * ROWS;
    free(samp); samp = malloc(n * 4 * sizeof(Sample));
    free(cells); free(lin); free(objl); free(bloomA); free(bloomB); free(localA); free(depth); free(cls); free(mask); free(out);
    cells = calloc(n, sizeof(Cell));
    lin = calloc(n, sizeof(v3)); objl = calloc(n, sizeof(v3));
    bloomA = calloc(n, sizeof(v3)); bloomB = calloc(n, sizeof(v3)); localA = calloc(n, sizeof(v3));
    depth = calloc(n, sizeof(float));
    cls = calloc(n, 1); mask = calloc(n, 1);
    outCap = n * 48 + 65536;
    out = malloc(outCap);
}

static inline float aces(float x) { return clampf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0, 1); }
static inline v3 tonemap(v3 c) {
    c = mul(c, P.exposure);
    return V(powf(aces(c.x), 1 / 2.2f), powf(aces(c.y), 1 / 2.2f), powf(aces(c.z), 1 / 2.2f));
}
static inline void to8(v3 c, uint8_t o[3]) {
    o[0] = (uint8_t)(clampf(c.x, 0, 1) * 255 + 0.5f);
    o[1] = (uint8_t)(clampf(c.y, 0, 1) * 255 + 0.5f);
    o[2] = (uint8_t)(clampf(c.z, 0, 1) * 255 + 0.5f);
}
static inline float luma(v3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

static int sampleGrid = 2;

static void resolve_cells(int ns) {
#pragma omp parallel for
    for (int i = 0; i < COLS * ROWS; i++) {
        const Sample *sm = &samp[(size_t)i * ns];
        v3 acc = V(0, 0, 0), oacc = V(0, 0, 0);
        float dmin = 1e9;
        int counts[NCLS] = {0}, m = 0, nobj = 0;
        for (int s = 0; s < ns; s++) {
            int c = sm[s].c;
            acc = add(acc, sm[s].col);
            counts[c]++;
            if (c == C_OBJ || c == C_GLOW || c == C_BLOOM) {
                oacc = add(oacc, sm[s].col), nobj++;
                int bit = ns == 4 ? s : (s == 0 ? 3 : 12);
                m |= ns == 4 ? (1 << bit) : bit;
            }
            dmin = fminf(dmin, sm[s].dd);
        }
        int best = 0;
        for (int c = 1; c < NCLS; c++) if (counts[c] > counts[best]) best = c;
        if (counts[C_GLOW] && counts[C_GLOW] >= counts[C_OBJ]) best = nobj * 2 >= ns ? C_GLOW : best;
        else if (counts[C_BLOOM] && counts[C_BLOOM] >= counts[C_OBJ]) best = C_BLOOM;
        else if (nobj * 2 >= ns) best = C_OBJ;
        lin[i] = mul(acc, 1.0f / ns);
        objl[i] = nobj ? mul(oacc, 1.0f / nobj) : lin[i];
        depth[i] = dmin;
        cls[i] = best;
        mask[i] = m;
    }
}

static void render_cells_cpu(int ns) {
    int gw = ns == 4 ? 2 : 1, gh = 2;
#pragma omp parallel for schedule(dynamic, 1)
    for (int y = 0; y < ROWS; y++)
        for (int x = 0; x < COLS; x++)
            for (int s = 0; s < ns; s++)
                render_sample(x + (s % gw + 0.5f) / gw, y + (s / gw + 0.5f) / gh, &samp[(size_t)(y * COLS + x) * ns + s]);
}

#ifdef GPU
static const char KSRC[] = {
#embed __FILE__
    , 0};
static struct {
    int ok, tried, sampCap;
    char err[256];
    cl_context ctx;
    cl_command_queue q;
    cl_kernel k;
    cl_mem scene, seg, clu, blo, samp;
} gpu;
static int useGpu = 1;

static int gpu_fail(const char *what, cl_int e) {
    snprintf(gpu.err, sizeof gpu.err, "%s failed (%d)", what, e);
    return 0;
}

static int gpu_init(void) {
    cl_int e;
    cl_platform_id plats[8];
    cl_uint np = 0;
    cl_device_id dev = 0;
    if (clGetPlatformIDs(8, plats, &np) != CL_SUCCESS || !np) return gpu_fail("no OpenCL platform:", -1);
    for (cl_uint i = 0; i < np && !dev; i++)
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, 0) != CL_SUCCESS) dev = 0;
    if (!dev) return gpu_fail("no OpenCL GPU:", -1);
    gpu.ctx = clCreateContext(0, 1, &dev, 0, 0, &e);
    if (e) return gpu_fail("clCreateContext", e);
    gpu.q = clCreateCommandQueueWithProperties(gpu.ctx, dev, 0, &e);
    if (e) return gpu_fail("clCreateCommandQueue", e);
    const char *src = KSRC;
    cl_program prog = clCreateProgramWithSource(gpu.ctx, 1, &src, 0, &e);
    if (e) return gpu_fail("clCreateProgramWithSource", e);
    e = clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0 -cl-fast-relaxed-math -cl-single-precision-constant", 0, 0);
    if (e) {
        size_t n = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, 0, &n);
        char *log = malloc(n + 1);
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, n, log, 0);
        log[n] = 0;
        fprintf(stderr, "%s\n", log);
        free(log);
        return gpu_fail("kernel build", e);
    }
    cl_kernel lk = clCreateKernel(prog, "layout", &e);
    if (e) return gpu_fail("clCreateKernel(layout)", e);
    cl_mem lb = clCreateBuffer(gpu.ctx, CL_MEM_WRITE_ONLY, 8 * sizeof(int), 0, &e);
    clSetKernelArg(lk, 0, sizeof lb, &lb);
    size_t one = 1;
    int sz[8] = {0}, want[5] = {sizeof(Scene), sizeof(Seg), sizeof(Cluster), sizeof(Blossom), sizeof(Sample)};
    clEnqueueNDRangeKernel(gpu.q, lk, 1, 0, &one, 0, 0, 0, 0);
    clEnqueueReadBuffer(gpu.q, lb, CL_TRUE, 0, sizeof sz, sz, 0, 0, 0);
    clReleaseMemObject(lb);
    clReleaseKernel(lk);
    if (memcmp(sz, want, sizeof want)) return gpu_fail("struct layout check", -1);
    gpu.k = clCreateKernel(prog, "render", &e);
    if (e) return gpu_fail("clCreateKernel(render)", e);
    gpu.scene = clCreateBuffer(gpu.ctx, CL_MEM_READ_ONLY, sizeof(Scene), 0, &e);
    gpu.seg = clCreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(Seg) * (nseg ? nseg : 1), seg, &e);
    gpu.clu = clCreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(Cluster) * (nclu ? nclu : 1), clu, &e);
    gpu.blo = clCreateBuffer(gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(Blossom) * (nblo ? nblo : 1), blo, &e);
    if (e) return gpu_fail("clCreateBuffer", e);
    return 1;
}

static int render_cells_gpu(int ns) {
    if (!gpu.tried) gpu.tried = 1, gpu.ok = gpu_init();
    if (!gpu.ok) return 0;
    static Scene sc;
    sc.pal = P, sc.T = T, sc.L = L, sc.ro = ro, sc.fwd = fwd, sc.rgt = rgt, sc.upv = upv;
    sc.focal = focal, sc.aspectX = aspectX, sc.COLS = COLS, sc.ROWS = ROWS;
    sc.nlant = nlant, sc.nrip = nrip, sc.ntree = ntree, sc.nseg = nseg, sc.showTree = showTree;
    memcpy(sc.lant, lant, sizeof lant), memcpy(sc.rip, rip, sizeof rip), memcpy(sc.gate, gate, sizeof gate);
    memcpy(sc.pillar, pillar, sizeof pillar), memcpy(sc.tree, tree, sizeof tree);
    int n = COLS * ROWS * 4;
    cl_int e;
    if (n > gpu.sampCap) {
        if (gpu.samp) clReleaseMemObject(gpu.samp);
        gpu.samp = clCreateBuffer(gpu.ctx, CL_MEM_WRITE_ONLY, sizeof(Sample) * n, 0, &e);
        if (e) return gpu.ok = gpu_fail("clCreateBuffer(samples)", e);
        gpu.sampCap = n;
    }
    clEnqueueWriteBuffer(gpu.q, gpu.scene, CL_FALSE, 0, sizeof sc, &sc, 0, 0, 0);
    int gw = ns == 4 ? 2 : 1, gh = 2;
    clSetKernelArg(gpu.k, 0, sizeof(cl_mem), &gpu.scene);
    clSetKernelArg(gpu.k, 1, sizeof(cl_mem), &gpu.seg);
    clSetKernelArg(gpu.k, 2, sizeof(cl_mem), &gpu.clu);
    clSetKernelArg(gpu.k, 3, sizeof(cl_mem), &gpu.blo);
    clSetKernelArg(gpu.k, 4, sizeof(cl_mem), &gpu.samp);
    clSetKernelArg(gpu.k, 5, sizeof(int), &gw);
    clSetKernelArg(gpu.k, 6, sizeof(int), &gh);
    size_t gsz[2] = {(size_t)COLS * gw, (size_t)ROWS * gh};
    size_t lsz[2] = {8, 4};
    gsz[0] = (gsz[0] + 7) / 8 * 8, gsz[1] = (gsz[1] + 3) / 4 * 4;
    e = clEnqueueNDRangeKernel(gpu.q, gpu.k, 2, 0, gsz, lsz, 0, 0, 0);
    if (e) return gpu.ok = gpu_fail("clEnqueueNDRangeKernel", e);
    e = clEnqueueReadBuffer(gpu.q, gpu.samp, CL_TRUE, 0, sizeof(Sample) * COLS * ROWS * ns, samp, 0, 0, 0);
    if (e) return gpu.ok = gpu_fail("clEnqueueReadBuffer", e);
    return 1;
}
#endif

static void render_cells(void) {
    int ns = sampleGrid == 2 ? 4 : 2;
#ifdef GPU
    if (!useGpu || !render_cells_gpu(ns))
#endif
        render_cells_cpu(ns);
    resolve_cells(ns);
}

static void blur(v3 *src, v3 *dst, int rx, int ry) {
#pragma omp parallel for
    for (int y = 0; y < ROWS; y++) {
        v3 a = V(0, 0, 0);
        int row = y * COLS;
        for (int x = -rx; x < COLS + rx; x++) {
            if (x + rx < COLS) a = add(a, src[row + x + rx]);
            if (x - rx - 1 >= 0) a = sub(a, src[row + x - rx - 1]);
            if (x >= 0 && x < COLS) { int lo = x - rx < 0 ? 0 : x - rx, hi = x + rx >= COLS ? COLS - 1 : x + rx; dst[row + x] = mul(a, 1.0f / (hi - lo + 1)); }
        }
    }
#pragma omp parallel for
    for (int x = 0; x < COLS; x++) {
        v3 a = V(0, 0, 0);
        for (int y = -ry; y < ROWS + ry; y++) {
            if (y + ry < ROWS) a = add(a, dst[(y + ry) * COLS + x]);
            if (y - ry - 1 >= 0) a = sub(a, dst[(y - ry - 1) * COLS + x]);
            if (y >= 0 && y < ROWS) { int lo = y - ry < 0 ? 0 : y - ry, hi = y + ry >= ROWS ? ROWS - 1 : y + ry; src[y * COLS + x] = mul(a, 1.0f / (hi - lo + 1)); }
        }
    }
}

static const char *RAMP_OBJ = " .:-=+*o%#@";
static const char *RAMP_WATER = " .-~~=";
static const char *EDGE[16] = {" ", "`", "'", "\"", ",", "|", "/", "/", ".", "\\", "|", "\\", "_", "\\", "/", "@"};
static const float BAYER[4][4] = {{0, 8, 2, 10}, {12, 4, 14, 6}, {3, 11, 1, 9}, {15, 7, 13, 5}};

static inline void setch(Cell *c, const char *s) { snprintf(c->ch, sizeof c->ch, "%s", s); }

static void put_cell(int x, int y, const char *s, v3 fg, int wide) {
    if (x < 0 || y < 0 || y >= ROWS || x + wide > COLS) return;
    Cell *c = &cells[y * COLS + x];
    setch(c, s);
    to8(fg, c->fg);
    c->skip = 0;
    if (wide) {
        cells[y * COLS + x + 1].skip = 1;
    }
    if (x > 0 && cells[y * COLS + x - 1].skip == 0 && (unsigned char)cells[y * COLS + x - 1].ch[0] >= 0xE3 && 0) {}
}

static int showHud = 1, showHelp = -1, autoOrbit = 1, showPetals = 1;
static double lastInput = -100;

static void compose(void) {
    int n = COLS * ROWS;
    for (int i = 0; i < n; i++) {
        v3 b = sub(lin[i], V(0.9f, 0.9f, 0.9f));
        b = V(fmaxf(b.x, 0), fmaxf(b.y, 0), fmaxf(b.z, 0));
        if (cls[i] == C_GLOW) b = mul(add(b, mul(lin[i], 0.15f)), 1.0f);
        if (cls[i] == C_MOON) b = mul(b, 0.35f);
        bloomA[i] = b;
    }
    for (int i = 0; i < n; i++) localA[i] = tonemap(lin[i]);
    blur(localA, bloomB, 3, 1);
    blur(bloomA, bloomB, 3, 1);
    blur(bloomA, bloomB, 4, 2);
    blur(bloomA, bloomB, 4, 2);

    for (int y = 0; y < ROWS; y++)
        for (int x = 0; x < COLS; x++) {
            int i = y * COLS + x;
            Cell *c = &cells[i];
            c->skip = 0;
            v3 L0 = lin[i];
            v3 tm = tonemap(L0);
            float lum = luma(tm);
            float dith = (BAYER[y & 3][x & 3] + 0.5f) / 16.0f - 0.5f;
            v3 fg = tm, bg;
            int cl = cls[i];
            if (cl == C_OBJ || cl == C_GLOW) {
                v3 to = tonemap(objl[i]);
                float lo = luma(to);
                if (mask[i] != 15 && sampleGrid == 2) {
                    setch(c, EDGE[mask[i]]);
                } else {
                    int k = (int)(clampf(powf(lo, 0.8f) * 1.25f, 0, 1) * 10 + dith * 0.9f + 0.5f);
                    k = k < 1 ? 1 : k > 10 ? 10 : k;
                    char s[2] = {RAMP_OBJ[k], 0};
                    setch(c, s);
                    if (cl == C_GLOW) {
                        float con = lo - luma(localA[i]);
                        static const char *DK[] = {" ", ".", ":", "+", "#"};
                        int g = (int)(clampf(-con * 9.0f, 0, 1) * 4 + dith * 0.6f + 0.5f);
                        g = g < 0 ? 0 : g > 4 ? 4 : g;
                        setch(c, con > 0.07f ? "'" : DK[g]);
                    }
                }
                float mx = fmaxf(to.x, fmaxf(to.y, to.z));
                fg = mul(to, clampf(0.85f / fmaxf(mx, 1e-3f), 1.0f, 2.6f));
                fg = vmix(fg, to, 0.25f);
                bg = tonemap(mul(L0, 0.10f + 0.45f * P.day));
                if (cl == C_GLOW) {
                    bg = to;
                    float con = lo - luma(localA[i]);
                    fg = con > 0.07f ? vmix(to, V(1, 1, 0.94f), 0.6f) : mul(to, clampf(0.62f + con * 2.0f, 0.25f, 0.8f));
                }
            } else if (cl == C_BLOOM) {
                v3 to = tonemap(objl[i]);
                float con = luma(to) - luma(localA[i]);
                static const char *DK[] = {" ", " ", ".", ":", ";"};
                int g = (int)(clampf(-con * 8.0f, 0, 1) * 4 + dith * 0.8f + 0.5f);
                g = g < 0 ? 0 : g > 4 ? 4 : g;
                setch(c, con > 0.05f ? (con > 0.2f ? "*" : "'") : DK[g]);
                bg = tm;
                fg = con > 0.05f ? vmix(to, V(1, 0.97f, 0.98f), 0.55f) : mul(to, 0.55f);
            } else if (cl == C_WATER) {
                float con = lum - luma(localA[i]);
                int k = (int)(clampf(con * 9.0f + (lum - 0.25f) * 1.5f, 0, 1) * 5 + dith * 0.9f + 0.5f);
                k = k < 0 ? 0 : k > 5 ? 5 : k;
                char s[2] = {RAMP_WATER[k], 0};
                setch(c, s);
                float mx = fmaxf(tm.x, fmaxf(tm.y, tm.z));
                fg = mul(tm, clampf(0.55f / fmaxf(mx, 1e-3f), 1.0f, 2.2f));
                bg = tonemap(mul(L0, 0.62f));
            } else if (cl == C_MOON && P.day > 0) {
                setch(c, " ");
                bg = tm;
            } else if (cl == C_MOON) {
                float con = lum - luma(localA[i]);
                const char *mr[] = {" ", ".", ":", "o", "O"};
                int mk = (int)(clampf(0.5f - con * 4.0f, 0, 1) * 4 + dith + 0.5f);
                setch(c, mr[mk < 0 ? 0 : mk > 4 ? 4 : mk]);
                fg = mul(tm, 0.62f);
                bg = mul(tm, 0.92f);
            } else if (cl == C_MOUNT) {
                int k = (int)(clampf((lum - 0.06f) * 4.0f, 0, 1) * 3 + dith + 0.5f);
                const char *mr[] = {" ", " ", ".", ":"};
                setch(c, mr[k < 0 ? 0 : k > 3 ? 3 : k]);
                fg = mul(tm, 1.8f);
                bg = tonemap(mul(L0, 0.6f));
            } else {
                setch(c, " ");
                bg = tonemap(mul(L0, 0.9f));
            }
            bg = add(bg, mul(tonemap(bloomA[i]), 0.22f));
            to8(fg, c->fg);
            to8(bg, c->bg);
        }

    for (int s = 0; s < NSTARS; s++) {
        float fx, fy, d;
        if (!project(add(ro, mul(stars[s], 500)), &fx, &fy, &d)) continue;
        int x = (int)fx, y = (int)fy;
        if (x < 0 || y < 0 || x >= COLS || y >= ROWS) continue;
        int i = y * COLS + x;
        float tw = 0.55f + 0.45f * sinf(T * (1.3f + starB[s] * 2) + starPh[s]);
        float b = (0.12f + 0.8f * starB[s]) * tw * (palIdx == 1 ? 0.6f : 1.0f) * (1 - P.day);
        if (cls[i] == C_SKY && P.day < 0.5f) {
            const char *ch = b > 0.7f ? "+" : b > 0.4f ? "*" : b > 0.2f ? "·" : ".";
            if (starB[s] > 0.9f && tw > 0.85f) ch = "✦";
            v3 col = vmix(V(0.75f, 0.8f, 1.0f), V(1, 0.9f, 0.8f), hash1(s * 1.7f));
            v3 bgc = V(cells[i].bg[0] / 255.f, cells[i].bg[1] / 255.f, cells[i].bg[2] / 255.f);
            put_cell(x, y, ch, vmix(bgc, col, clampf(0.15f + b * 0.85f, 0, 1)), 0);
        }
    }

    for (int k = 0; k < npet; k++) {
        Petal *q = &pet[k];
        if (!(q->kind == K_SKY ? showPetals : showTreePetals)) continue;
        v3 tint = q->kind == K_HEAD ? V(1.0f, 0.80f, 0.87f) : PETAL_TINT[q->tint];
        v3 lc = add(V(0.16f, 0.16f, 0.16f), mul(P.key, 0.12f + 0.10f * sinf(T * q->spin + q->ph) + 0.45f * P.day));
        lc = add(lc, lantern_light(q->p, norm(sub(ro, q->p))));
        v3 col = mulv(tint, lc);
        if (!q->floating && q->p.y < water_h(q->p.x, q->p.z, 1) + 0.01f) continue;
        for (int pass = 0; pass < 1; pass++) {
            v3 pp = q->p;
            float fx, fy, d;
            if (!project(pp, &fx, &fy, &d)) continue;
            int x = (int)fx, y = (int)fy;
            if (x < 0 || y < 0 || x >= COLS || y >= ROWS) continue;
            int i = y * COLS + x;
            if (pass == 0 && depth[i] < d) continue;
            int ph = (int)(T * q->spin + q->ph * 3);
            const char *ch;
            if (q->kind == K_HEAD) ch = d < 8 ? (q->floating || (ph & 3) ? "✿" : "❀") : d < 16 ? "*" : "·";
            else if (q->floating) ch = (ph & 1) ? "," : ".";
            else if (d < 4.5f) { const char *s[] = {"❀", "✿", "❁", "*", "✿", "❀"}; ch = s[ph % 6]; }
            else if (d < 10) { const char *s[] = {"*", "+", "·", "+", "*", "'"}; ch = s[ph % 6]; }
            else { const char *s[] = {"·", ".", "·", "'"}; ch = s[ph % 4]; }
            float fade = q->floating ? clampf(q->life / 3, 0, 1) * 0.8f : 1;
            v3 c2 = tonemap(mul(col, fade * 2.2f));
            v3 bgc = V(cells[i].bg[0] / 255.f, cells[i].bg[1] / 255.f, cells[i].bg[2] / 255.f);
            if (d > 14) c2 = vmix(bgc, c2, 0.6f);
            put_cell(x, y, ch, c2, 0);
        }
    }

    if (showHud && COLS > 40 && ROWS > 12) {
        v3 red = V(0.85f, 0.18f, 0.15f), dim = V(0.55f, 0.5f, 0.62f);
        put_cell(COLS - 5, 2, "鳥", red, 1);
        put_cell(COLS - 5, 3, "居", red, 1);
        put_cell(COLS - 5, 5, PALNAME[palIdx][0], dim, 1);
#ifdef GPU
        const char *rn = useGpu && gpu.ok ? "GPU" : "CPU";
        for (int k = 0; k < 3; k++) put_cell(COLS - 6 + k, 7, (char[2]){rn[k], 0}, dim, 0);
#endif
        int help = showHelp == -1 ? T < 10 : showHelp;
        const char *lines[] = {
            "drag/arrows look · mid/ctrl-drag pan · right-drag moon · click: water→lantern  torii/sky→petals",
            "wasd move · z/x/scroll up/down · 1-5 palette · space gust · p storm · f petals on/off · t tree petals · b trees · l lantern · o auto-orbit · r reset · h hud · "
#ifdef GPU
            "g gpu/cpu · "
#endif
            "q quit",
        };
        if (help)
            for (int l = 0; l < 2; l++) {
                int y = ROWS - 3 + l, x = 2;
                const char *s = lines[l];
                while (*s && x < COLS - 1) {
                    int nb = 1;
                    unsigned char u = *s;
                    if (u >= 0xF0) nb = 4; else if (u >= 0xE0) nb = 3; else if (u >= 0xC0) nb = 2;
                    char buf[8] = {0};
                    memcpy(buf, s, nb);
                    put_cell(x, y, buf, vmix(dim, V(1, 0.9f, 0.95f), 0.4f), 0);
                    s += nb, x++;
                }
            }
    }
}

static size_t emit(void) {
    char *o = out;
    o += sprintf(o, "\x1b[?2026h");
    int pf[3] = {-1, -1, -1}, pb[3] = {-1, -1, -1};
    for (int y = 0; y < ROWS; y++) {
        o += sprintf(o, "\x1b[%d;1H", y + 1);
        for (int x = 0; x < COLS; x++) {
            Cell *c = &cells[y * COLS + x];
            if (c->skip) continue;
            if (c->fg[0] != pf[0] || c->fg[1] != pf[1] || c->fg[2] != pf[2]) {
                o += sprintf(o, "\x1b[38;2;%d;%d;%dm", c->fg[0], c->fg[1], c->fg[2]);
                pf[0] = c->fg[0], pf[1] = c->fg[1], pf[2] = c->fg[2];
            }
            if (c->bg[0] != pb[0] || c->bg[1] != pb[1] || c->bg[2] != pb[2]) {
                o += sprintf(o, "\x1b[48;2;%d;%d;%dm", c->bg[0], c->bg[1], c->bg[2]);
                pb[0] = c->bg[0], pb[1] = c->bg[1], pb[2] = c->bg[2];
            }
            size_t l = strlen(c->ch);
            memcpy(o, c->ch, l);
            o += l;
        }
    }
    o += sprintf(o, "\x1b[0m\x1b[?2026l");
    return (size_t)(o - out);
}

static struct termios origTio;
static volatile sig_atomic_t resized = 1, quitting = 0;
static void on_winch(int s) { (void)s; resized = 1; }
static void on_int(int s) { (void)s; quitting = 1; }

static void term_size(void) {
    struct winsize ws;
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        COLS = ws.ws_col, ROWS = ws.ws_row;
        if (ws.ws_xpixel > 0 && ws.ws_ypixel > 0)
            cellAspect = ((float)ws.ws_xpixel / COLS) / ((float)ws.ws_ypixel / ROWS);
    }
}

static void write_all(const char *b, size_t n) {
    while (n) {
        ssize_t w = write(1, b, n);
        if (w <= 0) continue;
        b += w, n -= (size_t)w;
    }
}

static void term_restore(void) {
    const char *s = "\x1b[?1003l\x1b[?1006l\x1b[0m\x1b[?25h\x1b[?1049l";
    write_all(s, strlen(s));
    tcsetattr(0, TCSAFLUSH, &origTio);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int btn = -1, pressX, pressY, lastX, lastY, moved;

static void click(int cx, int cy) {
    v3 rd = ray_dir(cx + 0.5f, cy + 0.5f);
    float tw = rd.y < -1e-4f ? -ro.y / rd.y : 1e9f;
    int m;
    float t = march(ro, rd, fminf(tw, 60), &m, 160);
    if (t > 0) {
        petal_burst(add(ro, mul(rd, t - 0.1f)), 60, 2.2f);
    } else if (tw < 1e8f && tw < 40) {
        v3 p = add(ro, mul(rd, tw));
        add_lantern(p.x, p.z);
        petal_burst(V(p.x, 0.3f, p.z), 12, 1.0f);
    } else {
        petal_burst(add(ro, mul(rd, 7)), 90, 1.6f);
    }
}

static void handle_key(int k) {
    lastInput = T;
    switch (k) {
        case '1': case '2': case '3': case '4': case '5':
            palIdx = k - '1', moonYawT = P.sunYaw, moonPitchT = P.sunPitch;
            break;
        case ' ': gust = 3.5f;
            if (showTree && showTreePetals)
                for (int t = 0; t < ntree; t++) {
                    if (!tree_near(&tree[t], 12)) continue;
                    for (int i = 0; i < 40; i++) spawn_tree_petal(&tree[t], 0.6f);
                    for (int i = 0; i < 4; i++) spawn_tree_head(&tree[t]);
                }
            break;
        case 'b': showTree = !showTree; break;
#ifdef GPU
        case 'g': useGpu = !useGpu; break;
#endif
        case 'p': storm = 6; break;
        case 'l': { v3 rd = ray_dir(frange(0.2f, 0.8f) * COLS, frange(0.75f, 0.95f) * ROWS);
                    if (rd.y < -0.01f) { v3 p = add(ro, mul(rd, -ro.y / rd.y)); add_lantern(p.x, p.z); } } break;
        case 'o': autoOrbit = !autoOrbit; break;
        case 'z': case 'x':
            camT.y += (k == 'z' ? 1 : -1) * 0.2f;
            break;
        case 'w': case 's': case 'a': case 'd': {
            v3 f = V(-sinf(camT.yaw), 0, -cosf(camT.yaw)), r = V(-f.z, 0, f.x);
            v3 m = k == 'w' ? f : k == 's' ? mul(f, -1) : k == 'd' ? r : mul(r, -1);
            camT.x += m.x * 0.25f;
            camT.z += m.z * 0.25f;
        } break;
        case 'r': camT = cam_home(); moonYawT = P.sunYaw, moonPitchT = P.sunPitch; break;
        case 'h': showHud = !showHud; break;
        case 'f': showPetals = !showPetals; break;
        case 't': showTreePetals = !showTreePetals; break;
        case '?': showHelp = showHelp == 1 ? 0 : 1; break;
        case 'A': camT.pitch += 0.05f; break;
        case 'B': camT.pitch -= 0.05f; break;
        case 'C': camT.yaw -= 0.06f; break;
        case 'D': camT.yaw += 0.06f; break;
    }
}

static int handle_input(char *buf, int n) {
    int i = 0;
    while (i < n) {
        if (buf[i] == 0x1b && i + 2 < n && buf[i + 1] == '[' && buf[i + 2] == '<') {
            int b, x, y, j = i + 3;
            char kind;
            if (sscanf(buf + j, "%d;%d;%d%c", &b, &x, &y, &kind) == 4) {
                while (j < n && buf[j] != 'M' && buf[j] != 'm') j++;
                i = j + 1;
                x--, y--;
                lastInput = T;
                if (b & 64) { camT.y += (b & 1) ? -0.2f : 0.2f; continue; }
                int motion = b & 32, button = b & 3;
                mouseCX = x, mouseCY = y;
                if (kind == 'M' && !motion) { btn = (button == 0 && (b & 16)) ? 1 : button; pressX = lastX = x; pressY = lastY = y; moved = 0; }
                else if (kind == 'M' && motion && btn >= 0 && button != 3) {
                    int dx = x - lastX, dy = y - lastY;
                    lastX = x, lastY = y;
                    if (abs(x - pressX) + abs(y - pressY) > 1) moved = 1;
                    if (moved) {
                        if (btn == 0) {
                            camT.yaw -= dx * 0.018f;
                            camT.pitch -= dy * 0.035f;
                        } else if (btn == 1) {
                            const float D = 6;
                            float wpc = D * 2 * aspectX / focal / COLS, hpr = D * 2 / focal / ROWS;
                            v3 r = norm(V(rgt.x, 0, rgt.z));
                            camT.x -= r.x * dx * wpc;
                            camT.z -= r.z * dx * wpc;
                            camT.y += dy * hpr;
                        } else {
                            moonYawT -= dx * 0.03f;
                            moonPitchT = clampf(moonPitchT - dy * 0.05f, 0.02f, 1.3f);
                        }
                    }
                } else if (kind == 'm') {
                    if (btn == 0 && !moved) click(pressX, pressY);
                    btn = -1;
                }
                continue;
            }
        }
        if (buf[i] == 0x1b && i + 2 < n && (buf[i + 1] == '[' || buf[i + 1] == 'O') &&
            buf[i + 2] >= 'A' && buf[i + 2] <= 'D') {
            handle_key(buf[i + 2]);
            i += 3;
            continue;
        }
        if (buf[i] == 0x1b) {
            if (n == 1) return 0;
            i++;
            while (i < n && !((buf[i] >= '@' && buf[i] <= '~') && buf[i] != '[')) i++;
            i++;
            continue;
        }
        if (buf[i] == 'q' || buf[i] == 'Q' || buf[i] == 3) return 0;
        handle_key(buf[i]);
        i++;
    }
    return 1;
}

int main(int argc, char **argv) {
    srand(1234);
#ifdef GPU
    if (getenv("COOLPROGRAM_CPU")) useGpu = 0;
#endif
    cam = camT = cam_home();
    if (argc >= 5 && !strcmp(argv[1], "--dump")) {
        int frames = atoi(argv[2]);
        COLS = atoi(argv[3]), ROWS = atoi(argv[4]);
        float oy = 0.38f, op = 0.07f, od = 7.4f, tx = 0, ty = 1.95f, tz = 0;
        if (argc >= 8) oy = atof(argv[5]), op = atof(argv[6]), od = atof(argv[7]);
        if (argc >= 9) palIdx = atoi(argv[8]) % NPAL, moonYaw = moonYawT = P.sunYaw, moonPitch = moonPitchT = P.sunPitch;
        if (argc >= 12) tx = atof(argv[9]), ty = atof(argv[10]), tz = atof(argv[11]);
        cam = camT = cam_orbit(oy, op, od, tx, ty, tz);
        alloc_buffers();
        L = norm(V(cosf(moonPitch) * sinf(moonYaw), sinf(moonPitch), cosf(moonPitch) * cosf(moonYaw)));
        cam_update();
        init_world();
        double t0 = now_s(), rt = 0, rays = 0;
        for (int f = 0; f < frames; f++) {
            T = f / 30.0f;
            if (f == frames / 2) { click(COLS / 3, ROWS * 4 / 5); add_ripple(0.5f, 2.0f, 1); }
            sim(1 / 30.0f);
            double a = now_s();
            render_cells();
            double b = now_s();
            compose();
            rt += now_s() - a;
            if (f > 0) rays += b - a;
        }
        size_t n = emit();
        fwrite(out, 1, n, stdout);
        fprintf(stderr, "frames %d  avg render %.1f ms  (rays %.1f ms)  total %.2fs  bytes %zu  petals %d\n", frames,
                1000 * rt / frames, frames > 1 ? 1000 * rays / (frames - 1) : 0, now_s() - t0, n, npet);
#ifdef GPU
        fprintf(stderr, "renderer: %s%s\n", useGpu && gpu.ok ? "GPU (OpenCL)" : "CPU", gpu.err[0] ? gpu.err : "");
#endif
        return 0;
    }

    if (!isatty(0) || !isatty(1)) { fprintf(stderr, "run me in a terminal (kitty)\n"); return 1; }
    tcgetattr(0, &origTio);
    struct termios raw = origTio;
    raw.c_lflag &= ~(ICANON | ECHO | ISIG);
    raw.c_iflag &= ~(IXON | ICRNL);
    raw.c_cc[VMIN] = 0, raw.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &raw);
    signal(SIGWINCH, on_winch);
    signal(SIGINT, on_int);
    signal(SIGTERM, on_int);
    const char *init = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[?1003h\x1b[?1006h";
    write_all(init, strlen(init));

    double start = now_s(), last = start, frameAvg = 16;
    int inited = 0;
    while (!quitting) {
        if (resized) {
            resized = 0;
            term_size();
            alloc_buffers();
            write_all("\x1b[2J", 4);
        }
        double t = now_s();
        float dt = (float)fmin(t - last, 0.1);
        last = t;
        T = (float)(t - start);
        if (!inited) { L = norm(V(cosf(moonPitch) * sinf(moonYaw), sinf(moonPitch), cosf(moonPitch) * cosf(moonYaw))); cam_update(); init_world(); inited = 1; }
        if (autoOrbit && T - lastInput > 8) {
            float a = dt * 0.045f, ca = cosf(a), sa = sinf(a), x = camT.x, z = camT.z;
            camT.x = x * ca + z * sa, camT.z = z * ca - x * sa, camT.yaw += a;
        }
        sim(dt);
        render_cells();
        compose();
        size_t n = emit();
        write_all(out, n);

        double ft = (now_s() - t) * 1000;
        frameAvg = frameAvg * 0.9 + ft * 0.1;
        if (sampleGrid == 2 && frameAvg > 34) sampleGrid = 1;
        else if (sampleGrid == 1 && frameAvg < 14) sampleGrid = 2;

        double budget = 1.0 / 60 - (now_s() - t);
        struct pollfd pfd = {0, POLLIN, 0};
        if (poll(&pfd, 1, budget > 0 ? (int)(budget * 1000) : 0) > 0) {
            char buf[4096];
            int r = (int)read(0, buf, sizeof buf);
            if (r > 0 && !handle_input(buf, r)) break;
        }
    }
    term_restore();
    return 0;
}
#else
__kernel void render(__global const Scene *s, __global const Seg *sg, __global const Cluster *cl,
                     __global const Blossom *bl, __global Sample *out, int gw, int gh) {
    Ctx c = {s, sg, cl, bl, 0}, *cx = &c;
    int gx = get_global_id(0), gy = get_global_id(1), x = gx / gw, y = gy / gh;
    if (x >= COLS || y >= ROWS) return;
    int sx = gx % gw, sy = gy % gh;
    Sample o;
    render_sample(cx, x + (sx + 0.5f) / gw, y + (sy + 0.5f) / gh, &o);
    out[(y * COLS + x) * gw * gh + sy * gw + sx] = o;
}
__kernel void layout(__global int *o) {
    o[0] = sizeof(Scene), o[1] = sizeof(Seg), o[2] = sizeof(Cluster), o[3] = sizeof(Blossom), o[4] = sizeof(Sample);
}
#endif
