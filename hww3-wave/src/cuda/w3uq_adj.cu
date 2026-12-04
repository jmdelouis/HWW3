// Milestone M4: the UQ scheme of the structured grids (W3XYP3 with PR3 + UQ,
// hww3_wave::prop_uq) in CUDA C: the value kernels that recompute the
// sub-steps of one frequency inside the adjoint of a step, and their
// adjoints, the transposes of the tangent of prop_uq (the gathering and the
// averaging are linear; the sweeps take the branches of the values).
// Compiled after w3prop.cu (theta_flux, theta_flux_adj, fl). Layouts as in
// prop_uq: q[th NX NY + k] over the whole grid (k = ix NY + iy), one unit per
// point and direction; the sea-point arrays (metric, atrn, the gradients)
// indexed by the sea point gsea[k]; ptab[(ik NTH + th) 8 + c].

#define UQ_NONE 4294967295u

__device__ __forceinline__ uint uq_step_idx(uint k, uint ydir, uint fwd, uint nx, uint ny)
{
    uint ix = k / ny, iy = k - ix * ny;
    uint r = ((ix + nx - 1) % nx) * ny + iy;
    if (ydir == 1u) {
        r = fwd == 1u ? k + 1 : k - 1;
    } else if (fwd == 1u) {
        r = ((ix + 1) % nx) * ny + iy;
    }
    return r;
}

// crate::uqgrid::corner_w
__device__ double uq_corner_w(double dxc, double dyc, double cgs, uint tx, uint ty, uint wet, uint central, uint selfmode)
{
    uint ox = dxc < 0.0 ? 0u : 2u, oy = dyc < 0.0 ? 0u : 2u;
    double adx = fabs(dxc), ady = fabs(dyc);
    bool xmajor = adx > ady;
    double ra = xmajor ? fabs(dyc / dxc) : (ady > fl(1.0e-5f) ? fabs(dxc / dyc) : 1.0);
    double rb = xmajor ? adx : ady;
    double rdb = fmin(rb * cgs, 1.0);
    double wd = rdb * ra / 6.0;
    double wa = (1.0 - ra) * rdb / 6.0;
    uint axx = xmajor ? ox : 1u, axy = xmajor ? 1u : oy;
    double w = 0.0;
    for (uint e = 0; e < 4u; e++) {
        bool neg = e % 2u == 1u;
        bool diag = e < 2u;
        uint bx = diag ? ox : axx, by = diag ? oy : axy;
        uint px = neg ? 2u - bx : bx, py = neg ? 2u - by : by;
        double we = diag ? wd : wa;
        uint wt = (wet >> (3u * py + px)) & 1u;
        uint wx = (wet >> (3u + px)) & 1u;
        uint wy = (wet >> (3u * py + 1u)) & 1u;
        bool test = wt == 1u && (!diag || wx == 1u || wy == 1u);
        bool pass = central == 1u || test;
        if (selfmode == 1u) {
            if (!pass) w += we;
        } else if (pass && px == tx && py == ty) {
            w += we;
        }
    }
    if (selfmode == 1u) w -= rdb / 3.0;
    return w;
}

__device__ double uq_source_w(double cl, double dpdx, double dpdy, double dqdx, double dqdy, double fthx, double fthy, double fcgx,
                              double fcgy, double cgs, uint tx, uint ty, uint fl_, uint selfmode)
{
    double tmpx = fthx / cl;
    double dxn = dpdx * tmpx + dpdy * fthy;
    double dyn = dqdx * tmpx + dqdy * fthy;
    double tmpx2 = fcgx / cl;
    double dxs = dpdx * tmpx2 + dpdy * fcgy;
    double dys = dqdx * tmpx2 + dqdy * fcgy;
    uint wet = fl_ & 511u;
    uint cen = (fl_ >> 13u) & 1u;
    double w = uq_corner_w(dxn + dxs, dyn + dys, cgs, tx, ty, wet, cen, selfmode) +
               uq_corner_w(dxn - dxs, dyn - dys, cgs, tx, ty, wet, cen, selfmode);
    return selfmode == 1u ? 1.0 + w : w;
}

// the metric of the grid: cl, dpdx, dpdy, dqdx, dqdy, gsqrt (sea points)
#define UQ_MET const double *cl, const double *dpdx, const double *dpdy, const double *dqdx, const double *dqdy, const double *gsqrt

// Q = VA / CG CLATS of frequency ik at the sea points, zero elsewhere
extern "C" __global__ void uq_gather_f(const double *va, double *q, const double *cg, const double *cl, const uint *gsea, uint np, uint ik,
                                       uint ng)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, k = g - (size_t)th * ng;
    uint s = gsea[k];
    double v = 0.0;
    if (s != UQ_NONE) v = va[((size_t)ik * np + s) * NTH + th] / cg[(size_t)(ik + 1) * np + s] * cl[s];
    q[g] = v;
}

// the averaging of sub-step sub (W3XYP3 3.a, 3.b), gathered at each point
extern "C" __global__ void uq_average_f(const double *qin, double *qout, const uint *gfl, const uint *gpos, const uint *gsea, const double *cg,
                                        UQ_MET, const double *ptab, uint np, uint ik, uint nx, uint ny, uint closed, uint sub)
{
    uint ng = nx * ny;
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, k = g - (size_t)th * ng;
    uint pt = (ik * NTH + th) * 8u;
    double out = qin[g];
    if ((double)sub < ptab[pt]) {
        out = 0.0;
        uint fk = gfl[k];
        if (((fk >> 10u) & 1u) == 1u && ((fk >> 11u) & 1u) == 1u) {
            uint sk = gsea[k];
            size_t cgo = (size_t)(ik + 1) * np;
            double fthx = ptab[pt + 2], fthy = ptab[pt + 3], fcgx = ptab[pt + 4], fcgy = ptab[pt + 5];
            double ak = qin[g];
            uint trn = (fk >> 12u) & 1u;
            double sum = ak;
            if (trn == 0u) sum = ak * uq_source_w(cl[sk], dpdx[sk], dpdy[sk], dqdx[sk], dqdy[sk], fthx, fthy, fcgx, fcgy, cg[cgo + sk], 1u, 1u, fk, 1u);
            double seam = 0.0;
            uint ix = k / ny, iy = k - ix * ny;
            uint posk = gpos[k];
            for (uint dyi = 0; dyi < 3u; dyi++) {
                for (uint dxi = 0; dxi < 3u; dxi++) {
                    bool center = dxi == 1u && dyi == 1u;
                    bool rowok = !(iy == 0 && dyi == 0u) && !(iy + 1 == ny && dyi == 2u);
                    bool edge = (ix == 0 && dxi == 0u) || (ix + 1 == nx && dxi == 2u);
                    if (!center && rowok && (!edge || closed == 1u)) {
                        uint jx = (ix + nx + dxi - 1) % nx;
                        uint s = jx * ny + iy + dyi - 1;
                        uint fs = gfl[s];
                        bool spread = ((fs >> 10u) & 1u) == 1u && ((fs >> 11u) & 1u) == 1u && ((fs >> 12u) & 1u) == 0u;
                        bool order = edge || trn == 0u || gpos[s] > posk;
                        if (spread && order) {
                            uint ss = gsea[s];
                            double w = qin[(size_t)th * ng + s] *
                                       uq_source_w(cl[ss], dpdx[ss], dpdy[ss], dqdx[ss], dqdy[ss], fthx, fthy, fcgx, fcgy, cg[cgo + ss], 2u - dxi, 2u - dyi, fs, 0u);
                            if (edge) seam += w; else sum += w;
                        }
                    }
                }
            }
            if (((fk >> 14u) & 1u) == 1u) sum = ak;
            out = (sum + seam) * gsqrt[sk];
        }
    }
    qout[g] = out;
}

// the transpose of uq_average_f: the cotangent of each source point gathered
// from the points it sends to
extern "C" __global__ void uq_average_adj(const double *qbout, double *qbin, const uint *gfl, const uint *gpos, const uint *gsea, const double *cg,
                                          UQ_MET, const double *ptab, uint np, uint ik, uint nx, uint ny, uint closed, uint sub)
{
    uint ng = nx * ny;
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, s = g - (size_t)th * ng;
    uint pt = (ik * NTH + th) * 8u;
    if (!((double)sub < ptab[pt])) {
        qbin[g] = qbout[g];
        return;
    }
    size_t cgo = (size_t)(ik + 1) * np;
    double fthx = ptab[pt + 2], fthy = ptab[pt + 3], fcgx = ptab[pt + 4], fcgy = ptab[pt + 5];
    uint fs = gfl[s];
    double r = 0.0;
    bool sact = ((fs >> 10u) & 1u) == 1u && ((fs >> 11u) & 1u) == 1u;
    if (sact) {
        // what stays at s
        uint ss = gsea[s];
        double ws = 1.0;
        if (((fs >> 14u) & 1u) == 0u && ((fs >> 12u) & 1u) == 0u)
            ws = uq_source_w(cl[ss], dpdx[ss], dpdy[ss], dqdx[ss], dqdy[ss], fthx, fthy, fcgx, fcgy, cg[cgo + ss], 1u, 1u, fs, 1u);
        r += qbout[g] * gsqrt[ss] * ws;
    }
    bool spread = sact && ((fs >> 12u) & 1u) == 0u;
    if (spread) {
        uint ss = gsea[s];
        uint ixs = s / ny, iys = s - ixs * ny;
        for (uint ty = 0; ty < 3u; ty++) {
            for (uint tx = 0; tx < 3u; tx++) {
                if (tx == 1u && ty == 1u) continue;
                // the target k, which reads s from its offset (dxi, dyi)
                int iyk = (int)iys + (int)ty - 1;
                if (iyk < 0 || iyk >= (int)ny) continue;
                uint ixk = (ixs + nx + tx - 1) % nx;
                uint dxi = 2u - tx, dyi = 2u - ty;
                bool rowok = !(iyk == 0 && dyi == 0u) && !(iyk + 1 == (int)ny && dyi == 2u);
                bool edge = (ixk == 0 && dxi == 0u) || (ixk + 1 == nx && dxi == 2u);
                if (!rowok || (edge && closed != 1u)) continue;
                // the forward wraps only through the edge
                if (!edge && ((ixs + nx + tx - 1) / nx) != 1u && nx > 1u) {
                    // ixs + tx - 1 left [0, nx) without the edge test: not a pair of the forward
                    continue;
                }
                uint k = ixk * ny + (uint)iyk;
                uint fk = gfl[k];
                if (!(((fk >> 10u) & 1u) == 1u && ((fk >> 11u) & 1u) == 1u)) continue;
                uint trn = (fk >> 12u) & 1u;
                bool order = edge || trn == 0u || gpos[s] > gpos[k];
                if (!order) continue;
                // MAPSTA = 2 keeps its value: only the seam is added there
                if (((fk >> 14u) & 1u) == 1u && !edge) continue;
                double w = uq_source_w(cl[ss], dpdx[ss], dpdy[ss], dqdx[ss], dqdy[ss], fthx, fthy, fcgx, fcgy, cg[cgo + ss], tx, ty, fs, 0u);
                r += qbout[(size_t)th * ng + k] * gsqrt[gsea[k]] * w;
            }
        }
    }
    qbin[g] = r;
}

// the Courant number of sea point s along the sweep
__device__ double uq_cfl(uint s, size_t cgo, const double *cg, const double *cl, const double *m1, const double *m2, const double *cx,
                         const double *cy, double ec, double es, double dtrad, uint flcur)
{
    double c = cg[cgo + s], l = cl[s];
    double cxt = ec * c / l, cyt = es * c;
    if (flcur == 1u) {
        cxt += cx[s] / l;
        cyt += cy[s];
    }
    return (cxt * m1[s] + cyt * m2[s]) * dtrad;
}

#define UQ_SWEEP_ARGS                                                                                                          \
    const uint *gfl, const uint *gsea, const double *cg, const double *cl, const double *m1, const double *m2, const double *gsqrt, \
        const double *atrn, const double *cx, const double *cy, const double *ptab, uint np, uint ik, uint nx, uint ny, uint sub,   \
        uint ydir, uint on, uint fin, uint flcur

// the flux of W3QCK3 through the face between a and the next point
__device__ double uq_face(uint a, const double *q, const uint *gfl, const uint *gsea, const double *cg, const double *cl, const double *m1,
                          const double *m2, const double *cx, const double *cy, size_t cgo, double ec, double es, double dtrad, uint flcur,
                          uint ydir, uint nx, uint ny)
{
    uint b = uq_step_idx(a, ydir, 1u, nx, ny);
    uint ta = (gfl[a] >> 9u) & 1u, tb = (gfl[b] >> 9u) & 1u;
    double f = 0.0;
    if (ta == 1u && tb == 1u) {
        double ca = uq_cfl(gsea[a], cgo, cg, cl, m1, m2, cx, cy, ec, es, dtrad, flcur);
        double cb = uq_cfl(gsea[b], cgo, cg, cl, m1, m2, cx, cy, ec, es, dtrad, flcur);
        uint am = uq_step_idx(a, ydir, 0u, nx, ny), bp = uq_step_idx(b, ydir, 1u, nx, ny);
        f = theta_flux(ca, cb, q[am], q[a], q[b], q[bp]);
    } else if (ta == 1u || tb == 1u) {
        uint p = ta == 1u ? a : b;
        double c = uq_cfl(gsea[p], cgo, cg, cl, m1, m2, cx, cy, ec, es, dtrad, flcur);
        f = c * (c < 0.0 ? q[b] : q[a]);
    }
    return f;
}

// one sweep of W3QCK3 (values)
extern "C" __global__ void uq_sweep_f(const double *qin, double *qout, UQ_SWEEP_ARGS)
{
    uint ng = nx * ny;
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, k = g - (size_t)th * ng;
    uint pt = (ik * NTH + th) * 8u;
    double v = qin[g];
    if ((double)sub < ptab[pt]) {
        uint fk = gfl[k];
        if (on == 1u && ((fk >> 15u) & 1u) == 1u) {
            const double *q = qin + (size_t)th * ng;
            size_t cgo = (size_t)(ik + 1) * np;
            double dtrad = ptab[pt + 1], ec = ptab[pt + 6], es = ptab[pt + 7];
            uint km = uq_step_idx(k, ydir, 0u, nx, ny);
            double fl_ = uq_face(km, q, gfl, gsea, cg, cl, m1, m2, cx, cy, cgo, ec, es, dtrad, flcur, ydir, nx, ny);
            double fr = uq_face(k, q, gfl, gsea, cg, cl, m1, m2, cx, cy, cgo, ec, es, dtrad, flcur, ydir, nx, ny);
            uint o = 4u * gsea[k] + 2u * ydir;
            double tl = fl_ > 0.0 ? atrn[o] : 1.0;
            double tr = fr < 0.0 ? atrn[o + 1] : 1.0;
            double x = v + tl * fl_ - tr * fr;
            v = fmax(0.0, x);
        }
        if (fin == 1u && ((fk >> 11u) & 1u) == 1u) v = v / gsqrt[gsea[k]];
    }
    qout[g] = v;
}

// adjoint of the sweep, first part: per point, the cotangent of its own
// value (d) and of its two face fluxes (xl for the face before it, xr for the
// face after it)
extern "C" __global__ void uq_sweep_adj1(const double *qin, const double *qbout, double *d, double *xl, double *xr, UQ_SWEEP_ARGS)
{
    uint ng = nx * ny;
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, k = g - (size_t)th * ng;
    uint pt = (ik * NTH + th) * 8u;
    double ob = qbout[g], dd = ob, l = 0.0, r = 0.0;
    if ((double)sub < ptab[pt]) {
        uint fk = gfl[k];
        double vb = ob;
        if (fin == 1u && ((fk >> 11u) & 1u) == 1u) vb = ob / gsqrt[gsea[k]];
        dd = vb;
        if (on == 1u && ((fk >> 15u) & 1u) == 1u) {
            const double *q = qin + (size_t)th * ng;
            size_t cgo = (size_t)(ik + 1) * np;
            double dtrad = ptab[pt + 1], ec = ptab[pt + 6], es = ptab[pt + 7];
            uint km = uq_step_idx(k, ydir, 0u, nx, ny);
            double fl_ = uq_face(km, q, gfl, gsea, cg, cl, m1, m2, cx, cy, cgo, ec, es, dtrad, flcur, ydir, nx, ny);
            double fr = uq_face(k, q, gfl, gsea, cg, cl, m1, m2, cx, cy, cgo, ec, es, dtrad, flcur, ydir, nx, ny);
            uint o = 4u * gsea[k] + 2u * ydir;
            double tl = fl_ > 0.0 ? atrn[o] : 1.0;
            double tr = fr < 0.0 ? atrn[o + 1] : 1.0;
            double x = q[k] + tl * fl_ - tr * fr;
            double xb = x > 0.0 ? vb : 0.0;
            dd = xb;
            l = tl * xb;
            r = -tr * xb;
        }
    }
    d[g] = dd;
    xl[g] = l;
    xr[g] = r;
}

// second part: the cotangent of the face after each point a, in place in xr:
// its own share and that of the next point, for which it is the face before
extern "C" __global__ void uq_sweep_adj2(const double *xl, double *xr, uint nx, uint ny, uint ydir)
{
    uint ng = nx * ny;
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, a = g - (size_t)th * ng;
    uint b = uq_step_idx(a, ydir, 1u, nx, ny);
    double f = xr[g];
    if (b < ng) f += xl[(size_t)th * ng + b];
    xr[g] = f;
}

// the cotangents of the four values a face reads, added to those at k
__device__ double uq_face_adj_at(uint a, uint k, double fb, const double *q, const uint *gfl, const uint *gsea, const double *cg, const double *cl,
                                 const double *m1, const double *m2, const double *cx, const double *cy, size_t cgo, double ec, double es,
                                 double dtrad, uint flcur, uint ydir, uint nx, uint ny)
{
    uint ng = nx * ny;
    uint b = uq_step_idx(a, ydir, 1u, nx, ny);
    if (b >= ng) return 0.0;
    uint ta = (gfl[a] >> 9u) & 1u, tb = (gfl[b] >> 9u) & 1u;
    double r = 0.0;
    if (ta == 1u && tb == 1u) {
        uint am = uq_step_idx(a, ydir, 0u, nx, ny), bp = uq_step_idx(b, ydir, 1u, nx, ny);
        if (am >= ng || bp >= ng) return 0.0;
        double ca = uq_cfl(gsea[a], cgo, cg, cl, m1, m2, cx, cy, ec, es, dtrad, flcur);
        double cb = uq_cfl(gsea[b], cgo, cg, cl, m1, m2, cx, cy, ec, es, dtrad, flcur);
        double bm = 0.0, b0 = 0.0, bpv = 0.0, bpp = 0.0;
        theta_flux_adj(ca, cb, q[am], q[a], q[b], q[bp], fb, bm, b0, bpv, bpp);
        if (am == k) r += bm;
        if (a == k) r += b0;
        if (b == k) r += bpv;
        if (bp == k) r += bpp;
    } else if (ta == 1u || tb == 1u) {
        uint p = ta == 1u ? a : b;
        double c = uq_cfl(gsea[p], cgo, cg, cl, m1, m2, cx, cy, ec, es, dtrad, flcur);
        uint j = c < 0.0 ? b : a;
        if (j == k) r += c * fb;
    }
    return r;
}

// third part: the cotangent of each value of the sweep's input, its own and
// that from the faces that read it (the faces after next(k), k, prev(k) and
// prev(prev(k)))
extern "C" __global__ void uq_sweep_adj3(const double *qin, const double *d, const double *fb, double *qbin, UQ_SWEEP_ARGS)
{
    uint ng = nx * ny;
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * ng) return;
    uint th = g / ng, k = g - (size_t)th * ng;
    uint pt = (ik * NTH + th) * 8u;
    double r = d[g];
    if ((double)sub < ptab[pt] && on == 1u) {
        const double *q = qin + (size_t)th * ng;
        const double *f = fb + (size_t)th * ng;
        size_t cgo = (size_t)(ik + 1) * np;
        double dtrad = ptab[pt + 1], ec = ptab[pt + 6], es = ptab[pt + 7];
        uint c[4];
        c[0] = uq_step_idx(k, ydir, 1u, nx, ny);
        c[1] = k;
        c[2] = uq_step_idx(k, ydir, 0u, nx, ny);
        c[3] = c[2] < ng ? uq_step_idx(c[2], ydir, 0u, nx, ny) : UQ_NONE;
        for (uint j = 0; j < 4u; j++) {
            uint a = c[j];
            if (a >= ng) continue;
            bool dup = false;
            for (uint i = 0; i < j; i++) dup = dup || c[i] == a;
            if (dup) continue;
            double fa = f[a];
            if (fa != 0.0) r += uq_face_adj_at(a, k, fa, q, gfl, gsea, cg, cl, m1, m2, cx, cy, cgo, ec, es, dtrad, flcur, ydir, nx, ny);
        }
    }
    qbin[g] = r;
}

// the boundary spectra at the end of sub-step sub (W3XYP3 3.c)
extern "C" __global__ void uq_boundary_f(double *q, const uint *bsea, const uint *ksea, const double *bb0, const double *bbn, const double *cl,
                                         const double *ptab, uint ik, uint ng, uint nbnd, uint sub, float dt0f, float dtnf, float dtgf)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * nbnd) return;
    uint th = g / nbnd, b = g - (size_t)th * nbnd;
    uint isp = ik * NTH + th;
    double nt = ptab[isp * 8u];
    if (!((double)sub < nt)) return;
    uint i = bsea[b];
    uint k = ksea[i];
    double dtn = (double)dtnf;
    double rd1 = (double)dt0f - (double)dtgf * (nt - (double)(sub + 1u)) / nt;
    double rd2 = 1.0;
    if (dtn > fl(0.001f)) {
        rd2 = fmin(1.0, fmax(0.0, rd1 / dtn));
        rd1 = 1.0 - rd2;
    } else {
        rd1 = 0.0;
    }
    size_t o = (size_t)b * NK * NTH + isp;
    q[(size_t)th * ng + k] = (rd1 * bb0[o] + rd2 * bbn[o]) * cl[i];
}

// adjoint of the boundary spectra: the cotangent at the boundary points goes
// to those of BBPI0 / CG and BBPIN / CG (bb0b, bbnb: added to; null: the
// boundary data do not depend on the state), then is zero (the boundary
// overwrites the points)
extern "C" __global__ void uq_boundary_adj(double *qb, const uint *bsea, const uint *ksea, double *bb0b, double *bbnb, const double *cl,
                                           const double *ptab, uint ik, uint ng, uint nbnd, uint sub, float dt0f, float dtnf, float dtgf)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * nbnd) return;
    uint th = g / nbnd, b = g - (size_t)th * nbnd;
    uint isp = ik * NTH + th;
    double nt = ptab[isp * 8u];
    if (!((double)sub < nt)) return;
    uint i = bsea[b];
    size_t k = (size_t)th * ng + ksea[i];
    if (bb0b != nullptr) {
        double dtn = (double)dtnf;
        double rd1 = (double)dt0f - (double)dtgf * (nt - (double)(sub + 1u)) / nt;
        double rd2 = 1.0;
        if (dtn > fl(0.001f)) {
            rd2 = fmin(1.0, fmax(0.0, rd1 / dtn));
            rd1 = 1.0 - rd2;
        } else {
            rd1 = 0.0;
        }
        size_t o = (size_t)b * NK * NTH + isp;
        double v = qb[k] * cl[i];
        bb0b[o] += rd1 * v;
        bbnb[o] += rd2 * v;
    }
    qb[k] = 0.0;
}

// VA = max(0, CG / CLATS Q) at MAPSTA > 0, Q at MAPSTA < 0 (values)
extern "C" __global__ void uq_scatter_f(const double *q, double *va, const double *cg, const double *cl, const uint *gfl, const uint *ksea, uint np,
                                        uint ik, uint ng)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * np) return;
    uint th = g / np, i = g - (size_t)th * np;
    uint k = ksea[i];
    double x = q[(size_t)th * ng + k];
    double c = cg[(size_t)(ik + 1) * np + i] / cl[i];
    va[((size_t)ik * np + i) * NTH + th] = ((gfl[k] >> 10u) & 1u) == 1u ? fmax(0.0, c * x) : x;
}

// adjoint of the scatter: the cotangent of Q at the sea points from that of
// VA (zero elsewhere: qb is cleared first), that of VA of frequency ik then
// zero (the scatter overwrites it)
extern "C" __global__ void uq_scatter_adj(const double *q, double *vb, double *qb, const double *cg, const double *cl, const uint *gfl,
                                          const uint *ksea, uint np, uint ik, uint ng)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * np) return;
    uint th = g / np, i = g - (size_t)th * np;
    uint k = ksea[i];
    size_t qi = (size_t)th * ng + k;
    double x = q[qi];
    double c = cg[(size_t)(ik + 1) * np + i] / cl[i];
    size_t o = ((size_t)ik * np + i) * NTH + th;
    double b = vb[o];
    qb[qi] = ((gfl[k] >> 10u) & 1u) == 1u ? (c * x > 0.0 ? c * b : 0.0) : b;
    vb[o] = 0.0;
}

// adjoint of the gather: VA's cotangent of frequency ik gets CLATS / CG
// times that of Q at its sea point
extern "C" __global__ void uq_gather_adj(const double *qb, double *vb, const double *cg, const double *cl, const uint *ksea, uint np, uint ik,
                                         uint ng)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t)NTH * np) return;
    uint th = g / np, i = g - (size_t)th * np;
    size_t o = ((size_t)ik * np + i) * NTH + th;
    vb[o] += qb[(size_t)th * ng + ksea[i]] / cg[(size_t)(ik + 1) * np + i] * cl[i];
}
