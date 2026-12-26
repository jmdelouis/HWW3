// The transpose of snl_gqm_pull (w3srce_gqm.cuh), by gathering too: every
// bin of F computes the cotangents it receives from the interactions where
// it is each of the six partners. The cotangents of an interaction are those
// of snl_gqm_adj (w3srce_adj1b.cuh), the AUX03 of WW3 in the diagonal
// included; the derivative of GQAMP and the frequency mask as there.
#if GQM_PULL
// the row of the cotangents of S and D of the partner row w: NK, a row of
// zeros, outside the spectrum (those rows receive nothing)
__device__ __forceinline__ uint gqm_rw(uint w) { return w - GQM_M < NK ? w - GQM_M : NK; }

// from vsb, vdb, adds the cotangents of a (ab) and returns (all threads) the
// cotangent of scale. tt, td: the sums left by snl_gqm_pull at the same
// state, of which S and D are GQAMP and scale times. Region reg: F over GQM_NR
// rows, then the cotangents w of S (unscaled) and v of D over NK + 1 rows,
// the last one zero. Scratch: sa (2 NK), g ((NK + GQM_M) NTH, any memory).
__device__ double snl_gqm_adj_pull(const double *gq, const uint *gqi, const double *sig, const double *a, const double *kb,
                                   const double *vsb, const double *vdb, double *ab, double *reg, double *sa, const double *tt,
                                   const double *td, double *g, double *red, double scale)
{
    const uint t = threadIdx.x, m = GQM_M, nx = (NK + GQM_M) * NTH;
    const uint nconf = gqi[0], cb = 8 + 2 * NK, kbase = cb + NK + 2 * GQM_M;
    double *f = reg, *w = f + GQM_NR * NTH, *v = w + (NK + 1) * NTH;
    double ampb = 0.0;
    for (uint i = t; i < GQM_NR * NTH; i += NU) {
        uint row = i / NTH, jt = i - row * NTH;
        double x = 0.0;
        if (row > 0) {
            uint ik = row - 1 < NK ? row - 1 : NK - 1;
            x = a[ik * NTH + jt] * sig[ik + 1] * TPI / kb[K_CG * NK + ik] * gq[cb + row - 1 + m];
        }
        f[i] = x;
    }
    for (uint i = t; i < NSPEC + NTH; i += NU) {
        double ws = 0.0, vv = 0.0;
        if (i < NSPEC) {
            uint ik = i / NTH;
            ws = vsb[i] * kb[K_CG * NK + ik] / (TPI * sig[ik + 1]);
            vv = vdb[i];
            // S and D linear in GQAMP
            ampb += ws * tt[i] + vv * td[i];
        }
        w[i] = ws;
        v[i] = vv;
    }
    for (uint i = t; i < nx; i += NU) g[i] = 0.0;
    __syncthreads();
    gqm_st(gq, f + NTH, NTH, sa);
    double accmax = 0.0;
    uint jmax = 0;
    for (uint jf = 0; jf < NK; jf++) {
        double x = sa[NK + jf];
        if (x > accmax) { accmax = x; jmax = jf; }
    }
    const double r0 = accmax / gq[2];
    const double amp = gq[4] * fmin(pow(fmax(r0, 1.0), gq[1]), gq[3]);
    const double damp = (r0 > 1.0 && pow(r0, gq[1]) < gq[3]) ? gq[4] * gq[1] * pow(r0, gq[1] - 1.0) / gq[2] : 0.0;
    const double fac = scale * amp;
    for (uint c = 0; c < nconf; c++) {
        const uint gb = kbase + 5 * c, ib = 2 + 13 * c;
        const double v1 = gq[gb], v2 = gq[gb + 1], v3 = gq[gb + 2], tpm = gq[gb + 3], tmp = gq[gb + 4];
        const uint o1 = gqi[ib], o2 = gqi[ib + 1], o3 = gqi[ib + 2];
        for (uint side = 0; side < 2; side++) {
            const uint r1 = gqi[ib + 3 + side], r2p = gqi[ib + 5 + 4 * side], r2m = gqi[ib + 6 + 4 * side];
            const uint r3p = gqi[ib + 7 + 4 * side], r3m = gqi[ib + 8 + 4 * side];
            const double ta = side == 0 ? tpm : tmp, tb = side == 0 ? tmp : tpm;
            for (uint i = t; i < nx; i += NU) {
                const uint k = i / NTH, j = i - k * NTH;
                double acc = 0.0;
                // the four rows and six directions of an interaction from its
                // source row s and direction q
#define GQM_AT(s, q)                                                                                                    \
    const uint q1 = (q) + r1 < NTH ? (q) + r1 : (q) + r1 - NTH;                                                          \
    const uint h1 = (s) + o1, h2 = (s) + o2, h3 = (s) + o3;                                                              \
    const uint x0 = (s) * NTH + (q), y0 = x0 + NTH, x1 = gqm_rw(h1) * NTH + q1, y1 = gqm_r(h1) * NTH + q1;
#define GQM_COL(q, r) ((q) + (r) < NTH ? (q) + (r) : (q) + (r) - NTH)
                if (k < NK && sa[k] != 0.0) {
                    // the bin as the own bin (its value enters linearly: not read)
                    GQM_AT(k, j)
                    const uint qa = GQM_COL(j, r2p), qb = GQM_COL(j, r3m), qc = GQM_COL(j, r2m), qd = GQM_COL(j, r3p);
                    const uint rf2 = gqm_r(h2) * NTH, rf3 = gqm_r(h3) * NTH, rw2 = gqm_rw(h2) * NTH, rw3 = gqm_rw(h3) * NTH;
                    const double p1 = f[y1], pa = f[rf2 + qa], pb = f[rf3 + qb], pc = f[rf2 + qc], pd = f[rf3 + qd];
                    const double q = w[x0] + w[x1];
                    const double ca = ta * (q - w[rw2 + qa] - w[rw3 + qb]), cc = tb * (q - w[rw2 + qc] - w[rw3 + qd]);
                    const double wa = pa * v3 + pb * v2, wc = pc * v3 + pd * v2;
                    acc += sa[k] * (ca * (pa * pb * v1 - p1 * wa) + cc * (pc * pd * v1 - p1 * wc) - v[x1] * (tpm * wa + tmp * wc)
                                    - tpm * (v[rw2 + qa] * (v1 * pb - p1 * v3) + v[rw3 + qb] * (v1 * pa - p1 * v2))
                                    - tmp * (v[rw2 + qc] * (v1 * pd - p1 * v3) + v[rw3 + qd] * (v1 * pc - p1 * v2)));
                }
                const uint s1 = k + m - o1, s2 = k + m - o2, s3 = k + m - o3;
                if (s1 < NK && sa[s1] != 0.0) {
                    // as the partner 1
                    const uint q0 = GQM_COL(j, NTH - r1);
                    GQM_AT(s1, q0)
                    const uint qa = GQM_COL(q0, r2p), qb = GQM_COL(q0, r3m), qc = GQM_COL(q0, r2m), qd = GQM_COL(q0, r3p);
                    const uint rf2 = gqm_r(h2) * NTH, rf3 = gqm_r(h3) * NTH, rw2 = gqm_rw(h2) * NTH, rw3 = gqm_rw(h3) * NTH;
                    const double p0 = f[y0], pa = f[rf2 + qa], pb = f[rf3 + qb], pc = f[rf2 + qc], pd = f[rf3 + qd];
                    const double q = w[x0] + w[x1];
                    const double ca = ta * (q - w[rw2 + qa] - w[rw3 + qb]), cc = tb * (q - w[rw2 + qc] - w[rw3 + qd]);
                    const double wa = pa * v3 + pb * v2, wc = pc * v3 + pd * v2;
                    acc += sa[s1] * (ca * (pa * pb - p0 * wa) + cc * (pc * pd - p0 * wc) - v[x0] * (tpm * wa + tmp * wc)
                                     - tpm * (v[rw2 + qa] * (pb - p0 * v3) + v[rw3 + qb] * (pa - p0 * v2))
                                     - tmp * (v[rw2 + qc] * (pd - p0 * v3) + v[rw3 + qd] * (pc - p0 * v2)));
                }
                if (s2 < NK && sa[s2] != 0.0) {
                    double e = 0.0;
                    {
                        // as the partner 2p, with 3m
                        const uint q0 = GQM_COL(j, NTH - r2p);
                        GQM_AT(s2, q0)
                        const uint qb = GQM_COL(q0, r3m), x2 = gqm_rw(h2) * NTH + j, x3 = gqm_rw(h3) * NTH + qb;
                        const double p0 = f[y0], p1 = f[y1], pb = f[gqm_r(h3) * NTH + qb], xx = p0 * v1 + p1;
                        e += ta * (w[x0] + w[x1] - w[x2] - w[x3]) * (pb * xx - p0 * p1 * v3) + tpm * v[x0] * (pb * v1 - p1 * v3)
                             + v[x1] * (tpm * (pb - p0 * v3) + tmp * pb) - tpm * v[x3] * xx;
                    }
                    {
                        // as the partner 2m, with 3p
                        const uint q0 = GQM_COL(j, NTH - r2m);
                        GQM_AT(s2, q0)
                        const uint qd = GQM_COL(q0, r3p), x2 = gqm_rw(h2) * NTH + j, x3 = gqm_rw(h3) * NTH + qd;
                        const double p0 = f[y0], p1 = f[y1], pd = f[gqm_r(h3) * NTH + qd], xx = p0 * v1 + p1;
                        e += tb * (w[x0] + w[x1] - w[x2] - w[x3]) * (pd * xx - p0 * p1 * v3)
                             + tmp * (v[x0] * (pd * v1 - p1 * v3) - v[x1] * p0 * v3 - v[x3] * xx);
                    }
                    acc += sa[s2] * e;
                }
                if (s3 < NK && sa[s3] != 0.0) {
                    double e = 0.0;
                    {
                        // as the partner 3m, with 2p
                        const uint q0 = GQM_COL(j, NTH - r3m);
                        GQM_AT(s3, q0)
                        const uint qa = GQM_COL(q0, r2p), x3 = gqm_rw(h3) * NTH + j, x2 = gqm_rw(h2) * NTH + qa;
                        const double p0 = f[y0], p1 = f[y1], pa = f[gqm_r(h2) * NTH + qa], xx = p0 * v1 + p1;
                        e += ta * (w[x0] + w[x1] - w[x2] - w[x3]) * (pa * xx - p0 * p1 * v2) + tpm * v[x0] * (pa * v1 - p1 * v2)
                             + v[x1] * (tpm * (pa - p0 * v2) + tmp * pa) - tpm * v[x2] * xx;
                    }
                    {
                        // as the partner 3p, with 2m
                        const uint q0 = GQM_COL(j, NTH - r3p);
                        GQM_AT(s3, q0)
                        const uint qc = GQM_COL(q0, r2m), x3 = gqm_rw(h3) * NTH + j, x2 = gqm_rw(h2) * NTH + qc;
                        const double p0 = f[y0], p1 = f[y1], pc = f[gqm_r(h2) * NTH + qc], xx = p0 * v1 + p1;
                        e += tb * (w[x0] + w[x1] - w[x2] - w[x3]) * (pc * xx - p0 * p1 * v2)
                             + tmp * (v[x0] * (pc * v1 - p1 * v2) - v[x1] * p0 * v2 - v[x2] * xx);
                    }
                    acc += sa[s3] * e;
                }
#undef GQM_AT
#undef GQM_COL
                g[i] += acc;
            }
        }
    }
    __syncthreads();
    // the rows of the tail are F_COEF times the last frequency
    for (uint is = t; is < NSPEC; is += NU) {
        const uint ik = is / NTH, th = is - ik * NTH;
        double x = g[is];
        if (ik == NK - 1)
            for (uint r = NK; r < NK + GQM_M; r++) x += g[r * NTH + th] * gq[cb + r + m];
        ab[is] += x * fac * sig[ik + 1] * TPI / kb[K_CG * NK + ik];
    }
    __syncthreads();
    // GQAMP: ACCMAX = the f^4 sum of the row jmax
    const double ampbt = block_sum(ampb, red);
    const double accb = scale * ampbt * damp;
    if (t < NTH && accb != 0.0) {
        double fr = gq[8 + jmax], f4 = fr * fr * fr * fr;
        ab[jmax * NTH + t] += accb * gq[5] * f4 * sig[jmax + 1] * TPI / kb[K_CG * NK + jmax];
    }
    __syncthreads();
    return amp * ampbt;
}
#endif
