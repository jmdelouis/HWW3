// The GQM by gathering in CUDA C: the loop of hww3_wave::srce_gqm's
// snl_gqm_pull for the value, and below its transpose (w3srce_gqm_adj.cuh,
// after the adjoint's helpers). Every bin computes the interactions it takes
// part in as each of the six partners, from arrays in shared memory alone:
// nothing is exchanged, so the loops over the configurations have no
// synchronisation. The sums are those of snl_gqm and snl_gqm_adj in another
// order (round-off).
//
// The arrays are in the region of the DIA's ue, b1, b2 (contiguous, NUE + 2
// NB1 values), free while the GQM runs; cuda_adj.rs checks that they fit
// (GQM_PULL = 1, GQM_M the margin M of the tables), otherwise the loops of
// w3srce.cuh and w3srce_adj1b.cuh are used. A partner row of number w (the
// source row plus the offset of the tables, w = M the first frequency) is
// the row gqm_r(w) of the spectrum F, whose row 0 is zero (the rows below
// the spectrum, of coefficient 0) and whose rows above NK are the tail.
#if GQM_PULL
#define GQM_NR (1u + NK + GQM_M)

__device__ __forceinline__ uint gqm_r(uint w) { return w < GQM_M ? 0u : w - GQM_M + 1u; }

// the f^4 sums (sa[NK + ik]) and the scaling of the rows (sa[ik]: TB_SCA,
// zero below the saturation threshold) from F over the rows f0, stride ld
__device__ void gqm_st(const double *gq, const double *f0, uint ld, double *sa)
{
    const uint t = threadIdx.x;
    if (t < NK) {
        double s = 0.0;
        for (uint jt = 0; jt < NTH; jt++) s += f0[t * ld + jt];
        double sume = s * gq[5], fr = gq[8 + t], f4 = fr * fr * fr * fr;
        sa[t] = sume * (f4 * fr) > gq[0] ? gq[8 + NK + t] : 0.0;
        sa[NK + t] = sume * f4;
    }
    __syncthreads();
}

// W3SNLGQM: scale S and scale D added to vs, vd, the sums S and D without
// scale and GQAMP left in tt and td (NSPEC each, any memory). reg: the
// region, F with its directions twice, then the 2 NK values of gqm_st.
__device__ void snl_gqm_pull(const double *gq, const uint *gqi, const double *sig, const double *a, const double *kb,
                             double *reg, double *tt, double *td, double *vs, double *vd, double scale)
{
    const uint t = threadIdx.x, n2 = 2 * NTH, m = GQM_M;
    const uint nconf = gqi[0], cb = 8 + 2 * NK, kbase = cb + NK + 2 * GQM_M;
    double *fx = reg, *sa = reg + GQM_NR * n2;
    for (uint i = t; i < GQM_NR * NTH; i += NU) {
        uint row = i / NTH, jt = i - row * NTH;
        double v = 0.0;
        if (row > 0) {
            uint ik = row - 1 < NK ? row - 1 : NK - 1;
            v = a[ik * NTH + jt] * sig[ik + 1] * TPI / kb[K_CG * NK + ik] * gq[cb + row - 1 + m];
        }
        fx[row * n2 + jt] = v;
        fx[row * n2 + NTH + jt] = v;
    }
    for (uint is = t; is < NSPEC; is += NU) { tt[is] = 0.0; td[is] = 0.0; }
    __syncthreads();
    gqm_st(gq, fx + n2, n2, sa);
    double accmax = 0.0;
    for (uint jf = 0; jf < NK; jf++) accmax = fmax(accmax, sa[NK + jf]);
    const double ampfac = gq[4] * fmin(pow(fmax(accmax / gq[2], 1.0), gq[1]), gq[3]);
    for (uint c = 0; c < nconf; c++) {
        const uint gb = kbase + 5 * c, ib = 2 + 13 * c;
        const double v1 = gq[gb], v2 = gq[gb + 1], v3 = gq[gb + 2], tpm = gq[gb + 3], tmp = gq[gb + 4];
        const uint o1 = gqi[ib], o2 = gqi[ib + 1], o3 = gqi[ib + 2];
        for (uint side = 0; side < 2; side++) {
            const uint r1 = gqi[ib + 3 + side], r2p = gqi[ib + 5 + 4 * side], r2m = gqi[ib + 6 + 4 * side];
            const uint r3p = gqi[ib + 7 + 4 * side], r3m = gqi[ib + 8 + 4 * side];
            // the coupling coefficients, swapped in the source for -Delta1
            const double ca = side == 0 ? tpm : tmp, cc = side == 0 ? tmp : tpm;
            // directions of the partners from the bin as 1, 2p, 2m, 3m, 3p
            const uint a0 = (NTH - r1) % NTH, a2p = (r2p + NTH - r1) % NTH, a2m = (r2m + NTH - r1) % NTH;
            const uint a3p = (r3p + NTH - r1) % NTH, a3m = (r3m + NTH - r1) % NTH;
            const uint b0 = (NTH - r2p) % NTH, b1 = (r1 + NTH - r2p) % NTH, b3 = (r3m + NTH - r2p) % NTH;
            const uint c0 = (NTH - r2m) % NTH, c1 = (r1 + NTH - r2m) % NTH, c3 = (r3p + NTH - r2m) % NTH;
            const uint d0 = (NTH - r3m) % NTH, d1 = (r1 + NTH - r3m) % NTH, d2 = (r2p + NTH - r3m) % NTH;
            const uint e0 = (NTH - r3p) % NTH, e1 = (r1 + NTH - r3p) % NTH, e2 = (r2m + NTH - r3p) % NTH;
            for (uint is = t; is < NSPEC; is += NU) {
                const uint k = is / NTH, j = is - k * NTH;
                const double x = fx[(k + 1) * n2 + j];
                double s = 0.0, d = 0.0;
                if (sa[k] != 0.0) {
                    const double *f1 = fx + gqm_r(k + o1) * n2 + j, *f2 = fx + gqm_r(k + o2) * n2 + j, *f3 = fx + gqm_r(k + o3) * n2 + j;
                    const double p1 = f1[r1], pa = f2[r2p], pc = f2[r2m], pd = f3[r3p], pb = f3[r3m];
                    const double xx = x * v1 + p1, pp = x * p1, pab = pa * pb, pcd = pc * pd;
                    const double wa = pa * v3 + pb * v2, wc = pc * v3 + pd * v2;
                    s += sa[k] * (ca * (pab * xx - pp * wa) + cc * (pcd * xx - pp * wc));
                    d += sa[k] * (tpm * (pab * v1 - p1 * wa) + tmp * (pcd * v1 - p1 * wc));
                }
                const uint s1 = k + m - o1, s2 = k + m - o2, s3 = k + m - o3;
                // as the partner 1 of the row s1
                if (s1 < NK && sa[s1] != 0.0) {
                    const double *f0 = fx + (s1 + 1) * n2 + j, *f2 = fx + gqm_r(s1 + o2) * n2 + j, *f3 = fx + gqm_r(s1 + o3) * n2 + j;
                    const double p0 = f0[a0], pa = f2[a2p], pc = f2[a2m], pd = f3[a3p], pb = f3[a3m];
                    const double xx = p0 * v1 + x, pp = p0 * x, pab = pa * pb, pcd = pc * pd;
                    const double wa = pa * v3 + pb * v2, wc = pc * v3 + pd * v2;
                    s += sa[s1] * (ca * (pab * xx - pp * wa) + cc * (pcd * xx - pp * wc));
                    // WW3 has AUX03 in the second term, not AUX05
                    d += sa[s1] * (tpm * (pab - p0 * wa) + tmp * (pab - p0 * wc));
                }
                // as the partners 2p and 2m of the row s2
                if (s2 < NK && sa[s2] != 0.0) {
                    const double *f0 = fx + (s2 + 1) * n2 + j, *f1 = fx + gqm_r(s2 + o1) * n2 + j, *f3 = fx + gqm_r(s2 + o3) * n2 + j;
                    const double p0 = f0[b0], p1 = f1[b1], p3 = f3[b3], m0 = f0[c0], m1 = f1[c1], m3 = f3[c3];
                    const double pp = p0 * p1, mm = m0 * m1;
                    const double dp = (p0 * v1 + p1) * p3 - pp * v3, dm = (m0 * v1 + m1) * m3 - mm * v3;
                    s -= sa[s2] * (ca * (x * dp - pp * p3 * v2) + cc * (x * dm - mm * m3 * v2));
                    d -= sa[s2] * (tpm * dp + tmp * dm);
                }
                // as the partners 3m and 3p of the row s3
                if (s3 < NK && sa[s3] != 0.0) {
                    const double *f0 = fx + (s3 + 1) * n2 + j, *f1 = fx + gqm_r(s3 + o1) * n2 + j, *f2 = fx + gqm_r(s3 + o2) * n2 + j;
                    const double m0 = f0[d0], m1 = f1[d1], m2 = f2[d2], p0 = f0[e0], p1 = f1[e1], p2 = f2[e2];
                    const double mm = m0 * m1, pp = p0 * p1;
                    const double dm = (m0 * v1 + m1) * m2 - mm * v2, dp = (p0 * v1 + p1) * p2 - pp * v2;
                    s -= sa[s3] * (ca * (x * dm - mm * m2 * v3) + cc * (x * dp - pp * p2 * v3));
                    d -= sa[s3] * (tpm * dm + tmp * dp);
                }
                tt[is] += s;
                td[is] += d;
            }
        }
    }
    __syncthreads();
    for (uint is = t; is < NSPEC; is += NU) {
        uint ik = is / NTH;
        vs[is] += scale * (tt[is] * ampfac * kb[K_CG * NK + ik] / (TPI * sig[ik + 1]));
        vd[is] += scale * (td[is] * ampfac);
    }
    __syncthreads();
}
#endif
