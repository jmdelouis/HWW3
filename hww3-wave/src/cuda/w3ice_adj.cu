// Milestone M4: the adjoint of the ice step and the reflection of W3SRCE
// after the dynamic loop (W3SIS2, W3SIC2 and the implicit update where the
// ice concentration is positive, then SPEC + DTG VREF of W3SREF), the
// transpose of hww3_wave::srce_ice::ice_ref_tl in double precision.
//
// One block of NU threads per node. The values are recomputed from the
// spectrum before the step (as the value kernel computes them, keeping what
// the transpose needs in shared memory), then the cotangent of the spectrum
// after the step and that of the floe diameter ICEF after it become those
// before it. The discrete choices are those of the tangent: the branch
// taken by the values, with its derivative.
//
// Defines: NK, NTH, NU (a power of two at least NK and NTH), ICE and REFL
// (0 or 1: the parts that run), NFW (length of the friction-factor table),
// and the slots P_* of the parameters and T_* of the per-frequency tables of
// srce_ice.rs.

typedef unsigned int uint;

#define NSPEC (NK * NTH)
// bins per thread
#define BPT ((NSPEC + NU - 1) / NU)

// per-frequency slots of the shared kb (values, then cotangents)
#define Q_WN 0
#define Q_CG 1
#define Q_WLG 2
#define Q_R 3
#define Q_SUMA 4
#define Q_CS 5
#define Q_QCS 6
#define Q_CURV 7
#define Q_VDIR 8
#define Q_CV 9
#define Q_BRK 10
#define Q_VDIR2 11
#define Q_CV2C 12
#define Q_CV2D 13
#define Q_SMD 14
#define Q_CSMD 15
#define Q_ATT 16
#define Q_SCF 17
#define Q_ISO 18
#define Q_EBR 19
#define Q_VDIRB 20
#define Q_VDIR2B 21
#define Q_SMDB 22
#define Q_PTB 23
#define Q_PVB 24
#define Q_DTB 25
#define Q_EBB 26
#define Q_CURVB 27
#define Q_CSB 28
#define Q_X1 29
#define Q_X2 30
#define Q_X3 31
#define Q_R1B 32
#define NKA 33

// scalar slots of the shared sc
#define S_DMAX 0
#define S_MODE 1
#define S_IKB 2
#define S_IKP 3
#define S_IKM 4
#define S_PTURB 5
#define S_PVISC 6
#define S_DTURB 7
#define S_AORBS 8
#define S_UORBS 9
#define S_AORB 10
#define S_UORB 11
#define S_TH 12
#define S_XI 13
#define S_FW 14
#define S_AOK 15
#define S_EMEANA 16
#define S_FMEANA 17
#define S_RAMP0 18
#define S_FMS 19
#define S_MX 20
#define S_FM0 21
#define S_EMB 22
#define S_DFSB 23
#define S_PASS 24
#define NS 32

#define KB(s, k) kb[(s) * NK + (k)]

// shared memory of a block (doubles)
#define SMEM_DOUBLES (3 * NSPEC + NKA * NK + NS + NU + 1)

__device__ __forceinline__ double pow4d(double x)
{
    double x2 = x * x;
    return x2 * x2;
}

// |i - j| mod n for direction indices
__device__ __forceinline__ uint dmodu(uint i, uint j, uint n)
{
    uint d = i >= j ? i - j : j - i;
    return d % n;
}

// sum over the block in a fixed order (all threads get the result)
__device__ double block_sum_i(double v, double *red)
{
    const uint t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    if (t == 0) {
        double s = 0.0;
        for (uint j = 0; j < NU; j++) s += red[j];
        red[NU] = s;
    }
    __syncthreads();
    double s = red[NU];
    __syncthreads();
    return s;
}

// W3FSD_DAVE
__device__ double fsd_dave(const double *par, double dmin, double dmax)
{
    double gam = par[P_GAM];
    double dmaxl = fmax(dmin * par[P_C + 7], dmax);
    double r = dmaxl;
    if (dmin != 0.0)
        r = gam / (gam - 1.0) * ((pow(dmaxl, -gam + 1.0) - pow(dmin, -gam + 1.0)) / (pow(dmaxl, -gam) - pow(dmin, -gam)));
    return r;
}

// derivative of W3FSD_DAVE in dmax (one-sided at the floor 1.01 dmin)
__device__ double fsd_dave_d1(const double *par, double dmin, double dmax)
{
    double gam = par[P_GAM];
    double lo = dmin * par[P_C + 7];
    double dmaxl = fmax(lo, dmax);
    double ddl = dmax > lo ? 1.0 : 0.0;
    double r = ddl;
    if (dmin != 0.0) {
        double nn = pow(dmaxl, -gam + 1.0) - pow(dmin, -gam + 1.0);
        double dd = pow(dmaxl, -gam) - pow(dmin, -gam);
        double dnn = (-gam + 1.0) * pow(dmaxl, -gam) * ddl;
        double ddd = -gam * pow(dmaxl, -gam - 1.0) * ddl;
        r = gam / (gam - 1.0) * ((dnn * dd - nn * ddd) / (dd * dd));
    }
    return r;
}

// the table interpolation of WW3 (index MIN(SIZE - 1, INT(x)), weight
// clipped at 1) and its slope (zero beyond the last node)
__device__ double table_i(const double *tab, uint n, double x)
{
    uint size = n - 1;
    uint xi = (uint)fmax(trunc(x), 0.0);
    uint ind = xi < size - 1 ? xi : size - 1;
    double deli1 = fmin(1.0, x - (double)ind);
    return tab[ind] * (1.0 - deli1) + tab[ind + 1] * deli1;
}

__device__ double table_slope(const double *tab, uint n, double x)
{
    uint size = n - 1;
    uint xi = (uint)fmax(trunc(x), 0.0);
    uint ind = xi < size - 1 ? xi : size - 1;
    double f = x - (double)ind;
    return f < 1.0 ? tab[ind + 1] - tab[ind] : 0.0;
}

// the ramp max(c (log10 MICHEFAC + 4.5) + 1.5 MICHEFAC, 0.005) of W3SREF:
// its derivative in EMEANA (ca) and FMEANA (cb), the slope fixed
__device__ void miche_coef(const double *par, double c, double slope, double emeana, double fmeana, double *ca, double *cb)
{
    double g = par[P_GRAV];
    double em = fmax(emeana, par[P_C + 2]);
    double fe = emeana > par[P_C + 2] ? 1.0 : 0.0;
    double fm = fmax(fmeana, par[P_C + 4]);
    double ff = fmeana > par[P_C + 4] ? 1.0 : 0.0;
    double m = par[P_C + 2] * g * g * (pow4d(slope) * slope) / (em * pow4d(fm));
    double inner = c * (log(m) * par[P_INVLN10] + 4.5) + 1.5 * m;
    double k = inner > par[P_C + 3] ? (c * par[P_INVLN10] / m + 1.5) : 0.0;
    *ca = -k * m * fe / em;
    *cb = -k * m * 4.0 * ff / fm;
}

// the value of that ramp
__device__ double miche_ramp(const double *par, double c, double slope, double emeana, double fmeana)
{
    double g = par[P_GRAV];
    double fm = fmax(fmeana, par[P_C + 4]);
    double m = par[P_C + 2] * g * g * (pow4d(slope) * slope) / (fmax(emeana, par[P_C + 2]) * pow4d(fm));
    return fmax(c * (log(m) * par[P_INVLN10] + 4.5) + 1.5 * m, par[P_C + 3]);
}

// derivative of the frequency factor max(0.75 TPI FMEANA / sig, 1)^REFPARS(10)
// in FMEANA (zero on the floor 1)
__device__ double rampf_c(const double *par, double fmeana, double sig)
{
    double c = par[P_C + 6] * par[P_TPI];
    double q = c * fmeana / sig;
    double p = par[P_REF + 9];
    return q > 1.0 ? p * pow(q, p - 1.0) * (c / sig) : 0.0;
}

// va: spectra before the step [(ik np + i) nth + th]; vb: cotangent of the
// spectra after the step, replaced by that before it; icef: ICEF before the
// step; icefb: cotangent of ICEF after the step, replaced by that before it
// (ICE only); the other arguments as for srce_ice::ice_ref.
extern "C" __global__ void __launch_bounds__(NU) ice_ref_adj(const double *__restrict__ va, double *__restrict__ vb,
    const double *__restrict__ wn, const double *__restrict__ cg, const double *__restrict__ icec, const double *__restrict__ icef,
    double *__restrict__ icefb, const double *__restrict__ reflc, const uint *__restrict__ refld, const double *__restrict__ delx,
    const double *__restrict__ dely, const double *__restrict__ trnx, const double *__restrict__ trny, const double *__restrict__ berg,
    const uint *__restrict__ nflag, const double *__restrict__ par, const double *__restrict__ ktab, const double *__restrict__ rsig,
    const double *__restrict__ recos, const double *__restrict__ resin, const double *__restrict__ idave,
    const double *__restrict__ fwtab, double dtg, uint np)
{
    extern __shared__ double sm[];
    double *a0 = sm;
    double *a2 = a0 + NSPEC;
    double *gb = a2 + NSPEC;
    double *kb = gb + NSPEC;
    double *sc = kb + NKA * NK;
    double *red = sc + NS;
    (void)red;
    const uint i = blockIdx.x;
    const uint t = threadIdx.x;
    if (i >= np || (nflag[i] & 4u) == 0u) return;
    const double tpi = par[P_TPI];
    for (uint is = t; is < NSPEC; is += NU) {
        uint ik = is / NTH, th = is - ik * NTH;
        size_t g = ((size_t)ik * np + i) * NTH + th;
        a0[is] = va[g];
        a2[is] = a0[is];
        gb[is] = vb[g];
    }
    if (t < NK) {
        KB(Q_WN, t) = wn[(size_t)(t + 1) * np + i];
        KB(Q_CG, t) = cg[(size_t)(t + 1) * np + i];
    }
    __syncthreads();
#if ICE
    const double cice = icec[i];
    const double icef0 = icef[i];
    const bool iced = cice > 0.0;
    const uint nsum = (uint)par[P_NSUM];
    if (iced) {
        // W3SIS2, 1-3: scattering coefficient and R per frequency
        if (t < NK) {
            double w = KB(Q_WN, t), c = KB(Q_CG, t);
            double suma = 0.0;
            for (uint th = 0; th < NTH; th++) suma += a0[t * NTH + th];
            double dmax = icef0;
            double icedave = dmax, gd = 1.0;
            if (dmax > 500.0) {
                icedave = dmax;
            } else if (par[P_IS2 + 8] > 0.0) {
                uint ir = (uint)trunc(dmax + 0.5);
                ir = ir < 1u ? 1u : ir;
                icedave = idave[ir - 1u];
                gd = 0.0;
            } else if (par[P_IS2 + 13] * (tpi / w) < dmax) {
                icedave = fsd_dave(par, (tpi / w) * par[P_IS2 + 13], dmax);
                gd = fsd_dave_d1(par, (tpi / w) * par[P_IS2 + 13], dmax);
            }
            double cg_eff = cice * c + (1.0 - cice) * c;
            double alpha = -1.0 * (ktab[T_ALPH * NK + t] / icedave + 0.0) * cice;
            double alphad = ktab[T_ALPH * NK + t] / (icedave * icedave) * gd * cice;
            alpha = par[P_IS2 + 0] * alpha - ktab[T_SQ * NK + t];
            alphad *= par[P_IS2 + 0];
            if (par[P_IS2 + 10] > 0.0) {
                double lo = par[P_C + 8], hi = par[P_C + 9];
                if (cice < lo) {
                    alpha = 0.0;
                    alphad = 0.0;
                }
                if (cice > hi) {
                    alpha = 0.0;
                    alphad = 0.0;
                }
                if (cice >= lo && cice <= hi) {
                    alpha *= (cice - lo) * (hi - cice);
                    alphad *= (cice - lo) * (hi - cice);
                }
            }
            KB(Q_VDIR, t) = alpha * cice * cg_eff;
            KB(Q_CV, t) = alphad * cice * cg_eff;
            double wlg = tpi / w;
            double r = 1.0 + par[P_RC] * pow4d(par[P_PI] / wlg);
            double p4 = pow4d(2.0 * par[P_PI] / wlg);
            double sume = suma * ktab[T_DDEN * NK + t] / c / (r * 1.0);
            KB(Q_CS, t) = sume * p4;
            KB(Q_QCS, t) = ktab[T_DDEN * NK + t] / c / (r * 1.0) * p4;
            KB(Q_WLG, t) = wlg;
            KB(Q_R, t) = r;
            KB(Q_SUMA, t) = suma;
        }
        __syncthreads();
        // curvature summed over the window of NSUM frequencies
        if (t < NK) {
            uint lo = t >= nsum ? t - nsum : 0u;
            uint hi = t + nsum < NK - 1 ? t + nsum : NK - 1;
            double s = 0.0;
            for (uint j = 0; j < NK; j++)
                if (j >= lo && j <= hi) s += KB(Q_CS, j);
            KB(Q_CURV, t) = s;
        }
        __syncthreads();
        // 4. floe size and break-up (mode 0: DMAX = ICEF, 1: a constant,
        // 2: the weighted average around IKBREAK)
        if (t == 0) {
            double dmax = icef0;
            int mode = 0;
            uint ikb = 0, ikp = 0, ikm = 0;
            if (par[P_IS2 + 9] < 0.5) {
                dmax = par[P_ICEDMAX];
                mode = 1;
            }
            if (par[P_IS2 + 2] > 0.5) {
                double dff = par[P_DFF];
                double icedmin = par[P_ICEDMIN];
                uint ikbreak = 0;
                bool brk = false;
                for (uint ik = 0; ik < NK; ik++) {
                    double strain = KB(Q_CURV, ik) * par[P_CTS];
                    double bw = 0.0;
                    if (dff < dmax) {
                        double wamp = par[P_IS2 + 16] * sqrt(strain);
                        if (par[P_IS2 + 8] == 0.0) icedmin = (tpi / KB(Q_WN, ik)) * par[P_IS2 + 13];
                        double hw = KB(Q_WLG, ik) / 2.0;
                        if (wamp > par[P_STRC] && hw > icedmin && hw < dmax && hw > dff) {
                            bw = 1.0;
                            ikbreak = ik;
                            brk = true;
                        }
                    }
                    KB(Q_BRK, ik) = bw;
                }
                if (brk) {
                    uint lo = ikbreak >= nsum ? ikbreak - nsum : 0u;
                    uint hi = ikbreak;
                    for (uint ik = 0; ik < NK; ik++) {
                        if (ik >= lo && ik <= hi) {
                            if (KB(Q_CS, ik) >= KB(Q_CS, ikbreak) && dmax >= KB(Q_WLG, ik) / 2.0) ikbreak = ik;
                        }
                    }
                    dmax = KB(Q_WLG, ikbreak) / 2.0;
                    mode = 1;
                    uint ip = ikbreak + 1 < NK - 1 ? ikbreak + 1 : NK - 1;
                    uint im = ikbreak >= 1 ? ikbreak - 1 : 0u;
                    if (KB(Q_BRK, ip) > 0.0 && KB(Q_BRK, im) > 0.0) {
                        double cs0 = KB(Q_CS, ikbreak), csp = KB(Q_CS, ip), csm = KB(Q_CS, im);
                        double w0 = KB(Q_WLG, ikbreak), wp = KB(Q_WLG, ip), wm = KB(Q_WLG, im);
                        dmax = (w0 * cs0 + wp * csp + wm * csm) / (2.0 * (cs0 + csm + csp));
                        mode = 2;
                    }
                    ikb = ikbreak;
                    ikp = ip;
                    ikm = im;
                }
            }
            sc[S_DMAX] = dmax;
            sc[S_MODE] = (double)mode;
            sc[S_IKB] = (double)ikb;
            sc[S_IKP] = (double)ikp;
            sc[S_IKM] = (double)ikm;
        }
        __syncthreads();
        // 5. dissipation (VDIR2) and the floe factor of W3SIC2 (ICEF after
        // the break-up equals DMAX), with their derivatives
        if (t < NK) {
            double dmax = sc[S_DMAX];
            double wlg = KB(Q_WLG, t), r = KB(Q_R, t);
            double v = 0.0, cc = 0.0, cd = 0.0;
            if (par[P_IS2 + 11] > 0.0) {
                if (par[P_IS2 + 13] * wlg < dmax) {
                    double x = (dmax - par[P_IS2 + 13] * wlg) / (dmax * par[P_IS2 + 12]);
                    double xd = (1.0 - x * par[P_IS2 + 12]) / (dmax * par[P_IS2 + 12]);
                    double smoothd = tanh((dmax - par[P_IS2 + 13] * wlg) / (dmax * par[P_IS2 + 12]));
                    double sdd = (1.0 - smoothd * smoothd) * xd;
                    if (par[P_IS2 + 22] <= 0.5) {
                        double f = pow(2.0 * par[P_PI] / wlg, par[P_IS2 + 14] + 1.0) / (1.0 * r * r);
                        v = par[P_CREEP] * 4.0 * KB(Q_CURV, t) * pow(2.0 * par[P_PI] / wlg, par[P_IS2 + 14] + 1.0) / (1.0 * r * r) * smoothd;
                        cc = par[P_CREEP] * 4.0 * smoothd * f;
                        cd = par[P_CREEP] * 4.0 * KB(Q_CURV, t) * sdd * f;
                    } else {
                        v = ktab[T_ANEL * NK + t] * pow4d(KB(Q_WN, t)) * smoothd / (r * r * 1.0);
                        cd = ktab[T_ANEL * NK + t] * pow4d(KB(Q_WN, t)) * sdd / (r * r * 1.0);
                    }
                }
            }
            KB(Q_VDIR2, t) = v;
            KB(Q_CV2C, t) = cc;
            KB(Q_CV2D, t) = cd;
            double smd = 1.0, csmd = 0.0;
            if (par[P_IC2 + 7] > 0.0) {
                double nf = dmax;
                double wlgr = tpi / KB(Q_WN, t);
                double y = (nf - par[P_IC2 + 7] * wlgr) / (nf * 0.5);
                double yd = (1.0 - y * 0.5) / (nf * 0.5);
                double th_ = tanh((nf - par[P_IC2 + 7] * wlgr) / (nf * 0.5));
                double x = 0.5 * (1.0 + th_);
                double xd = 0.5 * (1.0 - th_ * th_) * yd;
                smd = x * x;
                csmd = 2.0 * x * xd;
            }
            KB(Q_SMD, t) = smd;
            KB(Q_CSMD, t) = csmd;
        }
        __syncthreads();
        // W3SIC2: orbital velocity and amplitude
        if (t == 0) {
            double pturb = 0.0, pvisc = 1.0, dturb = 0.0;
            if (par[P_IC2 + 1] > 0.0) {
                double uorb = 0.0, aorb = 0.0;
                for (uint ik = 0; ik < NK; ik++) {
                    double eb = KB(Q_SUMA, ik), smd = KB(Q_SMD, ik);
                    double sg = ktab[T_SIG * NK + ik], dd = ktab[T_DDEN * NK + ik];
                    double c = KB(Q_CG, ik), r = KB(Q_R, ik);
                    if (r > 1.0) {
                        uorb += eb * smd * sg * sg * dd / c / (r * c / c);
                        aorb += eb * smd * dd / c / (r * c / c);
                    } else {
                        uorb += eb * smd * sg * sg * dd / c;
                        aorb += eb * smd * dd / c;
                    }
                }
                sc[S_AORBS] = aorb;
                sc[S_UORBS] = uorb;
                aorb = 2.0 * sqrt(aorb);
                uorb = 2.0 * sqrt(uorb);
                double re = uorb * aorb / par[P_VISCM];
                double th_ = tanh((re - par[P_IC2 + 3]) / par[P_IC2 + 4]);
                double smooth = 0.5 * th_;
                pturb = 0.5 + smooth;
                pvisc = 0.5 - smooth;
                double xi = (log(fmax(aorb / par[P_IC2 + 2], 3.0)) * par[P_INVLN10] - par[P_ABMIN]) / par[P_DELAB];
                double fw = table_i(fwtab, NFW, xi);
                dturb = par[P_IC2 + 1] * fw * uorb / par[P_GRAV];
                sc[S_AORB] = aorb;
                sc[S_UORB] = uorb;
                sc[S_TH] = th_;
                sc[S_XI] = xi;
                sc[S_FW] = fw;
                sc[S_AOK] = aorb / par[P_IC2 + 2] > 3.0 ? 1.0 : 0.0;
            }
            sc[S_PTURB] = pturb;
            sc[S_PVISC] = pvisc;
            sc[S_DTURB] = dturb;
        }
        __syncthreads();
        // 10.1 attenuation and isotropic scattering of band t
        if (t < NK) {
            double sg = ktab[T_SIG * NK + t];
            double vdic = 0.0;
            if (par[P_NOICE] == 0.0) {
                double dvisc = par[P_IC2 + 5] * KB(Q_WN, t) * sqrt(par[P_VISCM] * sg / 2.0);
                vdic = -1.0 * (sc[S_PTURB] * fmax(sc[S_DTURB] * sg * sg, dvisc) + sc[S_PVISC] * dvisc) * KB(Q_SMD, t);
            }
            double vdir = KB(Q_VDIR, t);
            double att = exp(cice * vdic * dtg);
            att *= exp(cice * KB(Q_VDIR2, t) * dtg);
            if (par[P_IS2 + 1] == 0.0) att *= exp(cice * vdir * dtg);
            for (uint th = 0; th < NTH; th++) a2[t * NTH + th] = att * a0[t * NTH + th];
            double scf = 1.0, iso = 0.0;
            if (par[P_IS2 + 1] >= 0.0) {
                scf = exp(vdir * par[P_IS2 + 1] * dtg);
                double s = 0.0;
                for (uint th = 0; th < NTH; th++) s += a2[t * NTH + th];
                iso = s / (double)NTH;
                for (uint th = 0; th < NTH; th++) {
                    double x = a2[t * NTH + th];
                    a2[t * NTH + th] = iso + (x - iso) * scf;
                }
            }
            KB(Q_ATT, t) = att;
            KB(Q_SCF, t) = scf;
            KB(Q_ISO, t) = iso;
        }
        __syncthreads();
    }
#endif
#if REFL
    // W3SREF on the spectra after the ice step (a2)
    const double lc0 = reflc[4 * i], lc1 = reflc[4 * i + 1], lc3 = reflc[4 * i + 3], bg = berg[i];
    const bool called = lc0 > 0.0 || lc1 > 0.0 || (lc3 > 0.0 && bg > 0.0);
    if (called) {
        if (t < NK) {
            double eb = 0.0;
            for (uint th = 0; th < NTH; th++) eb += a2[t * NTH + th];
            KB(Q_EBR, t) = eb * ktab[T_RDDEN * NK + t] / KB(Q_CG, t);
        }
        __syncthreads();
        if (t == 0) {
            double emeana = 0.0, fms = 0.0;
            for (uint ik = 0; ik < NK; ik++) {
                double eb = KB(Q_EBR, ik);
                emeana += eb;
                fms += eb / rsig[ik + 1];
            }
            double mx = fmax(fms, par[P_C + 5]);
            double fm0 = par[P_TPIINV] * (emeana / fmax(fms, par[P_C + 5]));
            double fmeana = fmax(fm0, rsig[1]);
            double ramp0 = 1.0;
            if (par[P_REF + 5] > 0.0) {
                // fmax() also takes 0.001 for a NaN slope
                double slope = fmax(reflc[4 * i + 2], par[P_C + 4]);
                ramp0 = miche_ramp(par, par[P_C], slope, emeana, fmeana);
            }
            sc[S_EMEANA] = emeana;
            sc[S_FMEANA] = fmeana;
            sc[S_RAMP0] = ramp0;
            sc[S_FMS] = fms;
            sc[S_MX] = mx;
            sc[S_FM0] = fm0;
        }
        __syncthreads();
        const double fmeana = sc[S_FMEANA], emeana = sc[S_EMEANA], ramp0 = sc[S_RAMP0];
        const double dx = delx[i], dy = dely[i], tx = trnx[i], ty = trny[i];
        const uint r1d = refld[6 * i], rd2 = refld[6 * i + 1];
        const double rd3 = (double)refld[6 * i + 2], rd4 = (double)refld[6 * i + 3];
        const uint rd5 = refld[6 * i + 4], rd6 = refld[6 * i + 5];
        const uint nrs = (uint)par[P_NRS];
        const bool diff = (par[P_REF + 1] > 0.0 && tx + ty < 2.0) || (par[P_REF + 3] > 0.0 && bg > 0.0);
        // the ramps of the diffuse reflection (the same for every frequency)
        const double sigk = rsig[NK + 1];
        double ramp2 = ramp0 * lc1, ramp4 = ramp0 * lc3;
        if (par[P_REF + 5] > 0.0) {
            double rf = pow(fmax(par[P_C + 6] * tpi * fmeana / sigk, 1.0), par[P_REF + 9]);
            ramp2 = fmin(par[P_REF + 8], lc1 * (rf * ramp0));
            double ramp0b = miche_ramp(par, par[P_C + 1], fmax(lc3, par[P_C + 4]), emeana, fmeana);
            ramp4 = fmin(par[P_REF + 8], rf * ramp0b);
        }
        const double ex = fmax(fmin(1.0 - exp(-bg * dx * par[P_C + 2]), 1.0), 0.0);
        const double ey = fmax(fmin(1.0 - exp(-bg * dy * par[P_C + 2]), 1.0), 0.0);
        const double fx = fmax(fmin(1.0 - tx, 1.0), 0.0);
        const double fy = fmax(fmin(1.0 - ty, 1.0), 0.0);
        const double r2x = ramp2 * par[P_REF + 1] * fx + ramp4 * par[P_REF + 3] * ex;
        const double r2y = ramp2 * par[P_REF + 1] * fy + ramp4 * par[P_REF + 3] * ey;
        // the transpose of SPEC + DTG VREF at fixed ramps, gathered on the
        // bin (ik, th1) of the spectrum it reads; the cotangents of the
        // ramps by bin
        double p2 = 0.0, p4 = 0.0;
        double loc[BPT], ploc[BPT];
#pragma unroll
        for (uint rr = 0; rr < BPT; rr++) {
            uint is = rr * NU + t;
            loc[rr] = 0.0;
            ploc[rr] = 0.0;
            if (is < NSPEC) {
                uint ik = is / NTH, th1 = is - ik * NTH;
                uint ith = th1 + 1u;
                double a1v = a2[is];
                double cgk = KB(Q_CG, ik);
                double accs = 0.0, accx = 0.0, accy = 0.0, ramp1 = 0.0;
                if (lc0 > 0.0) {
                    ramp1 = ramp0 * lc0;
                    if (par[P_REF + 5] > 0.0) {
                        double rf = pow(fmax(par[P_C + 6] * tpi * fmeana / rsig[ik + 1], 1.0), par[P_REF + 9]);
                        ramp1 = fmin(par[P_REF + 8], lc0 * (rf * ramp0));
                    }
                    double r1 = recos[dmodu(ith, r1d, NTH)];
                    double r2 = ramp1 * a1v;
                    if (r1 > 0.0 && r2 > 0.0) {
                        uint ith3 = 1u + (NTH / 2u + NTH + 2u * r1d - ith - 1u) % NTH;
                        for (uint th = 0; th < NTH; th++) {
                            uint ith2 = th + 1u;
                            double r3 = recos[dmodu(ith2, r1d, NTH)];
                            if (r3 < 0.0) {
                                double r4 = recos[dmodu(ith2, ith3, NTH)];
                                if (r4 > 0.0) {
                                    uint ith2x = 1u + (NTH + ith2 - rd5 - 1u) % NTH;
                                    uint ith2y = 1u + (NTH + ith2 - rd6 - 1u) % NTH;
                                    double cx = fabs(recos[ith2x - 1u] / dx);
                                    double cy = fabs(resin[ith2y - 1u] / dy);
                                    double gf = 0.0;
                                    if (rd2 == 0u) {
                                        gf = par[P_FAC1];
                                    } else if (rd2 == 1u) {
                                        gf = fabs(r4) * par[P_FAC2];
                                    } else if (rd2 == 2u) {
                                        double r4n = 1.0;
                                        for (uint k = 0; k < nrs; k++) r4n *= r4;
                                        gf = r4n * par[P_FAC3];
                                    }
                                    accs += gb[ik * NTH + th] * (rd3 * cx + rd4 * cy) * gf;
                                }
                            }
                        }
                    }
                }
                if (diff && a1v > 0.0) {
                    for (uint th = 0; th < NTH; th++) {
                        double r3 = recos[(NTH + th + 1u - ith) % NTH];
                        if (r3 < 0.0) {
                            double g = gb[ik * NTH + th];
                            accx += g * fabs(recos[th] / dx);
                            accy += g * fabs(resin[th] / dy);
                        }
                    }
                }
                loc[rr] = gb[is] + dtg * cgk * (ramp1 * accs + par[P_FAC1] * (r2x * accx + r2y * accy));
                ploc[rr] = dtg * cgk * accs * a1v;
                p2 += dtg * cgk * par[P_FAC1] * a1v * par[P_REF + 1] * (fx * accx + fy * accy);
                p4 += dtg * cgk * par[P_FAC1] * a1v * par[P_REF + 3] * (ex * accx + ey * accy);
            }
        }
        __syncthreads();
#pragma unroll
        for (uint rr = 0; rr < BPT; rr++) {
            uint is = rr * NU + t;
            if (is < NSPEC) {
                gb[is] = loc[rr];
                a2[is] = ploc[rr];
            }
        }
        p2 = block_sum_i(p2, red);
        p4 = block_sum_i(p4, red);
        if (t < NK) {
            double s = 0.0;
            for (uint th = 0; th < NTH; th++) s += a2[t * NTH + th];
            KB(Q_R1B, t) = s;
        }
        __syncthreads();
        // the ramps, RAMP0, FMEANA and EMEANA back to the energies by band
        if (t == 0) {
            double fmb = 0.0, emb = 0.0, r0b = 0.0;
            if (lc0 > 0.0) {
                for (uint ik = 0; ik < NK; ik++) {
                    double r1b = KB(Q_R1B, ik);
                    if (par[P_REF + 5] > 0.0) {
                        double sg = rsig[ik + 1];
                        double rf = pow(fmax(par[P_C + 6] * tpi * fmeana / sg, 1.0), par[P_REF + 9]);
                        if (lc0 * (rf * ramp0) < par[P_REF + 8]) {
                            fmb += r1b * lc0 * rampf_c(par, fmeana, sg) * ramp0;
                            r0b += r1b * lc0 * rf;
                        }
                    } else {
                        r0b += r1b * lc0;
                    }
                }
            }
            if (diff) {
                if (par[P_REF + 5] > 0.0) {
                    double rf = pow(fmax(par[P_C + 6] * tpi * fmeana / sigk, 1.0), par[P_REF + 9]);
                    double rfc = rampf_c(par, fmeana, sigk);
                    if (lc1 * (rf * ramp0) < par[P_REF + 8]) {
                        fmb += p2 * lc1 * rfc * ramp0;
                        r0b += p2 * lc1 * rf;
                    }
                    double slope = fmax(lc3, par[P_C + 4]);
                    double ramp0b = miche_ramp(par, par[P_C + 1], slope, emeana, fmeana);
                    double ca, cb;
                    miche_coef(par, par[P_C + 1], slope, emeana, fmeana, &ca, &cb);
                    if (rf * ramp0b < par[P_REF + 8]) {
                        fmb += p4 * (rfc * ramp0b + rf * cb);
                        emb += p4 * rf * ca;
                    }
                } else {
                    r0b += p2 * lc1 + p4 * lc3;
                }
            }
            if (par[P_REF + 5] > 0.0) {
                double ca, cb;
                miche_coef(par, par[P_C], fmax(reflc[4 * i + 2], par[P_C + 4]), emeana, fmeana, &ca, &cb);
                emb += r0b * ca;
                fmb += r0b * cb;
            }
            // FMEANA = max(TPIINV EMEANA / max(sum EB / SIG, 1e-7), SIG(1))
            double fmb2 = sc[S_FM0] > rsig[1] ? fmb * par[P_TPIINV] : 0.0;
            double mx = sc[S_MX];
            emb += fmb2 / mx;
            double dmxb = -fmb2 * emeana / (mx * mx);
            sc[S_EMB] = emb;
            sc[S_DFSB] = sc[S_FMS] > par[P_C + 5] ? dmxb : 0.0;
        }
        __syncthreads();
        if (t < NK) {
            double e = (sc[S_EMB] + sc[S_DFSB] / rsig[t + 1]) * ktab[T_RDDEN * NK + t] / KB(Q_CG, t);
            for (uint th = 0; th < NTH; th++) gb[t * NTH + th] += e;
        }
        __syncthreads();
    }
#endif
#if ICE
    if (iced) {
        // 10.1 reversed: scattering, then attenuation, per band
        if (t < NK) {
            double att = KB(Q_ATT, t), scf = KB(Q_SCF, t), iso = KB(Q_ISO, t);
            double vdirb = 0.0;
            if (par[P_IS2 + 1] >= 0.0) {
                double s = 0.0, scfb = 0.0;
                for (uint th = 0; th < NTH; th++) {
                    double g = gb[t * NTH + th];
                    s += g;
                    scfb += g * (att * a0[t * NTH + th] - iso);
                }
                for (uint th = 0; th < NTH; th++) gb[t * NTH + th] = scf * gb[t * NTH + th] + (1.0 - scf) * s / (double)NTH;
                vdirb += scfb * scf * par[P_IS2 + 1] * dtg;
            }
            double attb = 0.0;
            for (uint th = 0; th < NTH; th++) {
                attb += gb[t * NTH + th] * a0[t * NTH + th];
                gb[t * NTH + th] *= att;
            }
            double argb = attb * att * cice * dtg;
            if (par[P_IS2 + 1] == 0.0) vdirb += argb;
            double ptb = 0.0, pvb = 0.0, dtb = 0.0, smdb = 0.0;
            if (par[P_NOICE] == 0.0) {
                double sg = ktab[T_SIG * NK + t];
                double dvisc = par[P_IC2 + 5] * KB(Q_WN, t) * sqrt(par[P_VISCM] * sg / 2.0);
                double mt = fmax(sc[S_DTURB] * sg * sg, dvisc);
                double smd = KB(Q_SMD, t);
                ptb = -argb * mt * smd;
                pvb = -argb * dvisc * smd;
                double mtb = -argb * sc[S_PTURB] * smd;
                dtb = sc[S_DTURB] * sg * sg > dvisc ? mtb * sg * sg : 0.0;
                smdb = -argb * (sc[S_PTURB] * mt + sc[S_PVISC] * dvisc);
            }
            KB(Q_VDIRB, t) = vdirb;
            KB(Q_VDIR2B, t) = argb;
            KB(Q_SMDB, t) = smdb;
            KB(Q_PTB, t) = ptb;
            KB(Q_PVB, t) = pvb;
            KB(Q_DTB, t) = dtb;
            KB(Q_EBB, t) = 0.0;
        }
        __syncthreads();
        // W3SIC2 reversed
        if (t == 0 && par[P_IC2 + 1] > 0.0) {
            double ptb = 0.0, pvb = 0.0, dtb = 0.0;
            for (uint ik = 0; ik < NK; ik++) {
                ptb += KB(Q_PTB, ik);
                pvb += KB(Q_PVB, ik);
                dtb += KB(Q_DTB, ik);
            }
            double aorb = sc[S_AORB], uorb = sc[S_UORB];
            double fwb = dtb * par[P_IC2 + 1] * uorb / par[P_GRAV];
            double uorbb = dtb * par[P_IC2 + 1] * sc[S_FW] / par[P_GRAV];
            double xib = fwb * table_slope(fwtab, NFW, sc[S_XI]);
            double aorbb = sc[S_AOK] > 0.0 ? xib * par[P_INVLN10] / (par[P_DELAB] * aorb) : 0.0;
            double th_ = sc[S_TH];
            double reb = (ptb - pvb) * 0.5 * (1.0 - th_ * th_) / par[P_IC2 + 4];
            uorbb += reb * aorb / par[P_VISCM];
            aorbb += reb * uorb / par[P_VISCM];
            double asb = sc[S_AORBS] > 0.0 ? aorbb / sqrt(sc[S_AORBS]) : 0.0;
            double usb = sc[S_UORBS] > 0.0 ? uorbb / sqrt(sc[S_UORBS]) : 0.0;
            for (uint ik = 0; ik < NK; ik++) {
                double eb = KB(Q_SUMA, ik), smd = KB(Q_SMD, ik);
                double sg = ktab[T_SIG * NK + ik], dd = ktab[T_DDEN * NK + ik];
                double c = KB(Q_CG, ik), r = KB(Q_R, ik);
                double wu, wa;
                if (r > 1.0) {
                    wu = sg * sg * dd / c / (r * c / c);
                    wa = dd / c / (r * c / c);
                } else {
                    wu = sg * sg * dd / c;
                    wa = dd / c;
                }
                double esb = usb * wu + asb * wa;
                KB(Q_EBB, ik) = esb * smd;
                KB(Q_SMDB, ik) += esb * eb;
            }
        }
        __syncthreads();
        // 5. reversed: the floe factor and VDIR2 back to DMAX and CURV
        if (t < NK) {
            KB(Q_X1, t) = KB(Q_SMDB, t) * KB(Q_CSMD, t);
            KB(Q_CURVB, t) = KB(Q_VDIR2B, t) * KB(Q_CV2C, t);
            KB(Q_X2, t) = KB(Q_VDIR2B, t) * KB(Q_CV2D, t);
            KB(Q_CSB, t) = 0.0;
        }
        __syncthreads();
        // 4. reversed: DMAX = ICEF after the step
        if (t == 0) {
            double tot = icefb[i];
            for (uint ik = 0; ik < NK; ik++) tot += KB(Q_X1, ik) + KB(Q_X2, ik);
            int mode = (int)sc[S_MODE];
            double pass = 0.0;
            if (mode == 0) {
                pass = tot;
            } else if (mode == 2) {
                uint ikb = (uint)sc[S_IKB], ip = (uint)sc[S_IKP], im = (uint)sc[S_IKM];
                double s2 = 2.0 * (KB(Q_CS, ikb) + KB(Q_CS, im) + KB(Q_CS, ip));
                double dmax = sc[S_DMAX];
                KB(Q_CSB, ikb) += tot * (KB(Q_WLG, ikb) - 2.0 * dmax) / s2;
                KB(Q_CSB, ip) += tot * (KB(Q_WLG, ip) - 2.0 * dmax) / s2;
                KB(Q_CSB, im) += tot * (KB(Q_WLG, im) - 2.0 * dmax) / s2;
            }
            sc[S_PASS] = pass;
        }
        __syncthreads();
        // the curvature window, the band energies, VDIR back to ICEF
        if (t < NK) {
            uint lo = t >= nsum ? t - nsum : 0u;
            uint hi = t + nsum < NK - 1 ? t + nsum : NK - 1;
            double csb = KB(Q_CSB, t);
            for (uint j = lo; j <= hi; j++) csb += KB(Q_CURVB, j);
            double sb = csb * KB(Q_QCS, t) + KB(Q_EBB, t);
            for (uint th = 0; th < NTH; th++) gb[t * NTH + th] += sb;
            KB(Q_X3, t) = KB(Q_VDIRB, t) * KB(Q_CV, t);
        }
        __syncthreads();
        if (t == 0) {
            double s = sc[S_PASS];
            for (uint ik = 0; ik < NK; ik++) s += KB(Q_X3, ik);
            icefb[i] = s;
        }
    } else if (t == 0 && par[P_IS2 + 9] < 0.5) {
        // no ice: ICEF set to 0
        icefb[i] = 0.0;
    }
    __syncthreads();
#endif
    for (uint is = t; is < NSPEC; is += NU) {
        uint ik = is / NTH, th = is - ik * NTH;
        vb[((size_t)ik * np + i) * NTH + th] = gb[is];
    }
}
