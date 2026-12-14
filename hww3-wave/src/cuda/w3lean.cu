// Milestone M4: the kernels of the lean plan of the adjoint of a step, for
// grids whose spectra in double precision take most of the device
// (glob_hpx1024: 31.1 GB per buffer of spectra):
// - the gathers and scatters of a batch of consecutive nodes between the
//   arrays of the model and compact arrays of the batch;
// - the adjoint of the shoreline reflection of the unstructured grids
//   (REF1, hww3_wave::ref1_ug), the transpose of the tangent of its CubeCL
//   kernels (ref1_ug_mean, ref1_ug_band), whose arithmetic it repeats
//   (double precision, the f32 constants of those kernels).
//
// Layouts as the CubeCL kernels: spectra va[(k np + i) NTH + th], group
// velocities cg[j np + i] for j = 0 .. NK + 1, the coastal nodes j of the
// reflection with cnode[j], crd[2 j], crd[2 j + 1], cmlo[j], cmhi[j] and
// the means em[2 j] (EMEANA), em[2 j + 1] (FMEANA). NK, NTH, GB (threads per
// block) and the slots P_* of the scalars p of ref1_ug.rs are macros.

typedef unsigned int uint;
typedef unsigned long long u64;

__device__ __forceinline__ double fl(float x) { return (double)x; }

// ---------------------------------------------------------------------------
// batches of nodes
// ---------------------------------------------------------------------------

// dst[(r nb + j) w + c] = src[(r np + i0 + j) w + c], r < rows, j < nb, c < w
extern "C" __global__ void __launch_bounds__(GB)
gather_f64(const double *src, double *dst, uint np, uint i0, uint nb, uint rows, uint w)
{
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per = (u64)nb * w;
    if (g >= per * rows) return;
    u64 r = g / per, q = g - r * per;
    dst[g] = src[(r * np + i0) * w + q];
}

// the reverse of gather_f64
extern "C" __global__ void __launch_bounds__(GB)
scatter_f64(const double *src, double *dst, uint np, uint i0, uint nb, uint rows, uint w)
{
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per = (u64)nb * w;
    if (g >= per * rows) return;
    u64 r = g / per, q = g - r * per;
    dst[(r * np + i0) * w + q] = src[g];
}

// gather_f64 for 32-bit words (flags, REFLD)
extern "C" __global__ void __launch_bounds__(GB)
gather_u32(const uint *src, uint *dst, uint np, uint i0, uint nb, uint rows, uint w)
{
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per = (u64)nb * w;
    if (g >= per * rows) return;
    u64 r = g / per, q = g - r * per;
    dst[g] = src[(r * np + i0) * w + q];
}

// ---------------------------------------------------------------------------
// REF1 of the unstructured grids
// ---------------------------------------------------------------------------

// RAMP1 of the band of radian frequency sigk from EMEANA e and FMEANA fm
// (ramp1 of ref1_ug.rs), with its derivatives in e and fm (da, db)
__device__ double ramp1_ad(double e, double fm, double sigk, const double *p, double *da, double *db)
{
    const double refcoast = p[P_REFCOAST];
    *da = 0.0;
    *db = 0.0;
    if (!(p[P_REFFREQ] > 0.0)) return refcoast;
    const double g = fl(9.806f);
    double slope = fmax(p[P_SLOPE], fl(0.001f));
    double ec = fmax(e, fl(1.0e-4f));
    double sec = e > fl(1.0e-4f) ? 1.0 : 0.0;
    double fc = fmax(fm, fl(0.001f));
    double sfc = fm > fl(0.001f) ? 1.0 : 0.0;
    double s5 = slope * slope * slope * slope * slope;
    double f4 = fc * fc * fc * fc;
    double mf = fl(0.0001f) * g * g * s5 / (ec * f4);
    // d mf = -mf (dec / ec + 4 dfc / fc)
    double mfa = -mf * sec / ec, mfb = -mf * 4.0 * sfc / fc;
    const double ln10 = fl(2.302585f);
    double r0 = fl(0.07f) * (log(mf) / ln10 + fl(4.5f)) + fl(1.5f) * mf;
    double k0 = fl(0.07f) / (mf * ln10) + fl(1.5f);
    double fl0 = fl(0.005f);
    double ramp0 = fmax(r0, fl0);
    double s0 = r0 > fl0 ? k0 : 0.0;
    double cx = fl(0.75f) * fl(6.2831855f) / sigk;
    double x = fl(0.75f) * fl(6.2831855f) * fm / sigk;
    double xb = fmax(x, 1.0);
    double sx = x > 1.0 ? cx : 0.0;
    double pw = p[P_POW];
    double xp = pow(xb, pw);
    double xpb = pw * xp / xb * sx;
    double ramp = xp * ramp0;
    double rc = refcoast * ramp;
    double rmax = p[P_RMAX];
    if (rc < rmax) {
        *da = refcoast * xp * s0 * mfa;
        *db = refcoast * (xpb * ramp0 + xp * s0 * mfb);
    }
    return fmin(rmax, rc);
}

__device__ __forceinline__ uint bit_of(uint lo, uint hi, uint th) { return ((th < 32u ? lo : hi) >> (th % 32u)) & 1u; }

// the transpose of ref1_ug_band at fixed RAMP1: one thread per band k of a
// coastal node j. ab, the cotangent of the spectra after the reflection,
// becomes that before it in the band (the directions towards the coast,
// which keep their values, take the cotangents of the reflections they
// feed; the others, overwritten, none); rb[j NK + k] gets the cotangent of
// RAMP1 of the band
extern "C" __global__ void __launch_bounds__(GB)
ref1_ug_adj_band(const double *va, double *ab, const double *ecos, const double *sig, const uint *cnode, const uint *crd,
                 const uint *cmlo, const uint *cmhi, const uint *nflag, const double *em, const double *p, double *rb, uint np, uint nc)
{
    uint g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nc * NK) return;
    uint j = g / NK, k = g - j * NK;
    uint i = cnode[j];
    rb[g] = 0.0;
    if ((nflag[i] & 4u) != 4u) return;
    double da, db;
    double r1 = ramp1_ad(em[2 * j], em[2 * j + 1], sig[k + 1], p, &da, &db);
    const uint rd1 = crd[2 * j], rd2 = crd[2 * j + 1];
    const uint lo = cmlo[j], hi = cmhi[j];
    const double nrs = p[P_NRS];
    const double fac1 = 1.0 / (fl(0.5f) * (double)NTH);
    const double fac2 = fl(1.57f) / (fl(0.5f) * (double)NTH);
    const double fac3 = p[P_FAC3];
    double *row = ab + ((u64)k * np + i) * NTH;
    const double *a = va + ((u64)k * np + i) * NTH;
    double gb[NTH], out[NTH];
    for (uint th = 0; th < NTH; th++) {
        gb[th] = row[th];
        out[th] = bit_of(lo, hi, th) ? gb[th] : 0.0;
    }
    double gr = 0.0;
    for (uint th2 = 0; th2 < NTH; th2++) {
        if (bit_of(lo, hi, th2)) continue;
        uint d13 = (th2 + 1 >= rd1 ? th2 + 1 - rd1 : rd1 - th2 - 1) % NTH;
        if (!(ecos[d13] < 0.0)) continue;
        double g2 = gb[th2];
        for (uint th = 0; th < NTH; th++) {
            if (!bit_of(lo, hi, th)) continue;
            double av = a[th];
            if (!(r1 * av > 0.0)) continue;
            uint ith3 = 1 + (NTH / 2 + NTH + 2 * rd1 - th - 2) % NTH;
            uint d23 = (th2 + 1 >= ith3 ? th2 + 1 - ith3 : ith3 - th2 - 1) % NTH;
            double r4 = ecos[d23];
            if (!(r4 > 0.0)) continue;
            double fac = rd2 == 0u ? fac1 : (rd2 == 1u ? r4 * fac2 : pow(r4, nrs) * fac3);
            if (rd2 > 2u) fac = 0.0;
            out[th] += g2 * r1 * fac;
            gr += g2 * av * fac;
        }
    }
    for (uint th = 0; th < NTH; th++) row[th] = out[th];
    rb[g] = gr;
}

// the transpose of ref1_ug_mean and of the dependence of RAMP1 on EMEANA and
// FMEANA: one thread per coastal node j, after ref1_ug_adj_band. Adds to
// ab (every direction of every band) the cotangents of the means from those
// of RAMP1 (rb); va the spectra before the reflection
extern "C" __global__ void __launch_bounds__(GB)
ref1_ug_adj_mean(const double *va, double *ab, const double *cg, const double *sig, const double *dden, const uint *cnode,
                 const uint *nflag, const double *p, const double *rb, uint np, uint nc)
{
    uint j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nc) return;
    uint i = cnode[j];
    if ((nflag[i] & 4u) != 4u) return;
    if (!(p[P_REFFREQ] > 0.0)) return;
    const double tpiinv = 1.0 / fl(6.2831855f);
    double e = 0.0, f = 0.0;
    for (uint k = 0; k < NK; k++) {
        const double *a = va + ((u64)k * np + i) * NTH;
        double s = 0.0;
        for (uint th = 0; th < NTH; th++) s += a[th];
        double w = dden[k] / cg[(u64)(k + 1) * np + i];
        e += s * w;
        f += s * w / sig[k + 1];
    }
    const double flo = fl(1.0e-7f);
    double fden = fmax(f, flo);
    double fm0 = tpiinv * e / fden;
    bool up = fm0 > sig[1];
    double fm = up ? fm0 : sig[1];
    double ge = 0.0, gfm = 0.0;
    for (uint k = 0; k < NK; k++) {
        double da, db;
        ramp1_ad(e, fm, sig[k + 1], p, &da, &db);
        double r = rb[(u64)j * NK + k];
        ge += r * da;
        gfm += r * db;
    }
    double g0 = up ? gfm : 0.0;
    double get = ge + g0 * tpiinv / fden;
    double gf = f > flo ? -g0 * tpiinv * e / (fden * fden) : 0.0;
    for (uint k = 0; k < NK; k++) {
        double w = dden[k] / cg[(u64)(k + 1) * np + i];
        double c = get * w + gf * w / sig[k + 1];
        double *row = ab + ((u64)k * np + i) * NTH;
        for (uint th = 0; th < NTH; th++) row[th] += c;
    }
}
