// Milestone M4: the adjoints of the exchanges of ww3_multi between the
// regular grid and the polar grids (hww3_wave::multi), on raw device
// pointers. Both exchanges are linear in the spectra with fixed weights and
// group velocities; their transposes gather, each thread one source point
// and one spectral bin, over transposed tables built on the host, so that no
// two threads write the same value. NK and NTH come from -D.

typedef unsigned int uint;

// The boundary data of a polar grid, BBPI / CG [b nspec + isp] = sum_k
// RD[4 b + k] VA_1[(ik np + s_k) nth + th] / CG_1[(ik + 1) np + s_k]: the
// cotangent bbb of the boundary data is added to that of the spectra of the
// regular grid vab at the corners srcs[u], each gathering the corner slots
// e = 4 b + k that read it (slot[start[u] .. start[u + 1]]).
extern "C" __global__ void cpl_boundary_adj(const double *bbb, const double *cg, const uint *srcs, const uint *start, const uint *slot,
                                            const double *rd, double *vab, uint np, uint ns)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint nspec = NK * NTH;
    if (g >= (size_t)ns * nspec) return;
    uint u = g / nspec, isp = g - (size_t)u * nspec;
    uint ik = isp / NTH, th = isp - ik * NTH;
    uint s = srcs[u];
    double v = 0.0;
    for (uint e = start[u]; e < start[u + 1]; e++) {
        uint sl = slot[e];
        v += rd[sl] * bbb[(size_t)(sl / 4u) * nspec + isp];
    }
    vab[((size_t)ik * np + s) * NTH + th] += v / cg[(size_t)(ik + 1) * np + s];
}

// The feedback of a polar grid into the regular grid, VA_1[(ik np1 + d) nth
// + th] = CG_1[(ik + 1) np1 + d] sum_l W[l] VA_s[(ik nps + s_l) nth + th] /
// CG_s[(ik + 1) nps + s_l] at the receivers d = rec[r]: the cotangent va1b
// at the receivers is added to that of the polar grid vasb at the sources
// srcs[u], each gathering its links (receiver rr[e], link ll[e] for e in
// start[u] .. start[u + 1]).
extern "C" __global__ void cpl_feedback_adj(const double *va1b, const double *cg1, double *vasb, const double *cgs, const uint *rec,
                                            const uint *srcs, const uint *start, const uint *rr, const uint *ll, const double *w, uint np1,
                                            uint nps, uint ns)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint nspec = NK * NTH;
    if (g >= (size_t)ns * nspec) return;
    uint u = g / nspec, isp = g - (size_t)u * nspec;
    uint ik = isp / NTH, th = isp - ik * NTH;
    uint s = srcs[u];
    double v = 0.0;
    for (uint e = start[u]; e < start[u + 1]; e++) {
        uint d = rec[rr[e]];
        v += w[ll[e]] * cg1[(size_t)(ik + 1) * np1 + d] * va1b[((size_t)ik * np1 + d) * NTH + th];
    }
    vasb[((size_t)ik * nps + s) * NTH + th] += v / cgs[(size_t)(ik + 1) * nps + s];
}

// the feedback overwrites the receivers: their cotangent is then zero
extern "C" __global__ void cpl_zero_rec(double *va1b, const uint *rec, uint nrec, uint np1)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint nspec = NK * NTH;
    if (g >= (size_t)nrec * nspec) return;
    uint r = g / nspec, isp = g - (size_t)r * nspec;
    uint ik = isp / NTH, th = isp - ik * NTH;
    va1b[((size_t)ik * np1 + rec[r]) * NTH + th] = 0.0;
}

// y += x (n values)
extern "C" __global__ void cpl_axpy(double *y, const double *x, size_t n)
{
    size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < n) y[g] += x[g];
}
