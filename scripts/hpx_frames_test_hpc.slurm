#!/bin/bash
#SBATCH -J hww3_frames
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/jmdeloui/HWW3/src_hpx/logs/frames_%j.log
# Tests of the direction frames (hww3_wave::frames) on the GPU, in
# /scratch/jmdeloui/HWW3/src_hpx (grids/aqua128: the nside-128 aquaplanet of
# configs/aqua128_hpc.json with hww3-pre frames, split 45):
#   checkgeo  one geographic step of the band of the packet on the GPU
#             against the CPU reference cpu::geo_step_frames (f32 and f64);
#   packet    propagation only (no wind, no sources) of a swell packet
#             (0.08 Hz, H_s 3 m, 3 deg wide and spread) from 70N 0E to the
#             north across the pole, of the same packet from 0N 0E to the
#             east, and of the first on the grid with the split at 60 deg,
#             132 h each, hourly H_s in packet_<name>/;
#   adjoint   dot-product tests of the CUDA C adjoint with the ring triangles
#             (adj-prop: one whole propagation; adj-step: two whole steps
#             with an idealised wind and the source parameters of the IRI
#             namelists built for the grid; SKIP_ADJPROP=1 skips adj-prop);
#   adjfix    adj-step from the packet over an isotropic background (no zero
#             spectrum), and adj-step on grid v5 K=4 (regression);
#   adjdiag   variants of adj-step that locate a NaN (see the mode);
#   adjdiag2  adj-step of grid v5 K=4 given frames at 45 deg, and one step of
#             the aquaplanet;
#   adjdiag3  one step of adj-step on the aquaplanet with HWW3_NANCOUNT, with the
#             wind from the restart time and from an hour before;
#   adjdiag4  adj-step from a smooth sea state, and INIT tangent runs from the
#             packet and from the smooth state;
#   adjfinal  the dot-product tests with the geometry of the frames: adj-prop
#             and adj-step on the aquaplanet, adj-step on grid v5 with frames
#             at 45 deg and without;
#   aimed     the equatorial packet aimed at (20E, 0N), whose rays meet 20 deg
#             ahead as those of the polar packet at the pole, 132 h;
#   ref1      the shoreline reflection of unstructured grids (--ref1-ug) on the
#             GPU against ref1::sref_ug, on grid v5 K=4, f32 and f64;
#   regress   6 h of grid v5 K=4 with sources from the restart of M1, with
#             this build and with the build of the branch before the frames
#             ($BASE): the hourly H_s must be identical to the bit.
#   sbatch --nice=100 --export=ALL,MODE=checkgeo scripts/hpx_frames_test_hpc.slurm
#   sbatch --nice=100 --export=ALL,MODE=packet scripts/hpx_frames_test_hpc.slurm
#   sbatch --nice=100 --export=ALL,MODE=regress scripts/hpx_frames_test_hpc.slurm
#   sbatch --nice=100 --export=ALL,MODE="checkgeo packet regress" scripts/hpx_frames_test_hpc.slurm
S=/scratch/jmdeloui/HWW3
X=$S/src_hpx
B=${BIN:-$S/target_hpx/release}
BASE=${BASE:-$S/target_hpx_base/release}
G=$X/grids/aqua128
: ${MODE:?set MODE (checkgeo, packet, regress, or several)}
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $X || exit 1
# the packet restarts at 2019-01-01 00h (cheap, rewritten every time)
$B/hww3-pre packet $G --out $G/packet_70N.ww3 --lon 0 --lat 70 --dir 90 --freq 0.08 --hs 3 --width 3 --spread 3 || exit 1
$B/hww3-pre packet $G --out $G/packet_eq.ww3 --lon 0 --lat 0 --dir 0 --freq 0.08 --hs 3 --width 3 --spread 3 || exit 1
for M in $MODE; do
case $M in
  checkgeo)
    for p in "" --f64; do
      $B/hww3-prop check-geo $G --restart $G/packet_70N.ww3 --start 20190101000000 --ik 9 $p || exit 1
    done ;;
  packet)
    G60=$X/grids/aqua128_s60
    if [ ! -f $G60/raw/frame.u8 ]; then
      rm -rf ${G60:?}; mkdir -p $G60/raw; cp $G/ww3_grid.nml $G60/
      for f in depth.f64 tri.u32 obc.u32 lon_geo.f64 lat_geo.f64; do [ -f $G/raw/$f ] && cp $G/raw/$f $G60/raw/; done
      mv $G60/raw/lon_geo.f64 $G60/raw/lon.f64; mv $G60/raw/lat_geo.f64 $G60/raw/lat.f64
      $B/hww3-pre frames $G60 --split 60 || exit 1
    fi
    $B/hww3-pre packet $G60 --out $G60/packet_70N.ww3 --lon 0 --lat 70 --dir 90 --freq 0.08 --hs 3 --width 3 --spread 3 || exit 1
    for r in "70N $G" "eq $G" "70N_s60 $G60"; do
      set -- $r; name=$1; grid=$2; rst=$grid/packet_${name%_s60}.ww3
      O=$X/packet_$name; rm -rf ${O:?}; mkdir -p $O
      SECONDS=0
      $B/hww3-prop run $grid --restart $rst --start 20190101000000 --hours 132 --out $O | tail -3
      echo "packet $name: $SECONDS s"
    done ;;
  adjoint)
    # dot-product tests of the CUDA C adjoint with the ring triangles: the
    # whole propagation of a step (adj-prop), then two whole steps with an
    # idealised wind (turned into the frames) and the source parameters of
    # the IRI namelists built for this grid by hww3-src build-params (its
    # nodes carry the uniform sediment fields; adj-step: spectra, BETAMAX,
    # SDSC2, NLPROP, BJGAM)
    [ -f $G/wind.ww3 ] || $B/hww3-pre ideal-wind $G --out $G/wind.ww3 --start 20190101000000 --hours 6 || exit 1
    [ -f $G/iri.params ] || $B/hww3-src build-params $G $S/struct/iri/work/namelists_IRIGLOB-7M.nml $G/iri.params || exit 1
    if [ -z "$SKIP_ADJPROP" ]; then
      $B/hww3-prop adj-prop $G --restart $G/packet_70N.ww3 --start 20190101000000 || exit 1
    fi
    $B/hww3-prop adj-step $G --restart $G/packet_70N.ww3 --start 20190101000000 --wind $G/wind.ww3 \
      --sources $G/iri.params --steps 2 --k1 1 || exit 1 ;;
  adjfix)
    # adj-step from a state with no zero spectrum (the packet over an
    # isotropic background of H_s 0.5 m), then adj-step on grid v5 K=4 from
    # the restart of M1 with its wind and harness parameters (regression)
    [ -f $G/wind.ww3 ] || $B/hww3-pre ideal-wind $G --out $G/wind.ww3 --start 20190101000000 --hours 6 || exit 1
    [ -f $G/iri.params ] || $B/hww3-src build-params $G $S/struct/iri/work/namelists_IRIGLOB-7M.nml $G/iri.params || exit 1
    $B/hww3-pre packet $G --out $G/packet_bg.ww3 --lon 0 --lat 70 --dir 90 --freq 0.08 --hs 3 --width 3 --spread 3 --background 0.5 || exit 1
    $B/hww3-prop adj-step $G --restart $G/packet_bg.ww3 --start 20190101000000 --wind $G/wind.ww3       --sources $G/iri.params --steps 2 --k1 1
    $B/hww3-prop adj-step $S/grids/natl_v5k4 --restart $S/m1/v5k4/restart001.ww3 --wind $S/m2/forcing/wind.ww3       --sources $S/m2/harness/src_8jan_full.bin.params --steps 2 --k1 1 ;;
  adjdiag)
    # where the NaN of adj-step on the aquaplanet comes from:
    #  A adj-step from the packet over a background with no zero bin, IRI parameters, idealised wind
    #  B the same without wind nor source terms (the propagation of two whole steps)
    #  C a value run of 6 h with the IRI parameters and the idealised wind (NaN in H_s?)
    #  D adj-step on grid v5 K=4 with the source parameters of the IRI namelists built for it
    [ -f $G/wind.ww3 ] || $B/hww3-pre ideal-wind $G --out $G/wind.ww3 --start 20190101000000 --hours 6 || exit 1
    [ -f $G/iri.params ] || $B/hww3-src build-params $G $S/struct/iri/work/namelists_IRIGLOB-7M.nml $G/iri.params || exit 1
    $B/hww3-pre packet $G --out $G/packet_bg2.ww3 --lon 0 --lat 70 --dir 90 --freq 0.08 --hs 3 --width 3 --spread 3 --background 0.5 || exit 1
    echo "== A"; $B/hww3-prop adj-step $G --restart $G/packet_bg2.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params --steps 2 --k1 1 | grep -E "^[A-Z]|^spectrum|direction"
    echo "== B"; $B/hww3-prop adj-step $G --restart $G/packet_bg2.ww3 --start 20190101000000 --steps 2 --k1 1 | grep -E "^[A-Z]|^spectrum|direction"
    echo "== C"; O=$X/diag_value; rm -rf ${O:?}; mkdir -p $O
    $B/hww3-prop run $G --restart $G/packet_bg2.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params --hours 6 --out $O | tail -2
    $S/pyenv/bin/python -c "import numpy as np, glob; fs = sorted(glob.glob('$O/hs_*.f32')); [print(f.split('/')[-1], 'nan', int(np.isnan(np.fromfile(f, '<f4')).sum()), 'max', float(np.nanmax(np.fromfile(f, '<f4')))) for f in fs]"
    echo "== D"; P5=$X/grids/natl_v5k4_iri.params
    [ -f $P5 ] || $B/hww3-src build-params $S/grids/natl_v5k4 $S/struct/iri/work/namelists_IRIGLOB-7M.nml $P5 || exit 1
    $B/hww3-prop adj-step $S/grids/natl_v5k4 --restart $S/m1/v5k4/restart001.ww3 --wind $S/m2/forcing/wind.ww3 --sources $P5 --steps 2 --k1 1 | grep -E "^[A-Z]|^spectrum|direction" ;;
  adjdiag2)
    # the passing adj-step of grid v5 K=4 (restart of M1, its wind and
    # harness parameters) on the same grid given direction frames split at
    # 45 deg (ring across the North Atlantic): only the frames differ; then
    # adj-step of one step on the aquaplanet
    V=$S/grids/natl_v5k4; VF=$X/grids/natl_v5k4_f45
    if [ ! -f $VF/raw/frame.u8 ]; then
      rm -rf ${VF:?}; mkdir -p $VF/raw; cp $V/ww3_grid.nml $VF/
      for f in lon.f64 lat.f64 depth.f64 tri.u32 obc.u32; do cp $V/raw/$f $VF/raw/; done
      $B/hww3-pre frames $VF --split 45 || exit 1
    fi
    echo "== v5 with frames"
    $B/hww3-prop adj-step $VF --restart $S/m1/v5k4/restart001.ww3 --wind $S/m2/forcing/wind.ww3       --sources $S/m2/harness/src_8jan_full.bin.params --steps 2 --k1 1 | grep -E "^[A-Z]|^spectrum|direction"
    echo "== aquaplanet, one step"
    $B/hww3-prop adj-step $G --restart $G/packet_bg2.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params --steps 1 --k1 1 | grep -E "^[A-Z]|^spectrum|direction"
    echo "== aquaplanet, tangent run of 1 h along BETAMAX with the counts of non-finite values after each part"
    O=$X/diag_tl; rm -rf ${O:?}; mkdir -p $O
    HWW3_NANCOUNT=1 $B/hww3-prop run $G --restart $G/packet_bg2.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params       --hours 1 --tangent BETAMAX --f64 --out $O 2>&1 | grep -E "nonfinite|^Error" | head -20 ;;
  adjdiag3)
    # adj-step of one step on the aquaplanet with the counts of non-finite
    # values after each part of the tangent steps (HWW3_NANCOUNT), with the
    # idealised wind starting at the restart time, then with one starting an
    # hour before it (as the winds of the other tests do)
    [ -f $G/wind_early.ww3 ] || $B/hww3-pre ideal-wind $G --out $G/wind_early.ww3 --start 20181231230000 --hours 8 || exit 1
    for w in wind wind_early; do
      echo "== $w"
      HWW3_NANCOUNT=1 $B/hww3-prop adj-step $G --restart $G/packet_bg2.ww3 --start 20190101000000 --wind $G/$w.ww3 --sources $G/iri.params         --steps 1 --k1 1 2>&1 | grep -E "nonfinite|^[A-Z]|^spectrum|direction" | head -30
    done ;;
  adjdiag4)
    # the NaN of the tangent of the source terms at frequency 0 near the
    # packet when the whole spectrum is perturbed: a delta-like packet (3 m in
    # one 10 deg bin) against a smooth sea state
    #  A adj-step (2 steps) from a smooth isotropic sea state of 1 m everywhere, no packet
    #  B a tangent run of 1 h along the spectra themselves (INIT) from the packet over the background
    #  C the same from the smooth sea state
    $B/hww3-pre packet $G --out $G/smooth1m.ww3 --hs 0 --background 1.0 || exit 1
    echo "== A"
    HWW3_NANCOUNT=srce $B/hww3-prop adj-step $G --restart $G/smooth1m.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params       --steps 2 --k1 1 2>&1 | grep -E "nonfinite|^[A-Z]|^spectrum|direction" | head -30
    for r in packet_bg2 smooth1m; do
      echo "== INIT tangent from $r"
      O=$X/diag_init_$r; rm -rf ${O:?}; mkdir -p $O
      HWW3_NANCOUNT=1 $B/hww3-prop run $G --restart $G/$r.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params         --hours 1 --tangent INIT --f64 --out $O 2>&1 | grep -E "nonfinite|^Error" | head -14
    done ;;
  adjfinal)
    # the dot-product tests with the geometry of the frames in adj-prop and
    # adj-step (they built it without the frames before): the aquaplanet
    # (adj-prop from the packet, adj-step from the smooth 1 m sea state),
    # grid v5 K=4 given frames at 45 deg, and grid v5 K=4 as it is
    [ -f $G/smooth1m.ww3 ] || $B/hww3-pre packet $G --out $G/smooth1m.ww3 --hs 0 --background 1.0 || exit 1
    echo "== aquaplanet adj-prop"
    $B/hww3-prop adj-prop $G --restart $G/packet_70N.ww3 --start 20190101000000 2>&1 | grep -E "ring|frames|theta|^k |geo|propagate|^[A-Z]" | head -12
    echo "== aquaplanet adj-step from the smooth sea state"
    HWW3_NANCOUNT=srce $B/hww3-prop adj-step $G --restart $G/smooth1m.ww3 --start 20190101000000 --wind $G/wind.ww3 --sources $G/iri.params       --steps 2 --k1 1 2>&1 | grep -E "nonfinite|^[A-Z]|^spectrum|direction" | head -20
    V=$S/grids/natl_v5k4; VF=$X/grids/natl_v5k4_f45
    for g in $VF $V; do
      echo "== adj-step $g"
      $B/hww3-prop adj-step $g --restart $S/m1/v5k4/restart001.ww3 --wind $S/m2/forcing/wind.ww3         --sources $S/m2/harness/src_8jan_full.bin.params --steps 2 --k1 1 2>&1 | grep -E "frames|^[A-Z]|^spectrum|direction" | head -12
    done ;;
  aimed)
    # the equatorial packet aimed at (20E, 0N): its rays meet there 20 deg
    # after the start, as those of the polar packet meet at the pole
    $B/hww3-pre packet $G --out $G/packet_eq20.ww3 --lon 0 --lat 0 --toward 20,0 --freq 0.08 --hs 3 --width 3 --spread 3 || exit 1
    O=$X/packet_eq20; rm -rf ${O:?}; mkdir -p $O
    $B/hww3-prop run $G --restart $G/packet_eq20.ww3 --start 20190101000000 --hours 132 --out $O | tail -2 ;;
  ref1)
    # the shoreline reflection of unstructured grids on the GPU against the
    # CPU transcription, on grid v5 K=4 (its coasts) with &REF1 of IRIGLOB-7M
    for p in "" --f64; do
      $B/hww3-prop check-ref1 $S/grids/natl_v5k4 --restart $S/m1/v5k4/restart001.ww3 --ice-ref $S/struct/iri/work/namelists_IRIGLOB-7M.nml $p || exit 1
    done ;;
  regress)
    V=$S/grids/natl_v5k4
    W="--wind $S/m2/forcing/wind.ww3 --sources $S/m2/harness/src_8jan_full.bin.params"
    for b in new base; do
      bin=$B; [ $b = base ] && bin=$BASE
      O=$X/regress_$b; rm -rf ${O:?}; mkdir -p $O
      $bin/hww3-prop run $V --restart $S/m1/v5k4/restart001.ww3 $W --hours 6 --out $O | tail -2
    done
    n=0; d=0
    for f in $X/regress_new/hs_*.f32 $X/regress_new/t02_*.f32; do
      n=$((n + 1)); cmp -s $f $X/regress_base/$(basename $f) || { d=$((d + 1)); echo "differs: $(basename $f)"; }
    done
    echo "regress: $n files, $d differ" ;;
esac
done
