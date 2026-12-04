#!/bin/bash
#SBATCH -J hww3_m4
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/jmdeloui/HWW3/logs/m4_proto_%j.log
#
# Milestone M4 prototypes (docs/differentiable.md, section 10.x): the
# hand-written adjoints and the Burn autodiff versions of the DIA and of one
# geographic sub-step, with their dot-product tests against the tangent
# kernels, the times against the value kernels and the peak of the GPU
# memory of each run (nvidia-smi every 100 ms, the memory before the run
# subtracted).
#   PARTS="dia geo" (default both)
#   dia: hww3-src adj-dia on the harness of grid v5 K=4 repeated REP times
#        (default 100) for the CubeCL kernels, RB times (default 4) for Burn;
#   src: hww3-src adj-src: the CUDA C source terms against the CubeCL
#        kernels on the harness repeated REPS_SRC times (default 1): the
#        value kernel, then the dot-product tests of the adjoint kernel
#        against the tangent kernel per freeze mask and direction, with
#        BETAMAX(U), and on the harness of the IRI settings (Romero);
#   prop: hww3-prop adj-prop: the dot-product tests of the CUDA C adjoint
#        of the propagation against the tangent kernels on grid v5 K=4;
#   step: hww3-prop adj-step: the same for STEPS whole steps (default 6);
#   ice: hww3-src adj-ice: the CUDA C adjoint of the ice step and the
#        reflection against their CubeCL tangent on the second harness of
#        ARC-15KM (IRI settings, 1,410 nodes);
#   icestep: hww3-prop adj-step on ARC-15KM with the ice step and the
#        reflection (--ice-ref), from the restart of 1 January 2019 06 h,
#        STEPS steps (default 4) with checkpoints every K1 (default 2);
#   uqprop: hww3-prop adj-prop on the UQ scheme of the structured grids
#        (CUDA C adjoint of W3XYP3 against its CubeCL tangent): ARC-15KM from
#        the restart of 1 January 2019 06 h, every part; IRIGLOB-7M from the
#        restart of 4 January 00 h without forcing, the refraction, the
#        frequency shift and the geographic step of three frequencies
#        (UQGRIDS="arc iri" by default);
#   uqstep: hww3-prop adj-step on the UQ scheme of ARC-15KM with the source
#        terms, the ice step and the reflection, STEPS steps (default 2) with
#        checkpoints every K1 (default 1);
#   uqbnd: the same with boundary data that depend on the state at the
#        boundary points of ARC-15KM (--boundary, as in the coupled grids):
#        adj-prop, then adj-step with the roomy and the tight plan of the
#        memory (--roomy, --tight);
#   iristep: hww3-prop adj-step on the UQ scheme of IRIGLOB-7M alone (tight
#        plan of the memory) from the restart of 1 January 2019 06 h of the
#        GPU chain (job 4715277) with its wind, currents and ice, the source
#        terms, the ice step and the reflection, STEPS steps (default 1);
#   multi: hww3-prop adj-multi, the adjoint of the coupled IRI grids
#        (IRIGLOB-7M, ARC-15KM, ANTARC-15KM) against their tangent from the
#        same restarts over HOURS hours (default 1), checkpoints every KM
#        intervals (default 1), directions DIRS (default spectrum,BETAMAX);
#   cplgrad: hww3-prop adj-grad-multi, the gradient of a cost of the hourly
#        H_s and T_m02 of the coupled IRI grids by the adjoint, from the same
#        restarts over HOURS hours (default 1): the value run of the adjoint
#        (--value-out) against multi --f64, to the bit; random derivatives of
#        the cost (seeds, scripts/m4_cplgrad.py); dJ/dln BETAMAX of the
#        adjoint against the tangent of multi (--tangent BETAMAX) applied to
#        the seeds; and the adjoint again with the first level of
#        checkpoints on disk (--ckpt-dir), the gradient to the bit;
#   ncu: Nsight Compute on the adjoint kernel of the source terms;
#   occsrc: the occupancy of the value kernels of the source terms in
#        double precision, the CubeCL kernel of the model and the CUDA C
#        kernel of the adjoint (srce_fwd), without the performance counters
#        (not open to users on hpc, ERR_NVGPUCTRPERM): hww3-src adj-src on
#        the harness of grid v5 K=4 and on that of the IRI settings, each
#        repeated 10 times, under Nsight Systems (CUDA trace only), then for
#        each kernel its launches, mean time, grid, block, registers, local
#        and shared memory from the trace and the blocks resident per
#        multiprocessor from the limits of the A100 (sm_80);
#   geo: hww3-prop adj-geo on grid v5 K=4 from the restart of 1 January
#        00:10, one sub-step of frequency IK (default 12).
#   sbatch --export=ALL,BIN=$S/opt/bin_m4 scripts/m4_proto_hpc.slurm
S=/scratch/jmdeloui/HWW3
B=${BIN:-$S/target_wave_tl/release}
H=$S/m2/harness/src_8jan_full.bin
D=$S/m2/forcing
G=$S/grids/natl_v5k4
P=$S/m2/harness/src_8jan_full.bin.params
R=$S/runs/m2_week_start_full/restart001.ww3
O=$S/m4/proto/$SLURM_JOB_ID
mkdir -p $O
source /etc/profile.d/modules.sh
module load cuda/13.0.0
export CUDA_PATH=$(dirname $(dirname $(which nvcc)))
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd $S
peak() {
  # peak TAG CMD...: run CMD with the GPU memory sampled, print the peak above the start
  local tag=$1
  shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $O/mem_$tag.txt &
  local mp=$!
  sleep 1
  "$@"
  sleep 1
  kill $mp
  awk -v t=$tag 'NR == 1 {b = $1} {if ($1 > m) m = $1} END {printf "== GPU memory %s: %d MiB at the start, peak %d MiB (+%d MiB)\n", t, b, m, m - b}' $O/mem_$tag.txt
}
for part in ${PARTS:-dia geo}; do
  case $part in
    dia)
      echo "== DIA: CubeCL value, tangent, hand-written adjoint"
      peak dia_cubecl $B/hww3-src adj-dia $H --replicate ${REP:-100} --reps ${REPS:-3} --only cubecl
      echo "== DIA: CubeCL (small) and Burn autodiff"
      peak dia_burn $B/hww3-src adj-dia $H --replicate ${RB:-4} --burn-replicate ${RB:-4} --reps ${REPS:-3}
      ;;
    src)
      echo "== CUDA C source terms: value against CubeCL, adjoint against the tangent (HWW3 settings, SDSBCHOICE 1)"
      $B/hww3-src adj-src $H --replicate ${REPS_SRC:-1} ${SRCOPT}
      echo "== the same with BETAMAX(U) (tables in BETAMAX)"
      $B/hww3-src adj-src $H --replicate ${REPS_SRC:-1} --betau 0,5,10,15,20,30:0.1,-0.05,0.08,-0.1,0.05,0.02 --masks 0,157
      HR=$S/struct/romero/iri/harness.bin
      if [ -f $HR ]; then
        echo "== the same on the harness of the IRI settings (SDSBCHOICE 3, Romero)"
        $B/hww3-src adj-src $HR --replicate ${REPS_SRC:-1} ${SRCOPT}
      fi
      echo "== timing: the harness repeated 10 times, all the terms"
      $B/hww3-src adj-src $H --replicate 10 --masks 0 | grep -E "^CUDA C|adjoint kernel"
      echo "== the same with two nodes per SM asked of the adjoint kernel (HWW3_ADJ_MINB=2)"
      HWW3_ADJ_MINB=2 $B/hww3-src adj-src $H --replicate 10 --masks 0 | grep -E "adjoint kernel"
      ;;
    ncu)
      echo "== Nsight Compute on the adjoint kernel of the source terms (harness repeated 10 times)"
      ncu --kernel-name regex:srce_adj --launch-count 1 --section SpeedOfLight --section Occupancy --section LaunchStats         --section WarpStateStats --section SchedulerStats --section SourceCounters --csv --page details         --log-file $O/ncu_srce_adj.csv $B/hww3-src adj-src $H --replicate 10 --masks 0 | grep -E "adjoint kernel"
      grep -vE "^==PROF==" $O/ncu_srce_adj.csv | cut -d, -f12- | head -120
      ;;
    occsrc)
      for hh in $H $S/struct/romero/iri/harness.bin; do
        [ -f $hh ] || continue
        tag=occ_$(basename $(dirname $hh))
        echo "== the f64 value kernels of the source terms, CubeCL and CUDA C, on $hh repeated 10 times (Nsight Systems, CUDA trace)"
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o $O/$tag $B/hww3-src adj-src $hh --replicate 10 --masks 0 | grep -E "^CUDA C|adjoint kernel"
        nsys export --type sqlite --force-overwrite=true -o $O/$tag.sqlite $O/$tag.nsys-rep > /dev/null
        python3 - $O/$tag.sqlite <<'PY'
import sqlite3, sys, math
db = sqlite3.connect(sys.argv[1])
cols = [r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
loc = "k.localMemoryPerThread" if "localMemoryPerThread" in cols else "0"
q = ("SELECT s.value, k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ, k.registersPerThread, k.staticSharedMemory, "
     "k.dynamicSharedMemory, " + loc + ", k.end - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id")
agg = {}
for name, grid, block, regs, ssm, dsm, lm, dur in db.execute(q):
    key = (name[:40], block, regs, ssm, dsm, lm)
    a = agg.setdefault(key, [0, 0.0, 0])
    a[0] += 1
    a[1] += dur
    a[2] = max(a[2], grid)
# the A100 (sm_80): 64 warps, 32 blocks, 65536 registers (256 per warp at a
# time) and 164 KiB of shared memory (1 KiB per block reserved, 128 B at a
# time) per multiprocessor
print("%-40s %7s %9s %7s %6s %5s %7s %7s %6s %6s %5s" % ("kernel", "launches", "mean ms", "grid", "block", "regs", "smem B", "local B", "blocks", "warps", "occ"))
for (name, block, regs, ssm, dsm, lm), (cnt, tot, grid) in sorted(agg.items(), key=lambda x: -x[1][1])[:12]:
    wpb = math.ceil(block / 32)
    rpw = math.ceil(max(regs, 1) * 32 / 256) * 256
    by_regs = (65536 // rpw) // wpb if rpw * wpb <= 65536 else 0
    sm = ssm + dsm
    by_smem = 167936 // (math.ceil((sm + 1024) / 128) * 128)
    blocks = min(32, 64 // wpb, by_regs, by_smem)
    print("%-40s %7d %9.3f %7d %6d %5d %7d %7d %6d %6d %4.0f%%" % (name, cnt, tot / cnt / 1e6, grid, block, regs, sm, lm, blocks, blocks * wpb, 100.0 * blocks * wpb / 64))
PY
      done
      ;;
    step)
      FORCE="--current $D/current.ww3 --level $D/level.ww3 --ice $D/ice.ww3 --nest $D/nest.ww3 --wind $D/wind.ww3 --sources $P"
      echo "== the adjoint of whole steps against their tangent (grid v5 K=4, f64)"
      peak step $B/hww3-prop adj-step $G --restart $R $FORCE --steps ${STEPS:-6}
      ;;
    ice)
      I=$S/struct/iri_arc
      echo "== CUDA C adjoint of the ice step and the reflection against the CubeCL tangent (ARC-15KM harness)"
      $B/hww3-src adj-ice $I/harness2.bin --params $I/st4.params --nml $S/struct/iri/work/namelists_IRIGLOB-7M.nml         --grid-nml $S/struct/iri/work/ww3_grid.nml.ARC-15KM --data $S/struct/iri/data
      ;;
    icestep)
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      GA=$S/struct/grids/ARC-15KM
      FA=$S/struct/forcing/ARC-15KM
      $B/hww3-src build-params $GA $NM $O/src_arc.params > /dev/null || exit 1
      echo "== the adjoint of whole steps with the ice step and the reflection against their tangent (ARC-15KM, f64)"
      peak icestep $B/hww3-prop adj-step $GA --restart $S/struct/restarts/ARC-15KM_2019010106.ww3 --wind $FA/wind.ww3         --current $FA/current.ww3 --ice $FA/ice.ww3 --sources $O/src_arc.params --ice-ref $NM --steps ${STEPS:-4} --k1 ${K1:-2}
      rm -f $O/src_arc.params
      ;;
    uqprop)
      A=$S/struct/agent_uq
      FA="--wind $A/forcing/wind_ARC-15KM.ww3 --current $A/forcing/current_ARC-15KM.ww3 --ice $A/forcing/ice_ARC-15KM.ww3"
      if [[ " ${UQGRIDS:-arc iri} " == *" arc "* ]]; then
        echo "== CUDA C adjoint of the UQ propagation against its tangent (ARC-15KM, f64)"
        peak uqprop_arc $B/hww3-prop adj-prop $A/grids/ARC-15KM_uq --restart $A/restarts/ARC-15KM_2019010106_uq.ww3 $FA
      fi
      if [[ " ${UQGRIDS:-arc iri} " == *" iri "* ]]; then
        # (no forcing: those of the UQ runs end before the restart of 4 January)
        echo "== the same on IRIGLOB-7M without forcing (refraction, frequency shift, geographic step)"
        peak uqprop_iri $B/hww3-prop adj-prop $A/grids/IRIGLOB-7M_uq --restart $A/restarts/IRIGLOB-7M_2019010400_uq.ww3 --only theta,k,geo
      fi
      ;;
    uqstep)
      A=$S/struct/agent_uq
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      $B/hww3-src build-params $A/grids/ARC-15KM_uq $NM $O/src_arcuq.params > /dev/null || exit 1
      FA="--wind $A/forcing/wind_ARC-15KM.ww3 --current $A/forcing/current_ARC-15KM.ww3 --ice $A/forcing/ice_ARC-15KM.ww3"
      echo "== the adjoint of whole steps on the UQ scheme of ARC-15KM with the sources, the ice step and the reflection (f64)"
      peak uqstep $B/hww3-prop adj-step $A/grids/ARC-15KM_uq --restart $A/restarts/ARC-15KM_2019010106_uq.ww3 $FA         --sources $O/src_arcuq.params --ice-ref $NM --steps ${STEPS:-2} --k1 ${K1:-1}
      rm -f $O/src_arcuq.params
      ;;
    uqbnd)
      A=$S/struct/agent_uq
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      $B/hww3-src build-params $A/grids/ARC-15KM_uq $NM $O/src_arcuq.params > /dev/null || exit 1
      FA="--wind $A/forcing/wind_ARC-15KM.ww3 --current $A/forcing/current_ARC-15KM.ww3 --ice $A/forcing/ice_ARC-15KM.ww3"
      RA="$A/grids/ARC-15KM_uq --restart $A/restarts/ARC-15KM_2019010106_uq.ww3 $FA"
      echo "== the adjoint of the UQ propagation with boundary data that depend on the state (ARC-15KM, f64)"
      peak uqbnd_prop $B/hww3-prop adj-prop $RA --boundary
      echo "== the adjoint of whole steps with boundary data that depend on the state, roomy plan (ARC-15KM, f64)"
      peak uqbnd_roomy $B/hww3-prop adj-step $RA --sources $O/src_arcuq.params --ice-ref $NM --steps ${STEPS:-2} --k1 ${K1:-1} --boundary --roomy
      echo "== the same with the tight plan of the memory"
      peak uqbnd_tight $B/hww3-prop adj-step $RA --sources $O/src_arcuq.params --ice-ref $NM --steps ${STEPS:-2} --k1 ${K1:-1} --boundary --tight
      rm -f $O/src_arcuq.params
      ;;
    iristep)
      A=$S/struct/agent_uq
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      RST=$A/runs/mchain_4715277/rst_06
      g=IRIGLOB-7M
      $B/hww3-src build-params $A/grids/${g}_uq $NM $O/src_iri.params > /dev/null || exit 1
      FI="--wind $A/forcing/wind_$g.ww3 --current $A/forcing/current_$g.ww3"
      [ -f $A/forcing/ice_$g.ww3 ] && FI="$FI --ice $A/forcing/ice_$g.ww3"
      echo "== the adjoint of whole steps of IRIGLOB-7M alone, tight plan of the memory (f64)"
      peak iristep $B/hww3-prop adj-step $A/grids/${g}_uq --restart $RST/restart_$g.ww3 --restart-struct $FI --sources $O/src_iri.params --ice-ref $NM --steps ${STEPS:-1} --k1 1
      rm -f $O/src_iri.params
      ;;
    multi)
      A=$S/struct/agent_uq
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      RST=$A/runs/mchain_4715277/rst_06
      echo '{"grids": [' > $O/conf.json
      sep=""
      for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
        $B/hww3-src build-params $A/grids/${g}_uq $NM $O/$g.params > /dev/null || exit 1
        F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
        [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
        echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$NM\"}" >> $O/conf.json
        sep=","
      done
      echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
      echo "== the adjoint of the coupled IRI grids against their tangent (f64)"
      peak multi $B/hww3-prop adj-multi $O/conf.json --hours ${HOURS:-1} --k1 ${KM:-1} --only ${DIRS:-spectrum,BETAMAX}
      rm -f $O/*.params
      ;;
    cplgrad)
      A=$S/struct/agent_uq
      NM=$S/struct/iri/work/namelists_IRIGLOB-7M.nml
      RST=$A/runs/mchain_4715277/rst_06
      PY=$S/pyenv/bin/python
      HC=${HOURS:-1}
      echo '{"grids": [' > $O/conf.json
      sep=""
      for g in IRIGLOB-7M ARC-15KM ANTARC-15KM; do
        $B/hww3-src build-params $A/grids/${g}_uq $NM $O/$g.params > /dev/null || exit 1
        F="\"wind\": \"$A/forcing/wind_$g.ww3\", \"current\": \"$A/forcing/current_$g.ww3\""
        [ -f $A/forcing/ice_$g.ww3 ] && F="$F, \"ice\": \"$A/forcing/ice_$g.ww3\""
        echo "$sep{\"name\": \"$g\", \"dir\": \"$A/grids/${g}_uq\", \"restart\": \"$RST/restart_$g.ww3\", $F, \"sources\": \"$O/$g.params\", \"ice_ref\": \"$NM\"}" >> $O/conf.json
        sep=","
      done
      echo "], \"restart_struct\": true, \"scrip\": [\"$A/scrip/002_001\", \"$A/scrip/003_001\"]}" >> $O/conf.json
      echo "== the gradient of the coupled IRI grids by the adjoint against the tangent of multi (f64, $HC h)"
      $B/hww3-prop multi $O/conf.json --f64 --out64 --hours $HC --out $O/mval 2>&1 | grep -E "sync intervals|rror"
      peak cplval $B/hww3-prop adj-grad-multi $O/conf.json --hours $HC --value-out $O/aval 2>&1 | grep -E "value run|rror|GPU memory"
      echo "-- the value run of the adjoint against multi"
      $PY scripts/m4_cplgrad.py same $O/conf.json $O/mval $O/aval
      $PY scripts/m4_cplgrad.py seeds $O/conf.json $O/aval $O/seeds
      $B/hww3-prop multi $O/conf.json --f64 --out64 --hours $HC --tangent BETAMAX --out $O/mtl 2>&1 | grep -E "sync intervals|rror"
      peak cplgrad $B/hww3-prop adj-grad-multi $O/conf.json --hours $HC --seeds $O/seeds --k1 1 > $O/adj.txt 2>&1
      grep -v '^{' $O/adj.txt | grep -vE "^restart |^sources:|^tangent: rel|^ice and refl|^UQ scheme"
      echo "-- dJ/dln BETAMAX of the adjoint against the tangent"
      $PY scripts/m4_cplgrad.py dot $O/conf.json $O/seeds $O/mtl $O/adj.txt BETAMAX
      peak cplckpt $B/hww3-prop adj-grad-multi $O/conf.json --hours $HC --seeds $O/seeds --k1 1 --ckpt-dir $O/ckpt > $O/adjd.txt 2>&1
      grep -E "adj-grad-multi from|rror" $O/adjd.txt
      echo "-- the gradient with the checkpoints on disk against the one in host memory"
      $PY scripts/m4_cplgrad.py samegrad $O/adj.txt $O/adjd.txt
      # the large outputs (the seeds and the logs stay)
      rm -rf "${O:?}/ckpt" "${O:?}/mval" "${O:?}/aval" "${O:?}/mtl"
      ;;
    prop)
      FORCE="--current $D/current.ww3 --level $D/level.ww3 --ice $D/ice.ww3 --nest $D/nest.ww3 --wind $D/wind.ww3 --sources $P"
      echo "== the CUDA C adjoint of the propagation against the tangent kernels (grid v5 K=4, f64)"
      peak prop $B/hww3-prop adj-prop $G --restart $R $FORCE
      ;;
    geo)
      FORCE="--current $D/current.ww3 --level $D/level.ww3 --ice $D/ice.ww3 --nest $D/nest.ww3 --wind $D/wind.ww3 --sources $P"
      echo "== one geographic sub-step: CubeCL value, tangent, hand-written adjoint, Burn autodiff"
      peak geo $B/hww3-prop adj-geo $G --restart $R $FORCE --f64 --ik ${IK:-12} --reps ${REPS:-20} ${GEOOPT}
      ;;
  esac
done
