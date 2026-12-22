!> CPU timing of the nonlinear interactions of WW3 7.x: the DIA (W3SNL1 of
!> w3snl1md.F90, &SNL1 IQTYPE > 0) and the GQM (W3SNLGQM, IQTYPE <= 0), on
!> the spectra of a source-term harness file (hww3-wave/harness/src_harness.F90,
!> the file hww3-src check-gpu reads), the nodes shared among the OpenMP
!> threads (OMP_NUM_THREADS), to measure how each scheme scales with cores.
!>
!> The routines are those of WW3, unchanged: scripts/snl_time_hpc.slurm
!> copies the GQM module variables and routines (as scripts/gqm_ref_hpc.sh)
!> into gqm_ww3.inc and W3SNL1 into dia_ww3.inc, which this file includes.
!> Stub modules give them the variables they use; the DIA tables (IP11 to
!> SWG8, AF11, DAL1 to DAL3) and the spectral grid come from the .params file
!> the harness wrote next to its output, the GQM tables from INSNLGQM.
!>
!> usage: snl_time_harness HARNESS PARAMS REPS NF1 NT1 NQ_OM2 THRSAT THRCOU
!>                         AMP1 AMP2 AMP3 AMP4 TAILNL [HS_THR WND_THR ...]
!> Each pair HS_THR WND_THR also times GQMDIA = 1 with these thresholds: the
!> W3SNL1 and W3SNLGQM of WW3, chosen or weighted by H_s and U10 as in the
!> GQMDIA branch (SNLMIX, written from docs/wave_model.md, not the source of
!> the branch).
!> Prints the time per call of each scheme (the mean over REPS sweeps of all
!> the nodes) and the ratio GQM / DIA.

MODULE CONSTANTS
  REAL, PARAMETER :: GRAV = 9.806
  REAL, PARAMETER :: PI = 3.141592653589793
  REAL, PARAMETER :: TPI = 2.0 * PI
  REAL, PARAMETER :: TPIINV = 1. / TPI
END MODULE CONSTANTS

MODULE W3GDATMD
  INTEGER :: NK, NTH, NSPEC, GQNF1, GQNT1, GQNQ_OM2
  REAL :: DTH, XFR, FR1, GQTHRSAT, GQTHRCOU, GQAMP(4), NLTAIL
  REAL :: FACHFE, KDCON, KDMN, SNLC1, SNLS1, SNLS2, SNLS3
  REAL, ALLOCATABLE :: SIG(:)
END MODULE W3GDATMD

MODULE W3ADATMD
  INTEGER :: NFR, NFRHGH, NSPECX, NSPECY
  INTEGER, ALLOCATABLE :: IP11(:), IP12(:), IP13(:), IP14(:), IM11(:), IM12(:), IM13(:), IM14(:)
  INTEGER, ALLOCATABLE :: IP21(:), IP22(:), IP23(:), IP24(:), IM21(:), IM22(:), IM23(:), IM24(:)
  INTEGER, ALLOCATABLE :: IC11(:), IC12(:), IC21(:), IC22(:), IC31(:), IC32(:), IC41(:), IC42(:)
  INTEGER, ALLOCATABLE :: IC51(:), IC52(:), IC61(:), IC62(:), IC71(:), IC72(:), IC81(:), IC82(:)
  REAL :: DAL1, DAL2, DAL3
  REAL :: AWG1, AWG2, AWG3, AWG4, AWG5, AWG6, AWG7, AWG8
  REAL :: SWG1, SWG2, SWG3, SWG4, SWG5, SWG6, SWG7, SWG8
  REAL, ALLOCATABLE :: AF11(:)
END MODULE W3ADATMD

MODULE W3SERVMD
CONTAINS
  SUBROUTINE STRACE (IENT, SNAME)
    INTEGER, INTENT(INOUT) :: IENT
    CHARACTER(*), INTENT(IN) :: SNAME
  END SUBROUTINE STRACE
END MODULE W3SERVMD

MODULE SNLREF
  IMPLICIT NONE
  PUBLIC
#include "gqm_ww3.inc"
#include "dia_ww3.inc"
END MODULE SNLREF

PROGRAM SNL_TIME_HARNESS
  USE CONSTANTS, ONLY: TPI
  USE W3GDATMD
  USE W3ADATMD
  USE SNLREF
  USE OMP_LIB, ONLY: OMP_GET_MAX_THREADS
  IMPLICIT NONE
  CHARACTER(256) :: ARG, FH, FP
  CHARACTER(8) :: MAGIC
  INTEGER :: NU, NNODE, NREC, I, IR, REPS, IK, HK, HTH, HSPEC, ITMP(4), ISEA
  INTEGER(8) :: C0, C1, CR
  REAL :: DTG, X
  REAL, ALLOCATABLE :: REC(:), A(:,:), CG(:,:), WN(:,:), DEP(:), KDM(:), S(:), D(:)
  REAL, ALLOCATABLE :: HS(:), U10(:)
  REAL :: HTHR, WTHR
  INTEGER :: IA, KIND1, NKIND(3)
  DOUBLE PRECISION :: TDIA, TGQM, TMIX, CHK
  !
  CALL GET_COMMAND_ARGUMENT(1, FH)
  CALL GET_COMMAND_ARGUMENT(2, FP)
  CALL GET_COMMAND_ARGUMENT(3, ARG); READ (ARG,*) REPS
  CALL GET_COMMAND_ARGUMENT(4, ARG); READ (ARG,*) GQNF1
  CALL GET_COMMAND_ARGUMENT(5, ARG); READ (ARG,*) GQNT1
  CALL GET_COMMAND_ARGUMENT(6, ARG); READ (ARG,*) GQNQ_OM2
  CALL GET_COMMAND_ARGUMENT(7, ARG); READ (ARG,*) GQTHRSAT
  CALL GET_COMMAND_ARGUMENT(8, ARG); READ (ARG,*) GQTHRCOU
  CALL GET_COMMAND_ARGUMENT(9, ARG); READ (ARG,*) GQAMP(1)
  CALL GET_COMMAND_ARGUMENT(10, ARG); READ (ARG,*) GQAMP(2)
  CALL GET_COMMAND_ARGUMENT(11, ARG); READ (ARG,*) GQAMP(3)
  CALL GET_COMMAND_ARGUMENT(12, ARG); READ (ARG,*) GQAMP(4)
  CALL GET_COMMAND_ARGUMENT(13, ARG); READ (ARG,*) NLTAIL
  !
  CALL READ_PARAMS(TRIM(FP))
  !
  OPEN (NEWUNIT=NU, FILE=TRIM(FH), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD', ACTION='READ')
  READ (NU) MAGIC, HK, HTH, HSPEC, NNODE, NREC, ITMP, DTG
  IF (MAGIC .NE. 'HWW3SRC1') STOP 'not a source-term harness file'
  IF (HK .NE. NK .OR. HTH .NE. NTH) STOP 'harness and params differ'
  ALLOCATE (REC(NREC), A(NSPEC, NNODE), CG(NK, NNODE), WN(NK, NNODE), DEP(NNODE), KDM(NNODE))
  ALLOCATE (S(NSPEC), D(NSPEC), HS(NNODE), U10(NNODE))
  DO I = 1, NNODE
    READ (NU) ISEA, REC
    ! inputs DW DEPTH ... (12), WN(NK), CG(NK), SPEC0(NSPEC); then spr4a
    ! EMEAN FMEAN FMEAN1 WNMEAN
    DEP(I) = REC(2)
    U10(I) = REC(4)
    HS(I) = 4. * SQRT(REC(12 + 2 * NK + NSPEC + 1))
    WN(:, I) = REC(13:12 + NK)
    CG(:, I) = REC(13 + NK:12 + 2 * NK)
    A(:, I) = REC(13 + 2 * NK:12 + 2 * NK + NSPEC)
    KDM(I) = REC(12 + 2 * NK + NSPEC + 4) * DEP(I)
  END DO
  CLOSE (NU)
  WRITE (*, '(A,I6,A,I4,A,I4,A,I3,A,I4)') ' nodes', NNODE, ', NK', NK, ', NTH', NTH, ', reps', REPS, &
       ', threads', OMP_GET_MAX_THREADS()
  !
  ! GQM tables on the same spectral grid (SIG(0:NK+1) from the params file)
  DTH = TPI / REAL(NTH)
  CALL SYSTEM_CLOCK(C0, CR)
  CALL INSNLGQM
  CALL SYSTEM_CLOCK(C1)
  WRITE (*, '(A,I6,A,F8.3,A)') ' INSNLGQM: NCONF', NCONF, ' in', DBLE(C1 - C0) / DBLE(CR), ' s'
  !
  ! one warm-up sweep each, then REPS sweeps
  CHK = 0.
  DO I = 1, NNODE
    CALL W3SNL1(A(:, I), CG(:, I), KDM(I), S, D)
    CHK = CHK + SUM(ABS(S))
    CALL W3SNLGQM(A(:, I), CG(:, I), WN(:, I), DEP(I), S, D)
    CHK = CHK + SUM(ABS(S))
  END DO
  CALL SYSTEM_CLOCK(C0, CR)
  DO IR = 1, REPS
    !$OMP PARALLEL DO SCHEDULE(DYNAMIC, 8) PRIVATE(S, D) REDUCTION(+:CHK)
    DO I = 1, NNODE
      CALL W3SNL1(A(:, I), CG(:, I), KDM(I), S, D)
      CHK = CHK + S(1 + MOD(I, NSPEC))
    END DO
    !$OMP END PARALLEL DO
  END DO
  CALL SYSTEM_CLOCK(C1)
  TDIA = DBLE(C1 - C0) / DBLE(CR) / DBLE(REPS) / DBLE(NNODE)
  CALL SYSTEM_CLOCK(C0, CR)
  DO IR = 1, REPS
    !$OMP PARALLEL DO SCHEDULE(DYNAMIC, 8) PRIVATE(S, D) REDUCTION(+:CHK)
    DO I = 1, NNODE
      CALL W3SNLGQM(A(:, I), CG(:, I), WN(:, I), DEP(I), S, D)
      CHK = CHK + S(1 + MOD(I, NSPEC))
    END DO
    !$OMP END PARALLEL DO
  END DO
  CALL SYSTEM_CLOCK(C1)
  TGQM = DBLE(C1 - C0) / DBLE(CR) / DBLE(REPS) / DBLE(NNODE)
  WRITE (*, '(A,ES11.4,A)') ' DIA (W3SNL1):   ', TDIA * 1.D6, ' us per node and call (wall time / nodes)'
  WRITE (*, '(A,ES11.4,A)') ' GQM (W3SNLGQM): ', TGQM * 1.D6, ' us per node and call (wall time / nodes)'
  WRITE (*, '(A,F9.2)') ' ratio GQM / DIA:', TGQM / TDIA
  DO IA = 14, COMMAND_ARGUMENT_COUNT() - 1, 2
    CALL GET_COMMAND_ARGUMENT(IA, ARG); READ (ARG,*) HTHR
    CALL GET_COMMAND_ARGUMENT(IA + 1, ARG); READ (ARG,*) WTHR
    NKIND = 0
    CALL SYSTEM_CLOCK(C0, CR)
    DO IR = 1, REPS
      !$OMP PARALLEL DO SCHEDULE(DYNAMIC, 8) PRIVATE(S, D, KIND1) REDUCTION(+:CHK, NKIND)
      DO I = 1, NNODE
        CALL SNLMIX(I, S, D, KIND1)
        NKIND(KIND1) = NKIND(KIND1) + 1
        CHK = CHK + S(1 + MOD(I, NSPEC))
      END DO
      !$OMP END PARALLEL DO
    END DO
    CALL SYSTEM_CLOCK(C1)
    TMIX = DBLE(C1 - C0) / DBLE(CR) / DBLE(REPS) / DBLE(NNODE)
    WRITE (*, '(A,F5.1,A,F5.1,A,ES11.4,A,3I6)') ' GQMDIA = 1 (', HTHR, ' m,', WTHR, ' m/s): ', TMIX * 1.D6, &
         ' us per node and call; nodes DIA, blend, GQM', NKIND / REPS
  END DO
  WRITE (*, '(A,ES12.5)') ' checksum', CHK

CONTAINS

  !> GQMDIA = 1 at node I: the DIA (K = 1), the GQM (K = 3) or both (K = 2)
  SUBROUTINE SNLMIX(I, S, D, K)
    INTEGER, INTENT(IN) :: I
    REAL, INTENT(OUT) :: S(NSPEC), D(NSPEC)
    INTEGER, INTENT(OUT) :: K
    REAL, PARAMETER :: F2 = 1.33333
    REAL :: S2(NSPEC), D2(NSPEC), RAT
    IF (HS(I) .LT. HTHR .AND. U10(I) .LT. WTHR) THEN
      K = 1
      CALL W3SNL1(A(:, I), CG(:, I), KDM(I), S, D)
    ELSE IF (HS(I) .GT. HTHR * F2 .OR. U10(I) .GT. WTHR * F2) THEN
      K = 3
      CALL W3SNLGQM(A(:, I), CG(:, I), WN(:, I), DEP(I), S, D)
    ELSE
      K = 2
      RAT = (HS(I) - HTHR) / (HTHR * (F2 - 1.)) * (U10(I) - WTHR) / (WTHR * (F2 - 1.))
      CALL W3SNL1(A(:, I), CG(:, I), KDM(I), S, D)
      CALL W3SNLGQM(A(:, I), CG(:, I), WN(:, I), DEP(I), S2, D2)
      S = (1. - RAT) * S + RAT * S2
      D = (1. - RAT) * D + RAT * D2
    END IF
  END SUBROUTINE SNLMIX

  SUBROUTINE READ_PARAMS(FNAME)
    CHARACTER(*), INTENT(IN) :: FNAME
    CHARACTER(8) :: MG
    CHARACTER(16) :: NM
    CHARACTER(1) :: T
    INTEGER :: U, ND, LB(3), SZ(3), N, IOS
    REAL, ALLOCATABLE :: R(:)
    INTEGER, ALLOCATABLE :: J(:)
    OPEN (NEWUNIT=U, FILE=FNAME, ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD', ACTION='READ')
    READ (U) MG
    IF (MG .NE. 'HWW3PAR1') STOP 'not a params file'
    DO
      READ (U, IOSTAT=IOS) NM, T, ND
      IF (IOS .NE. 0) EXIT
      READ (U) LB(1:ND), SZ(1:ND)
      N = PRODUCT(SZ(1:ND))
      IF (T .EQ. 'R') THEN
        IF (ALLOCATED(R)) DEALLOCATE (R)
        ALLOCATE (R(N))
        READ (U) R
        CALL SETR(NM, R, LB(1))
      ELSE
        IF (ALLOCATED(J)) DEALLOCATE (J)
        ALLOCATE (J(N))
        READ (U) J
        CALL SETI(NM, J, LB(1))
      END IF
    END DO
    CLOSE (U)
  END SUBROUTINE READ_PARAMS

  SUBROUTINE SETR(NM, R, LB)
    CHARACTER(16), INTENT(IN) :: NM
    REAL, INTENT(IN) :: R(:)
    INTEGER, INTENT(IN) :: LB
    SELECT CASE (TRIM(NM))
    CASE ('SIG'); ALLOCATE (SIG(LB:LB + SIZE(R) - 1)); SIG = R
    CASE ('XFR'); XFR = R(1)
    CASE ('FR1'); FR1 = R(1)
    CASE ('FACHFE'); FACHFE = R(1)
    CASE ('KDCON'); KDCON = R(1)
    CASE ('KDMN'); KDMN = R(1)
    CASE ('SNLC1'); SNLC1 = R(1)
    CASE ('SNLS1'); SNLS1 = R(1)
    CASE ('SNLS2'); SNLS2 = R(1)
    CASE ('SNLS3'); SNLS3 = R(1)
    CASE ('DAL1'); DAL1 = R(1)
    CASE ('DAL2'); DAL2 = R(1)
    CASE ('DAL3'); DAL3 = R(1)
    CASE ('AF11'); ALLOCATE (AF11(LB:LB + SIZE(R) - 1)); AF11 = R
    CASE ('AWG')
      AWG1 = R(1); AWG2 = R(2); AWG3 = R(3); AWG4 = R(4)
      AWG5 = R(5); AWG6 = R(6); AWG7 = R(7); AWG8 = R(8)
    CASE ('SWG')
      SWG1 = R(1); SWG2 = R(2); SWG3 = R(3); SWG4 = R(4)
      SWG5 = R(5); SWG6 = R(6); SWG7 = R(7); SWG8 = R(8)
    END SELECT
  END SUBROUTINE SETR

  SUBROUTINE SETI(NM, J, LB)
    CHARACTER(16), INTENT(IN) :: NM
    INTEGER, INTENT(IN) :: J(:)
    INTEGER, INTENT(IN) :: LB
    SELECT CASE (TRIM(NM))
    CASE ('NK'); NK = J(1)
    CASE ('NTH'); NTH = J(1)
    CASE ('NSPEC'); NSPEC = J(1)
    CASE ('NFR'); NFR = J(1)
    CASE ('NFRHGH'); NFRHGH = J(1)
    CASE ('NSPECX'); NSPECX = J(1)
    CASE ('NSPECY'); NSPECY = J(1)
    CASE ('IP11'); CALL SETA(IP11, J, LB)
    CASE ('IP12'); CALL SETA(IP12, J, LB)
    CASE ('IP13'); CALL SETA(IP13, J, LB)
    CASE ('IP14'); CALL SETA(IP14, J, LB)
    CASE ('IM11'); CALL SETA(IM11, J, LB)
    CASE ('IM12'); CALL SETA(IM12, J, LB)
    CASE ('IM13'); CALL SETA(IM13, J, LB)
    CASE ('IM14'); CALL SETA(IM14, J, LB)
    CASE ('IP21'); CALL SETA(IP21, J, LB)
    CASE ('IP22'); CALL SETA(IP22, J, LB)
    CASE ('IP23'); CALL SETA(IP23, J, LB)
    CASE ('IP24'); CALL SETA(IP24, J, LB)
    CASE ('IM21'); CALL SETA(IM21, J, LB)
    CASE ('IM22'); CALL SETA(IM22, J, LB)
    CASE ('IM23'); CALL SETA(IM23, J, LB)
    CASE ('IM24'); CALL SETA(IM24, J, LB)
    CASE ('IC11'); CALL SETA(IC11, J, LB)
    CASE ('IC12'); CALL SETA(IC12, J, LB)
    CASE ('IC21'); CALL SETA(IC21, J, LB)
    CASE ('IC22'); CALL SETA(IC22, J, LB)
    CASE ('IC31'); CALL SETA(IC31, J, LB)
    CASE ('IC32'); CALL SETA(IC32, J, LB)
    CASE ('IC41'); CALL SETA(IC41, J, LB)
    CASE ('IC42'); CALL SETA(IC42, J, LB)
    CASE ('IC51'); CALL SETA(IC51, J, LB)
    CASE ('IC52'); CALL SETA(IC52, J, LB)
    CASE ('IC61'); CALL SETA(IC61, J, LB)
    CASE ('IC62'); CALL SETA(IC62, J, LB)
    CASE ('IC71'); CALL SETA(IC71, J, LB)
    CASE ('IC72'); CALL SETA(IC72, J, LB)
    CASE ('IC81'); CALL SETA(IC81, J, LB)
    CASE ('IC82'); CALL SETA(IC82, J, LB)
    END SELECT
  END SUBROUTINE SETI

  SUBROUTINE SETA(V, J, LB)
    INTEGER, ALLOCATABLE, INTENT(INOUT) :: V(:)
    INTEGER, INTENT(IN) :: J(:)
    INTEGER, INTENT(IN) :: LB
    ALLOCATE (V(LB:LB + SIZE(J) - 1))
    V = J
  END SUBROUTINE SETA

END PROGRAM SNL_TIME_HARNESS
