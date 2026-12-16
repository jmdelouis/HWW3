!> Harness of the GQM nonlinear interactions of WW3 7.x (INSNLGQM and
!> W3SNLGQM of w3snl1md.F90, switch NL1 with &SNL1 IQTYPE <= 0): builds the
!> tables for a spectral grid and the GQM parameters given on the command
!> line, then calls W3SNLGQM on a set of analytic spectra, and writes the
!> tables, the inputs and the outputs for `hww3-src check-gqm`.
!>
!> The routines are those of WW3, unchanged: scripts/gqm_ref_hpc.sh copies
!> the module variables of the GQM and the routines W3SNLGQM, COUPLE,
!> GAULEG, F1F1F1 and INSNLGQM from w3snl1md.F90 into gqm_ww3.inc, which
!> this file includes. Stub modules give them the variables they use from
!> CONSTANTS, W3GDATMD and W3SERVMD.
!>
!> usage: gqm_harness OUT NK NTH FR1 XFR NF1 NT1 NQ_OM2 THRSAT THRCOU
!>                    AMP1 AMP2 AMP3 AMP4 TAILNL
!>
!> Output (stream, native little-endian): "HWW3GQM1"; int32 NK NTH NSP
!> NF1 NT1 NQ NCONF NCONFM DIMBUF; real32 FR1 XFR THRSAT THRCOU AMP(4)
!> TAILNL DTH; int32 IDCONF(NCONF,3) K_IF1(NF1) K_1P(NT1,NF1) K_1M,
!> then K_IF2 K_IF3 K_1P2P K_1P3M K_1P2M K_1P3P K_1M2P K_1M3M K_1M2M
!> K_1M3P (NQ,NT1,NF1); real64 TB_V14(NF1), TB_V24 TB_V34 TB_TPM TB_TMP
!> TB_FAC (NQ,NT1,NF1); int32 F_POIN T_POIN (DIMBUF); real64 F_COEF F_PROJ
!> TB_SCA (DIMBUF); real32 SIG(1:NK) CG(1:NK); then NSP records of real32
!> A(NTH,NK) S(NTH,NK) D(NTH,NK).

MODULE CONSTANTS
  REAL, PARAMETER :: GRAV = 9.806
  REAL, PARAMETER :: PI = 3.141592653589793
  REAL, PARAMETER :: TPI = 2.0 * PI
END MODULE CONSTANTS

MODULE W3GDATMD
  INTEGER :: NK, NTH, GQNF1, GQNT1, GQNQ_OM2
  REAL :: DTH, XFR, FR1, GQTHRSAT, GQTHRCOU, GQAMP(4), NLTAIL
  REAL, ALLOCATABLE :: SIG(:)
END MODULE W3GDATMD

MODULE W3SERVMD
CONTAINS
  SUBROUTINE STRACE (IENT, SNAME)
    INTEGER, INTENT(INOUT) :: IENT
    CHARACTER(*), INTENT(IN) :: SNAME
  END SUBROUTINE STRACE
END MODULE W3SERVMD

MODULE GQMREF
  IMPLICIT NONE
  PUBLIC
#include "gqm_ww3.inc"
END MODULE GQMREF

PROGRAM GQM_HARNESS
  USE CONSTANTS, ONLY: GRAV, TPI
  USE W3GDATMD
  USE GQMREF
  IMPLICIT NONE
  INTEGER, PARAMETER :: NSP = 24
  CHARACTER(256) :: ARG, OUT
  INTEGER :: IK, ITH, ISP, NU, DIMBUF
  REAL :: SIGMA, FP, THM, SPR, HS, X
  REAL, ALLOCATABLE :: A(:,:), S(:,:), D(:,:), CG(:), WN(:)
  DOUBLE PRECISION :: FR, TH, E, G, DIR
  !
  CALL GET_COMMAND_ARGUMENT(1, OUT)
  CALL GET_COMMAND_ARGUMENT(2, ARG); READ (ARG,*) NK
  CALL GET_COMMAND_ARGUMENT(3, ARG); READ (ARG,*) NTH
  CALL GET_COMMAND_ARGUMENT(4, ARG); READ (ARG,*) FR1
  CALL GET_COMMAND_ARGUMENT(5, ARG); READ (ARG,*) XFR
  CALL GET_COMMAND_ARGUMENT(6, ARG); READ (ARG,*) GQNF1
  CALL GET_COMMAND_ARGUMENT(7, ARG); READ (ARG,*) GQNT1
  CALL GET_COMMAND_ARGUMENT(8, ARG); READ (ARG,*) GQNQ_OM2
  CALL GET_COMMAND_ARGUMENT(9, ARG); READ (ARG,*) GQTHRSAT
  CALL GET_COMMAND_ARGUMENT(10, ARG); READ (ARG,*) GQTHRCOU
  CALL GET_COMMAND_ARGUMENT(11, ARG); READ (ARG,*) GQAMP(1)
  CALL GET_COMMAND_ARGUMENT(12, ARG); READ (ARG,*) GQAMP(2)
  CALL GET_COMMAND_ARGUMENT(13, ARG); READ (ARG,*) GQAMP(3)
  CALL GET_COMMAND_ARGUMENT(14, ARG); READ (ARG,*) GQAMP(4)
  CALL GET_COMMAND_ARGUMENT(15, ARG); READ (ARG,*) NLTAIL
  !
  ! spectral grid as W3GRID (w3gridmd.F90)
  DTH = TPI / REAL(NTH)
  ALLOCATE (SIG(0:NK+1), CG(NK), WN(NK), A(NTH,NK), S(NTH,NK), D(NTH,NK))
  SIGMA = FR1 * TPI / XFR**2
  DO IK = 0, NK+1
    SIGMA = SIGMA * XFR
    SIG(IK) = SIGMA
  END DO
  DO IK = 1, NK
    WN(IK) = SIG(IK)**2 / GRAV
    CG(IK) = 0.5 * GRAV / SIG(IK)
  END DO
  !
  CALL INSNLGQM
  !
  DIMBUF = SIZE(F_POIN)
  OPEN (NEWUNIT=NU, FILE=TRIM(OUT), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE')
  WRITE (NU) 'HWW3GQM1'
  WRITE (NU) NK, NTH, NSP, GQNF1, GQNT1, GQNQ_OM2, NCONF, GQNF1*GQNT1*GQNQ_OM2, DIMBUF
  WRITE (NU) FR1, XFR, GQTHRSAT, GQTHRCOU, GQAMP, NLTAIL, DTH
  WRITE (NU) IDCONF(1:NCONF,1), IDCONF(1:NCONF,2), IDCONF(1:NCONF,3)
  WRITE (NU) K_IF1, K_1P, K_1M
  WRITE (NU) K_IF2, K_IF3, K_1P2P, K_1P3M, K_1P2M, K_1P3P, K_1M2P, K_1M3M, K_1M2M, K_1M3P
  WRITE (NU) TB_V14, TB_V24, TB_V34, TB_TPM, TB_TMP, TB_FAC
  WRITE (NU) F_POIN, T_POIN, F_COEF, F_PROJ, TB_SCA
  WRITE (NU) SIG(1:NK), CG
  !
  ! analytic spectra: Gaussian peaks in frequency (peak FP, relative width
  ! 0.07 to 0.2), cos^2s in direction, one or two systems, amplitudes from
  ! below GQMTHRSAT to above the cap of GQAMP; the last two have energy up
  ! to the last frequency
  DO ISP = 1, NSP
    X = REAL(ISP - 1) / REAL(NSP - 1)
    FP = 0.05 + 0.30 * X
    IF (ISP .GE. NSP - 1) FP = FR1 * XFR**(NK - 3)
    THM = 0.7 * REAL(ISP)
    SPR = 2.0 + 10.0 * MOD(REAL(ISP) * 0.37, 1.0)
    HS = 10.0**(-4.0 + 4.5 * MOD(REAL(ISP) * 0.61, 1.0))
    DO IK = 1, NK
      FR = DBLE(SIG(IK)) / DBLE(TPI)
      E = DBLE(HS) * EXP(-((FR - FP) / ((0.07D0 + 0.13D0 * X) * FP))**2)
      IF (MOD(ISP, 3) .EQ. 0) E = E + 0.3D0 * DBLE(HS) * EXP(-((FR - 1.7D0 * FP) / (0.1D0 * FP))**2)
      DO ITH = 1, NTH
        TH = DBLE(DTH) * DBLE(ITH - 1)
        DIR = MAX(0.D0, COS(0.5D0 * (TH - DBLE(THM))))**(2.D0 * SPR)
        IF (MOD(ISP, 3) .EQ. 0) DIR = DIR + 0.5D0 * MAX(0.D0, COS(0.5D0 * (TH - DBLE(THM) - 2.D0)))**8
        G = E * DIR * DBLE(CG(IK)) / DBLE(SIG(IK))
        A(ITH, IK) = REAL(G)
      END DO
    END DO
    CALL W3SNLGQM (A, CG, WN, 1000., S, D)
    WRITE (NU) A, S, D
  END DO
  CLOSE (NU)
  WRITE (*,'(A,I5,A,I5,A,I3,A)') ' gqm_harness: NCONF', NCONF, ' of', GQNF1*GQNT1*GQNQ_OM2, ',', NSP, ' spectra'
END PROGRAM GQM_HARNESS
