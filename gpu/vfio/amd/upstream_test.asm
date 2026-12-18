; gpu/vfio/amd/upstream_test.asm -- one of upstream's gfx1100 test programs
; (00-engine/kernels/gfx1032/test_*.asm, assembled for gfx1100 as upstream's
; gfx1100 Makefile does: -DGFX1100, gfx1100's kernels first on the include
; path), unchanged, linked against kfd_shim.o (TIE's own V710 driver) instead
; of kfd.o. Its "syscall" goes through amdvf_syscall, so that its exit
; releases the VF first. scripts/gpu/amdvf.sh: -DTEST_SOURCE='"test_gemv.asm"'.
extern amdvf_syscall
%define syscall call amdvf_syscall
%include TEST_SOURCE
