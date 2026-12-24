// sys.s -- the one door to the system: sys_call(x8 = number, x0-x5) -> x0
// (the result, or -errno).  The test links tests/sys_model.s in its place,
// which asks a model of NVIDIA's driver instead.  An ioctl's x3 is the size
// of what x2 points to: the system ignores it, the model needs it.
        .include "spark.inc"
        .text
        .globl  sys_call
sys_call:
        svc     #0
        ret
        .section .note.GNU-stack, "", %progbits
