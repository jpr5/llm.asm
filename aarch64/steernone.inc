// steernone.inc -- in place of steerload.inc in an engine without the module that steers (STEERING=0; docs/STEERING.md): it says so, and stops,
// where somebody gives it a file, and no request can choose one. shared/steernone.inc is the same.
        .text
        .type steer_load, %function
steer_load:                                     // --steer
        ADDR    x1, msg_steer_none
        mov     w0, #2
        bl      write_cstr
        mov     w0, #78
        bl      sys_exit_group
        .size steer_load, . - steer_load

        .type steer_ask, %function
steer_ask:                                      // (steerload.inc) -> w0: 1 the request says nothing of steering, 0: it does
        ldr     w10, [x24]
        tst     w10, #WF_STEER
        cset    w0, eq
        ret
        .size steer_ask, . - steer_ask

        .section .rodata
msg_steer_none: .asciz "error: --steer: this engine was built without steering (tie build --steering, make STEERING=1)\n"
        .text
