/* HACL*'s own configure would write this file: which of its code to take. Portable C, and C for vectors of
   128 bits, which every CPU has that an image runs on (SSE4.2, NEON). */
#if defined(__aarch64__)
#define TARGET_ARCHITECTURE TARGET_ARCHITECTURE_ID_ARM8
#else
#define TARGET_ARCHITECTURE TARGET_ARCHITECTURE_ID_X64
#endif
#define HACL_CAN_COMPILE_UINT128 1
#define HACL_CAN_COMPILE_VEC128 1
#define LINUX_NO_EXPLICIT_BZERO
