/* HACL*'s own configure would write this file. On x86-64 with Vale's assembly: the
   functions used here that need AES-NI, PCLMULQDQ, SSE4.1, MOVBE and AVX don't look for them, the
   image does at start. On ARM64 with its C code alone. */
#if defined(__aarch64__)
#define TARGET_ARCHITECTURE TARGET_ARCHITECTURE_ID_ARM8
#else
#define TARGET_ARCHITECTURE TARGET_ARCHITECTURE_ID_X64
#define HACL_CAN_COMPILE_VALE 1
#endif
#define HACL_CAN_COMPILE_UINT128 1
#define LINUX_NO_EXPLICIT_BZERO
