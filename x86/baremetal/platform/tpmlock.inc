; generated from server/internal/attest/tpmlock.go; do not edit (go test -run TestLockInclude -args -write, in server/internal/attest)
%define LOCK_PROPERTY 0x200
%define LOCK_ANSWER 0x1B
%define LOCK_NAME 0x13
%define LOCK_VALUE 0x17
%define LOCK_IS 0x200
%define LOCK_MASK 0x204
section .rodata
%define LOCK_ASK_TAG 0x8001
%define LOCK_ASK_CODE 0x17A
%define LOCK_ASK_LEN 12
lock_ask: db 0, 0, 0, 6, 0, 0, 2, 0, 0, 0, 0, 1
%define LOCK_END_TAG 0x8002
%define LOCK_END_CODE 0x139
%define LOCK_END_LEN 17
lock_end: db 64, 0, 0, 10, 0, 0, 0, 9, 64, 0, 0, 9, 0, 0, 0, 0, 0
lock_ended: db "the TPM had locked itself (hard stops, or wrong passwords): DictionaryAttackLockReset", 0
lock_kept: db "the TPM has locked itself (hard stops, or wrong passwords), and somebody has set a password for ending that", 0
