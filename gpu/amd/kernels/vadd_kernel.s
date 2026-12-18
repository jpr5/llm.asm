// kd: name=tie_vadd karg=24 lds=0 vgprs=4 rsrc2=RSRC2_KARG_TGIDX
// Reference for vadd_kernel.inc; assembled with llvm-mc -mcpu=gfx1100 to check its bytes.
  s_load_b128 s[4:7], s[0:1], 0x0
  s_load_b64 s[8:9], s[0:1], 0x10
  s_lshl_b32 s10, s2, 8
  v_add_nc_u32 v0, s10, v0
  v_lshlrev_b32 v1, 2, v0
  s_waitcnt lgkmcnt(0)
  global_load_b32 v2, v1, s[4:5]
  global_load_b32 v3, v1, s[6:7]
  s_waitcnt vmcnt(0)
  v_add_nc_u32 v2, v2, v3
  global_store_b32 v1, v2, s[8:9]
  s_endpgm
