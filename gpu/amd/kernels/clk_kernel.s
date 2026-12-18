// kd: name=tie_clk karg=16 lds=0 vgprs=8 rsrc2=RSRC2_KARG_TGIDX
// Reference for clk_kernel.inc; assembled with llvm-mc -mcpu=gfx1100 to check its bytes.
  s_load_b64 s[4:5], s[0:1], 0x0
  s_load_b32 s6, s[0:1], 0x8
  s_sendmsg_rtn_b64 s[8:9], sendmsg(MSG_RTN_GET_REALTIME)
  s_getreg_b32 s10, hwreg(HW_REG_SHADER_CYCLES, 0, 20)
  s_waitcnt lgkmcnt(0)
  s_sub_u32 s6, s6, 1
  s_cmp_lg_u32 s6, 0
  s_cbranch_scc1 -3                // back to the s_sub_u32 (dwords from the next instruction)
  s_getreg_b32 s11, hwreg(HW_REG_SHADER_CYCLES, 0, 20)
  s_sendmsg_rtn_b64 s[12:13], sendmsg(MSG_RTN_GET_REALTIME)
  s_waitcnt lgkmcnt(0)
  v_mov_b32 v1, 0
  v_mov_b32 v2, s8
  v_mov_b32 v3, s9
  v_mov_b32 v4, s12
  v_mov_b32 v5, s13
  v_mov_b32 v6, s10
  v_mov_b32 v7, s11
  global_store_b64 v1, v[2:3], s[4:5]
  global_store_b64 v1, v[4:5], s[4:5] offset:8
  global_store_b64 v1, v[6:7], s[4:5] offset:16
  s_endpgm
