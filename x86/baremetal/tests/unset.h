/* unset.h -- variables of the images that a request's code reads and that other parts of an image set: for the test programs
 * that link the first without the second (answer_drv.c, vec_attack.c).  They are zero, as in an image that has just started.
 * all_vars in the Makefile looks that none is missing: it would be read at address 0 */
#define UNSET __attribute__((weak))
UNSET u64 g_boot_ticks[16], g_boot_ms[16], g_power_cut, g_anew, g_steps_ns, g_tcp_why, g_net_stat[64], g_net_ip, g_net_key[4], g_rest_tcb, g_tcp_cap_off, g_tcp_port, g_unprot,
	g_wd_beat[8], g_wd_lost, g_md_attest_open, g_md_disk_token, g_md_keep, g_vf_check, g_vf_state, g_mem_kept;
UNSET u8 g_tcp_hdr[256];
