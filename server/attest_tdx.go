//go:build attest && !nocvm

package main

import (
	"github.com/google/go-configfs-tsm/configfs/linuxtsm"

	"llm-asm/server/internal/attest"
)

// tdxGuest finds an Intel TDX guest's quotes: through the configfs-tsm report
// entry at dir (TIE_ATTEST_TSM, a container's), or else entries it makes itself.
func tdxGuest(dir string) (attest.TDXGuest, error) {
	if dir != "" {
		return attest.TSMEntryQuotes(dir)
	}
	c, err := linuxtsm.MakeClient()
	if err != nil {
		return nil, err
	}
	return attest.TSMQuotes(c)
}
