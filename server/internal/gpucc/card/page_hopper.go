//go:build linux && amd64 && hopper

package card

import _ "embed"

//go:embed launch90.page
var page []byte // gpu/cc/page.asm, for an H100: a test build (scripts/gpu/cc.sh, HOPPER=1)

var doorbellParams = []byte{1, 0} // {through BAR1, not the privileged page}
