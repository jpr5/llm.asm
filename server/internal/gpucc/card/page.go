//go:build linux && amd64 && !hopper

package card

import _ "embed"

//go:embed launch.page
var page []byte // gpu/cc/page.asm

var doorbellParams []byte // none
