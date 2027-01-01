//go:build !unix

package splitnet

import "errors"

func (g *Group) sockets() error { return errors.New("the engine runs on Linux") }
