//go:build nofetch

package main

// An image that carries its model has nothing to download, and no certificates to check a
// server's with: its server is built with -tags nofetch (Dockerfile, scripts/gpu/container.sh)
// and has no code for it. fetch.go is the real thing.

import (
	"crypto/tls"
	"log/slog"
	"net"
	"os"
)

func fetchFiles(cfg Config, _ *tls.Config, log *slog.Logger) (func() (net.Listener, error), int) {
	for _, name := range []string{"MODEL_URL", "PLE_URL"} {
		if os.Getenv(name) != "" {
			log.Error("model files", "err", name+" is set, and this image carries its model and downloads none: "+
				"take one that downloads its model, or mount the file and name it with MODEL_PATH (docs/DISTRIBUTION.md, \"Fetch rows\")")
			return nil, 2
		}
	}
	return listenOn(cfg), 0
}
