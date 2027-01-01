//go:build nofetch

package main

// A server without the module that downloads a model's files (make DOWNLOADS=0).
// An image that carries its model has nothing to download, and no certificates to check a
// server's with: its server is built with -tags nofetch (Dockerfile, scripts/gpu/container.sh)
// and has no code for it. fetch.go is the real thing.

import (
	"crypto/tls"
	"log/slog"
	"net"

	"llm-asm/server/internal/settings"
)

func fetchFiles(cfg *Config, _ *tls.Config, log *slog.Logger) (func() (net.Listener, error), int) {
	for _, name := range []string{"TIE_MODEL_URL", "TIE_PLE_URL", "TIE_MTP_URL"} {
		if settings.Get(name) != "" {
			log.Error("model files", "err", name+" is set, and this server was built without downloads, as in an image that carries its model: "+
				"take one that downloads its model, or mount the file and name it with TIE_MODEL_PATH (docs/DISTRIBUTION.md, \"Fetch rows\")")
			return nil, 2
		}
	}
	return listenOn(*cfg), 0
}
