//go:build tielive

package start

import "os"

// A build for a run on a real cloud (-tags tielive, never a release's). The machine turns itself
// off after two hours, or TIE_LIVE_MINUTES, whatever happens to the computer that started it (on
// AWS that deletes it). Before the image it needs is published, the VM first makes it itself, from
// the Dockerfile that TIE_LIVE_DOCKERFILE names, as tie-live:test.
func init() {
	prepare = func(c *cloudConfig) error {
		minutes := os.Getenv("TIE_LIVE_MINUTES")
		if minutes == "" {
			minutes = "120"
		}
		first := [][]string{{"shutdown", "-h", "+" + minutes}}
		if f := os.Getenv("TIE_LIVE_DOCKERFILE"); f != "" {
			b, err := os.ReadFile(f)
			if err != nil {
				return err
			}
			c.WriteFiles = append(c.WriteFiles, file{"/opt/tie-live/Dockerfile", "0644", string(b)})
			first = append(first, []string{"docker", "build", "-t", "tie-live:test", "/opt/tie-live"})
		}
		c.Runcmd = append(first, c.Runcmd...)
		return nil
	}
}
