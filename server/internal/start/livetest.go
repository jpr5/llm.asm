//go:build tielive

package start

import "os"

// A build for a run on a real cloud before the image it needs is published
// (-tags tielive, never a release's): the VM first makes the image itself, from the
// Dockerfile that TIE_LIVE_DOCKERFILE names, as tie-live:test. It turns itself off after two
// hours, whatever happens to the computer that started it (on AWS that deletes it).
func init() {
	prepare = func(c *cloudConfig) error {
		b, err := os.ReadFile(os.Getenv("TIE_LIVE_DOCKERFILE"))
		if err != nil {
			return err
		}
		c.WriteFiles = append(c.WriteFiles, file{"/opt/tie-live/Dockerfile", "0644", string(b)})
		c.Runcmd = append([][]string{{"shutdown", "-h", "+120"}, {"docker", "build", "-t", "tie-live:test", "/opt/tie-live"}}, c.Runcmd...)
		return nil
	}
}
