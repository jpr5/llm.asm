//go:build tielive

package start

import "os"

// A build for a run on a real cloud (-tags tielive, never a release's). The machine turns itself
// off TIE_LIVE_MINUTES after each start, two hours without it, whatever happens to the computer that started it (on
// AWS that deletes it). Before the image it needs is published, the VM first makes it itself, from
// the Dockerfile that TIE_LIVE_DOCKERFILE names, as tie-live:test.
func init() {
	prepare = func(c *cloudConfig) error {
		minutes := os.Getenv("TIE_LIVE_MINUTES")
		if minutes == "" {
			minutes = "120"
		}
		c.WriteFiles = append(c.WriteFiles, file{"/etc/systemd/system/tie-live-end.service", "0644", "[Service]\nType=oneshot\nExecStart=/usr/sbin/shutdown -h now\n"},
			file{"/etc/systemd/system/tie-live-end.timer", "0644", "[Timer]\nOnBootSec=" + minutes + "min\n[Install]\nWantedBy=timers.target\n"})
		first := [][]string{{"systemctl", "enable", "--now", "tie-live-end.timer"}}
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
