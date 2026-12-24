package start

import (
	"encoding/json"
	"fmt"
	"strings"
)

// What the VM does at its first boot, as cloud-init reads it: install Docker, then
// start one systemd service that runs the image. JSON is YAML too, and quoting is
// then encoding/json's business. Commands are lists, so no shell runs them.
//
// Nobody can log in: there is no user, no key and no ssh, and port 22 is not open.
// The TLS key is made in the VM at every start of the service, in memory (/run), so it
// is never on the disk. The service's messages go to the console, the one place to
// see why a server does not come up.

type file struct {
	Path        string `json:"path"`
	Permissions string `json:"permissions"`
	Content     string `json:"content"`
}

type cloudConfig struct {
	Users         []string   `json:"users"`
	SSHPwauth     bool       `json:"ssh_pwauth"`
	PackageUpdate bool       `json:"package_update"`
	Packages      []string   `json:"packages"`
	WriteFiles    []file     `json:"write_files"`
	Runcmd        [][]string `json:"runcmd"`
}

// prepare changes the configuration in a build for tests (livetest.go).
var prepare = func(*cloudConfig) error { return nil }

// CloudInit is the user data for s.
func CloudInit(s *Server) ([]byte, error) {
	device := "/dev/sev-guest"
	if s.Cloud == "azure" {
		device = "/dev/tpmrm0" // Azure's paravisor holds the vTPM, inside the hardware's protection
	}
	run := []string{"/usr/bin/docker", "run", "--rm", "--name", "tie", "--read-only", "--cap-drop=ALL",
		"--security-opt=no-new-privileges", "--log-driver=none", "-p", fmt.Sprintf("%d:%d", Port, Port),
		"-v", "/run/tie:/run/tie:ro", "--device", device,
		"-e", "TIE_ATTEST=1", "-e", "TIE_EXACT=1", "-e", fmt.Sprintf("LISTEN=:%d", Port),
		"-e", "TLS_CERT=/run/tie/tls.crt", "-e", "TLS_KEY=/run/tie/tls.key", "-e", "API_KEY_FILE=/run/tie/token", s.Image}
	unit := `[Unit]
Description=TIE server
Requires=docker.service
After=docker.service network-online.target
Wants=network-online.target

[Service]
RuntimeDirectory=tie
ExecStartPre=-/usr/sbin/modprobe sev-guest
ExecStartPre=/usr/bin/openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 3650 -subj /CN=tie -addext subjectAltName=DNS:tie -keyout /run/tie/tls.key -out /run/tie/tls.crt
ExecStartPre=/usr/bin/cp /etc/tie/token /run/tie/token
ExecStartPre=/usr/bin/chown -R 65532:65532 /run/tie ` + device + `
ExecStartPre=-/usr/bin/docker rm -f tie
ExecStart=` + strings.Join(run, " ") + `
ExecStop=/usr/bin/docker stop tie
Restart=always
RestartSec=10
TimeoutStartSec=infinity
StandardOutput=journal+console
StandardError=journal+console

[Install]
WantedBy=multi-user.target
`
	c := cloudConfig{
		Users:         []string{},
		PackageUpdate: true,
		Packages:      []string{"docker.io"},
		WriteFiles: []file{
			{"/etc/tie/token", "0400", s.Token + "\n"},
			{"/etc/systemd/system/tie.service", "0644", unit},
		},
		Runcmd: [][]string{
			{"systemctl", "disable", "--now", "ssh.socket", "ssh.service"},
			{"systemctl", "daemon-reload"},
			{"systemctl", "enable", "--now", "--no-block", "tie.service"},
		},
	}
	if err := prepare(&c); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(c, "", " ")
	if err != nil {
		return nil, err
	}
	return append([]byte("#cloud-config\n"), append(b, '\n')...), nil
}
