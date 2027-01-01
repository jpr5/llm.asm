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
	Bootcmd       [][]string `json:"bootcmd,omitempty"`
	PackageUpdate bool       `json:"package_update"`
	Packages      []string   `json:"packages"`
	WriteFiles    []file     `json:"write_files"`
	Runcmd        [][]string `json:"runcmd"`
}

// prepare changes the configuration in a build for tests (livetest.go).
var prepare = func(*cloudConfig) error { return nil }

// GaveUp is on the console once the service has failed five times and is not tried again.
const GaveUp = "tie-server-gave-up"

// cloudInit is the user data for a container.
//
// RestartMode=direct: without it systemd starts OnFailure's unit after every failure, not
// only after the last, and tie start would give up a server that comes up at the second try.
//
// The chown names the files and not /run/tie: systemd gives a runtime directory whose
// owner has changed back to root, with everything in it, before each command.
func cloudInit(s *Server) ([]byte, error) {
	device, driver := "/dev/sev-guest", "ExecStartPre=-/usr/sbin/modprobe sev-guest\n"
	if s.Cloud == "azure" {
		device, driver = "/dev/tpmrm0", "" // Azure's paravisor holds the vTPM, inside the hardware's protection
	}
	run := []string{"/usr/bin/docker", "run", "--rm", "--name", "tie", "--read-only", "--cap-drop=ALL",
		"--security-opt=no-new-privileges", "--log-driver=none", "-p", fmt.Sprintf("%d:%d", s.Port(), s.Port()),
		"-v", "/run/tie:/run/tie:ro", "--device", device,
		"-e", "TIE_ATTEST=1", "-e", "TIE_EXACT=1", "-e", fmt.Sprintf("TIE_LISTEN=:%d", s.Port()),
		"-e", "TIE_TLS_CERT=/run/tie/tls.crt", "-e", "TIE_TLS_KEY=/run/tie/tls.key", "-e", "TIE_API_KEY_FILE=/run/tie/token",
		// the evidence goes to whoever asks, so that tie sends the token only after it has checked it
		"-e", "TIE_ATTEST_OPEN=1", "-e", "TIE_ATTEST_MACHINE_SECRET_FILE=/run/tie/machine", s.Image}
	c := config(service{
		before: driver,
		copied: "/etc/tie/token /etc/tie/machine",
		owned:  "/run/tie/token /run/tie/machine",
		device: " " + device,
		run:    run,
	}, file{"/etc/tie/token", "0400", s.Token + "\n"}, file{"/etc/tie/machine", "0400", s.Secret + "\n"})
	c.Bootcmd = offAfter(s)
	if err := prepare(&c); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(c, "", " ")
	if err != nil {
		return nil, err
	}
	return append([]byte("#cloud-config\n"), append(b, '\n')...), nil
}

// offAfter switches the machine off by itself on AWS, which then deletes it (aws.Create). The other
// clouds do it from outside. It is the first thing at each start, and neither unit waits for
// anything, so a machine that hangs on its way up ends too. systemctl talks to systemd itself:
// systemd-run would wait here for the message bus, which starts only after this (seen on AWS).
func offAfter(s *Server) [][]string {
	if s.Cloud != "aws" || s.OffAfter == 0 {
		return nil
	}
	return [][]string{{"sh", "-c", fmt.Sprintf(`mkdir -p /run/systemd/system && cd /run/systemd/system || exit
printf '[Unit]\nDefaultDependencies=no\n[Timer]\nOnBootSec=%dmin\n' > tie-off.timer
printf '[Unit]\nDefaultDependencies=no\n[Service]\nType=oneshot\nExecStart=/usr/bin/systemctl poweroff\n' > tie-off.service
systemctl daemon-reload
systemctl start --no-block tie-off.timer`, s.OffAfter)}}
}

// service is what differs between the containers' units.
type service struct {
	before, after string // commands before the TLS key is made, and before the container starts
	copied, owned string // the files that go to /run/tie, and as they are called there
	device        string // what else the server's user gets
	run           []string
}

// config is the machine's configuration with files and the unit of one container.
func config(v service, files ...file) cloudConfig {
	unit := `[Unit]
Description=TIE server
Requires=docker.service
After=docker.service network-online.target
Wants=network-online.target
StartLimitIntervalSec=600
StartLimitBurst=5
OnFailure=tie-gave-up.service

[Service]
RuntimeDirectory=tie
` + v.before + `ExecStartPre=/usr/bin/openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 3650 -subj /CN=tie -addext subjectAltName=DNS:tie -keyout /run/tie/tls.key -out /run/tie/tls.crt
ExecStartPre=/usr/bin/cp ` + v.copied + ` /run/tie/
ExecStartPre=/usr/bin/chown 65532:65532 ` + v.owned + ` /run/tie/tls.key /run/tie/tls.crt` + v.device + `
` + v.after + `ExecStartPre=-/usr/bin/docker rm -f tie
ExecStart=` + strings.Join(v.run, " ") + `
ExecStop=/usr/bin/docker stop tie
Restart=always
RestartMode=direct
RestartSec=10
TimeoutStartSec=infinity
StandardOutput=journal+console
StandardError=journal+console

[Install]
WantedBy=multi-user.target
`
	return cloudConfig{
		Users:         []string{},
		PackageUpdate: true,
		Packages:      []string{"docker.io"},
		WriteFiles: append(files,
			file{"/etc/systemd/system/tie.service", "0644", unit},
			file{"/etc/systemd/system/tie-gave-up.service", "0644", `[Unit]
Description=TIE server did not start

[Service]
Type=oneshot
ExecStart=/usr/bin/echo ` + GaveUp + `
StandardOutput=journal+console
`}),
		Runcmd: [][]string{
			{"systemctl", "disable", "--now", "ssh.socket", "ssh.service"},
			{"systemctl", "daemon-reload"},
			{"systemctl", "enable", "--now", "--no-block", "tie.service"},
		},
	}
}
