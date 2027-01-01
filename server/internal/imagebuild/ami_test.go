package imagebuild

import (
	"crypto/sha256"
	"encoding/base64"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

// fakeAWS stands in for the aws program: it writes down how it is called, and answers as AWS
// does, with a wait before the import and before the image is there.
const fakeAWS = `#!/bin/sh
echo "$*" >> "$AWS_CALLS"
n=$(grep -c "^$1 $2" "$AWS_CALLS")
case "$1 $2 $*" in
*Images*Description*) cat "$AWS_THERE" ;;
"ec2 describe-images"*State*) [ "$n" -lt 4 ] && echo pending || echo available ;;
"ec2 import-snapshot"*) echo import-snap-1 ;;
"ec2 describe-import-snapshot-tasks"*) [ "$n" -lt 2 ] && printf 'active\tNone\tpending\n' || printf '%s\n' "$AWS_IMPORT" ;;
"ec2 register-image"*) echo ami-0123 ;;
"s3 cp"*) [ -z "$AWS_FULL" ] || { echo "no such bucket" >&2; exit 1; } ;;
"s3api head-object"*"--part-number 1"*) echo '{"ContentLength": 4}' ;;
"s3api head-object"*) [ "$n" -lt 3 ] || AWS_SUM=${AWS_LATER:-$AWS_SUM}
	printf '{"ContentLength": 10, "LastModified": "%s", "ETag": "e", "ChecksumSHA256": "%s"}\n' "$([ "$n" -lt 3 ] || echo "$AWS_WHEN")t" "$AWS_SUM" ;;
esac
`

// An aws that takes its time: the hour that until says is over by the clock, however few looks fit into it.
func TestUntilByTheClock(t *testing.T) {
	defer func(p, w time.Duration) { amiPoll, amiWait = p, w }(amiPoll, amiWait)
	amiPoll, amiWait = time.Millisecond, 100*time.Millisecond
	looks := 0
	err := new(amazon).until("the snapshot", func() (bool, error) { looks++; time.Sleep(60 * time.Millisecond); return false, nil })
	if err == nil || !strings.Contains(err.Error(), "the snapshot: not done after 100ms") || looks > 2 {
		t.Errorf("%d looks: %v", looks, err)
	}
}

func TestMachineImage(t *testing.T) {
	dir := t.TempDir()
	poll := amiPoll
	amiPoll = 0
	defer func() { amiPoll = poll }()
	calls, there := filepath.Join(dir, "calls"), filepath.Join(dir, "there")
	if err := os.WriteFile(filepath.Join(dir, "aws"), []byte(fakeAWS), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	t.Setenv("AWS_CALLS", calls)
	t.Setenv("AWS_THERE", there)
	t.Setenv("AWS_REGION", "eu-west-1")
	t.Setenv("TIE_BUCKET", "")
	if _, err := newAmazon(); err == nil || !strings.Contains(err.Error(), "needs TIE_BUCKET") {
		t.Fatal(err)
	}
	t.Setenv("TIE_BUCKET", "mine")
	a, err := newAmazon()
	if err != nil {
		t.Fatal(err)
	}
	disk := filepath.Join(dir, "tie-m-v1.2.3-amd64.img")
	if err := os.WriteFile(disk, []byte("0123456789"), 0o644); err != nil {
		t.Fatal(err)
	}
	// what S3 says of it: in parts of 4 bytes
	var sums []byte
	for _, p := range []string{"0123", "4567", "89"} {
		h := sha256.Sum256([]byte(p))
		sums = append(sums, h[:]...)
	}
	all := sha256.Sum256(sums)
	t.Setenv("AWS_SUM", base64.StdEncoding.EncodeToString(all[:])+"-3")
	b := &Build{Name: "m", Say: func(string, ...any) {}, report: &Report{Quant: "q4_k_m"}, names: names{project: "tie"}}
	sum := fmt.Sprintf("%x", sha256.Sum256([]byte("0123456789")))
	make := func(exists, imported string) (string, string, error) {
		os.WriteFile(there, []byte(exists), 0o644)
		os.WriteFile(calls, nil, 0o644)
		t.Setenv("AWS_IMPORT", imported)
		id, err := b.machineImage(a, disk, sum, "amd64", "", "1.2.3")
		c, _ := os.ReadFile(calls)
		return id, string(c), err
	}
	id, said, err := make("None\n", "completed\tsnap-9\tNone")
	if err != nil || id != "ami-0123" {
		t.Fatalf("%q, %v\n%s", id, err, said)
	}
	key := regexp.MustCompile("tie-build/[0-9a-f]{32}/tie-m-v1.2.3-amd64.img").FindString(said)
	if key == "" {
		t.Fatalf("no key of its own in\n%s", said)
	}
	for _, want := range []string{"s3 cp --only-show-errors --checksum-algorithm SHA256 " + disk + " s3://mine/" + key + " --region eu-west-1\n",
		"s3 rm --only-show-errors s3://mine/" + key + " ", "Format=RAW,UserBucket={S3Bucket=mine,S3Key=" + key + "}",
		"--name tie-m-v1.2.3-amd64 --description tie 1.2.3, m q4_k_m, no operating system, raw image sha256 " + sum + " --architecture x86_64 --boot-mode uefi",
		"SnapshotId=snap-9,VolumeType=gp3", "--imds-support v2.0 --tpm-support v2.0"} {
		if !strings.Contains(said, want) {
			t.Errorf("no %q in\n%s", want, said)
		}
	}
	if strings.Contains(said, "modify-") { // nothing is made public
		t.Error(said)
	}
	// another build has another key
	if _, again, err := make("None\n", "completed\tsnap-9\tNone"); err != nil || strings.Contains(again, key) {
		t.Errorf("%v\n%s", err, again)
	}
	// somebody else writes to the bucket: other bytes at once, other bytes during the import, or the same ones again
	one := sha256.Sum256([]byte("other"))
	other := base64.StdEncoding.EncodeToString(one[:])
	for _, c := range []struct{ name, now, later, when string }{{"at once", other, "", ""}, {"during the import", "", other, ""}, {"written again", "", "", "later "}} {
		t.Run(c.name, func(t *testing.T) {
			if c.now != "" {
				t.Setenv("AWS_SUM", c.now)
			}
			t.Setenv("AWS_LATER", c.later)
			t.Setenv("AWS_WHEN", c.when)
			_, said, err := make("None\n", "completed\tsnap-9\tNone")
			if err == nil || strings.Contains(said, "register-image") || strings.Contains(said, "s3 rm") || (c.now != "") == strings.Contains(said, "import-snapshot") {
				t.Errorf("%v\n%s", err, said)
			}
		})
	}
	// another disk by now under the path of the one that was built: S3 has what the path has, and it's not what the build says
	was := sum
	sum = strings.Repeat("ab", 32)
	if _, said, err := make("None\n", "completed\tsnap-9\tNone"); err == nil || !strings.Contains(err.Error(), "no longer the disk that was built") || strings.Contains(said, "import-snapshot") {
		t.Errorf("%v\n%s", err, said)
	}
	sum = was
	whole := sha256.Sum256([]byte("0123456789"))
	t.Run("in one piece", func(t *testing.T) {
		t.Setenv("AWS_SUM", base64.StdEncoding.EncodeToString(whole[:]))
		if _, said, err := make("None\n", "completed\tsnap-9\tNone"); err != nil {
			t.Errorf("%v\n%s", err, said)
		}
	})
	// the same disk again: taken up, and nothing is uploaded
	if id, said, err := make("ami-0123\ttie, raw image sha256 "+sum+"\n", ""); err != nil || id != "ami-0123" || strings.Contains(said, "s3 cp") || strings.Contains(said, "register") {
		t.Errorf("%q, %v\n%s", id, err, said)
	}
	// another one of that name, also one that says it's of this disk; and this one, when the disk is another by now
	for _, c := range []struct{ id, now string }{{"ami-7", was}, {"ami-0123", strings.Repeat("cd", 32)}} {
		sum = c.now
		if _, said, err := make(c.id+"\ttie, raw image sha256 "+sum+"\n", ""); err == nil || !strings.Contains(err.Error(), "nothing here shows that it was made of this disk") || strings.Contains(said, "s3 cp") {
			t.Errorf("%s: %v\n%s", c.id, err, said)
		}
	}
	sum = was
	// an import that fails leaves nothing in the bucket, and no image
	if _, said, err := make("None\n", "deleted\tNone\tClientError: bad disk"); err == nil || !strings.Contains(fmt.Sprint(err), "bad disk") ||
		!strings.Contains(said, "s3 rm") || strings.Contains(said, "register-image") {
		t.Errorf("%v\n%s", err, said)
	}
	t.Setenv("AWS_FULL", "1")
	if _, said, err := make("None\n", ""); err == nil || !strings.Contains(err.Error(), "no such bucket") || strings.Contains(said, "import-snapshot") {
		t.Errorf("%v\n%s", err, said)
	}
}
