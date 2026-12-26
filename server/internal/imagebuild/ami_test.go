package imagebuild

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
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
esac
`

func TestMachineImage(t *testing.T) {
	dir := t.TempDir()
	was := amiPoll
	amiPoll = 0
	defer func() { amiPoll = was }()
	calls, there := filepath.Join(dir, "calls"), filepath.Join(dir, "there")
	if err := os.WriteFile(filepath.Join(dir, "aws"), []byte(fakeAWS), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	t.Setenv("AWS_CALLS", calls)
	t.Setenv("AWS_THERE", there)
	t.Setenv("AWS_REGION", "eu-west-1")
	t.Setenv("BUCKET", "")
	if _, err := newAmazon(); err == nil || !strings.Contains(err.Error(), "needs BUCKET") {
		t.Fatal(err)
	}
	t.Setenv("BUCKET", "mine")
	a, err := newAmazon()
	if err != nil {
		t.Fatal(err)
	}
	b := &Build{Name: "m", Say: func(string, ...any) {}, report: &Report{Quant: "q4_k_m"}, names: names{project: "tie"}}
	sum := strings.Repeat("ab", 32)
	make := func(exists, imported string) (string, string, error) {
		os.WriteFile(there, []byte(exists), 0o644)
		os.WriteFile(calls, nil, 0o644)
		t.Setenv("AWS_IMPORT", imported)
		id, err := b.machineImage(a, "/x/tie-m-v1.2.3-amd64.img", sum, "amd64", "", "1.2.3")
		c, _ := os.ReadFile(calls)
		return id, string(c), err
	}
	id, said, err := make("None\n", "completed\tsnap-9\tNone")
	if err != nil || id != "ami-0123" {
		t.Fatalf("%q, %v\n%s", id, err, said)
	}
	for _, want := range []string{"s3 cp --only-show-errors /x/tie-m-v1.2.3-amd64.img s3://mine/tie-build/tie-m-v1.2.3-amd64.img --region eu-west-1\n",
		"s3 rm --only-show-errors s3://mine/tie-build/tie-m-v1.2.3-amd64.img ", "Format=RAW,UserBucket={S3Bucket=mine,S3Key=tie-build/tie-m-v1.2.3-amd64.img}",
		"--name tie-m-v1.2.3-amd64 --description tie 1.2.3, m q4_k_m, no operating system, raw image sha256 " + sum + " --architecture x86_64 --boot-mode uefi",
		"SnapshotId=snap-9,VolumeType=gp3", "--imds-support v2.0 --tpm-support v2.0"} {
		if !strings.Contains(said, want) {
			t.Errorf("no %q in\n%s", want, said)
		}
	}
	if strings.Contains(said, "modify-") { // nothing is made public
		t.Error(said)
	}
	// the same disk again: taken up, and nothing is uploaded
	if id, said, err := make("ami-7\ttie, raw image sha256 "+sum+"\n", ""); err != nil || id != "ami-7" || strings.Contains(said, "s3 cp") || strings.Contains(said, "register") {
		t.Errorf("%q, %v\n%s", id, err, said)
	}
	if _, said, err := make("ami-7\ttie, raw image sha256 00\n", ""); err == nil || !strings.Contains(err.Error(), "of another disk") || strings.Contains(said, "s3 cp") {
		t.Errorf("%v\n%s", err, said)
	}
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
