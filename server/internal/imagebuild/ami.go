package imagebuild

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"llm-asm/server/internal/once"
	"llm-asm/server/internal/settings"
)

// --ami: a private machine image at AWS from each disk, in the account that the aws
// program is signed in to, with the settings of scripts/dist/publish-aws.sh: the disk goes
// through a bucket of that account into a snapshot, byte for byte.

// amiPoll is how long to wait between two looks at something that AWS works on, amiWait how long in all; the tests have less.
var amiPoll, amiWait = 15 * time.Second, time.Hour

var gpuCards = map[string]string{
	"nvidia-ga10x": ", NVIDIA A10G (g5), with NVIDIA's GSP firmware under NVIDIA's licence",
	"nvidia-ad10x": ", NVIDIA L4 and L40S (g6, g6e), with NVIDIA's GSP firmware under NVIDIA's licence",
	gpuBlackwell:   ", NVIDIA RTX PRO 4500 and 6000 Blackwell (g7, g7e), with NVIDIA's GSP firmware under NVIDIA's licence",
}

type amazon struct{ region, bucket, tool string }

// newAmazon is asked before anything is built.
func newAmazon() (*amazon, error) {
	a := &amazon{region: env("AWS_REGION", env("AWS_DEFAULT_REGION", "us-west-2")), bucket: settings.Get("TIE_BUCKET")}
	if a.bucket == "" {
		return nil, refuse("--ami needs TIE_BUCKET: a bucket of yours in %s, which the disk passes through (docs/DISTRIBUTION.md, \"Your own AMI\")", a.region)
	}
	if !plainName.MatchString(a.bucket) || strings.Contains(a.bucket, "/") {
		return nil, refuse("TIE_BUCKET='%s' is no bucket's name", a.bucket)
	}
	if !plainName.MatchString(a.region) {
		return nil, refuse("AWS_REGION='%s' is no region", a.region)
	}
	var err error
	if a.tool, err = exec.LookPath("aws"); err != nil {
		return nil, refuse("--ami needs the aws program, signed in to your account")
	}
	return a, nil
}

func (a *amazon) run(args ...string) (string, error) {
	c := exec.Command(a.tool, append(args, "--region", a.region)...)
	var out, said bytes.Buffer
	c.Stdout, c.Stderr = &out, &said
	if err := c.Run(); err != nil {
		t := strings.TrimSpace(said.String())
		if len(t) > 600 {
			t = t[len(t)-600:]
		}
		return "", fmt.Errorf("aws %s: %v: %s", strings.Join(args[:min(2, len(args))], " "), err, printable(t))
	}
	return strings.TrimSpace(out.String()), nil
}

// until asks again and again, until done says so.
func (a *amazon) until(what string, done func() (bool, error)) error {
	for end := time.Now().Add(amiWait); ; time.Sleep(amiPoll) {
		if ok, err := done(); ok || err != nil {
			return err
		}
		if !time.Now().Before(end) { // (what aws itself took counts)
			return fmt.Errorf("%s: not done after %v", what, amiWait)
		}
	}
}

// machineImage makes the disk at path (with this sha256) an AMI and gives its id.  One that an earlier build made of this disk is taken up.
// Which one that was stands beside the disk: an AMI's name and description are whatever its maker writes, and he can be somebody else.
func (b *Build) machineImage(a *amazon, path, sum, machine, cards, version string) (string, error) {
	name := strings.TrimSuffix(filepath.Base(path), ".img")
	about := fmt.Sprintf("%s %s, %s %s, no operating system%s, raw image sha256 %s", b.names.project, version, b.Name, b.report.Quant, cards, sum)
	there, err := a.run("ec2", "describe-images", "--owners", "self", "--include-deprecated", "--filters", "Name=name,Values="+name,
		"--query", "Images[0].[ImageId,Description]", "--output", "text")
	if err != nil {
		return "", err
	}
	id, _, _ := strings.Cut(there, "\t")
	made := func(id string) string { return a.region + " " + id + " sha256 " + sum + "\n" }
	if strings.HasPrefix(id, "ami-") {
		if was, err := os.ReadFile(path + ".ami"); err != nil || string(was) != made(id) {
			return "", refuse("%s: %s exists as %s, and nothing here shows that it was made of this disk: deregister it first, or give another --name", a.region, name, id)
		}
		b.Say("# %s: %s exists, of this disk: %s", a.region, name, id)
	} else {
		snapshot, err := b.importDisk(a, path, sum, name)
		if err != nil {
			return "", err
		}
		// UEFI, a TPM with which it proves what it runs, and instance metadata with a session only
		id, err = a.run("ec2", "register-image", "--name", name, "--description", about, "--architecture", map[string]string{"arm64": "arm64", "amd64": "x86_64"}[machine],
			"--boot-mode", "uefi", "--ena-support", "--virtualization-type", "hvm", "--root-device-name", "/dev/xvda",
			"--block-device-mappings", "DeviceName=/dev/xvda,Ebs={SnapshotId="+snapshot+",VolumeType=gp3,DeleteOnTermination=true}",
			"--imds-support", "v2.0", "--tpm-support", "v2.0", "--query", "ImageId", "--output", "text")
		if err != nil {
			return "", fmt.Errorf("%w (its snapshot %s stays)", err, snapshot)
		}
		if err := os.WriteFile(path+".ami", []byte(made(id)), 0o644); err != nil {
			return "", fmt.Errorf("%s was made, and can't be written down beside the disk: %w", id, err)
		}
		b.Say("# %s: %s, of snapshot %s.  To remove them: aws ec2 deregister-image --image-id %s, then aws ec2 delete-snapshot --snapshot-id %s", a.region, id, snapshot, id, snapshot)
	}
	err = a.until(id, func() (bool, error) {
		state, err := a.run("ec2", "describe-images", "--image-ids", id, "--query", "Images[0].State", "--output", "text")
		if err != nil || state == "available" {
			return err == nil, err
		}
		if state != "pending" && state != "None" {
			return false, fmt.Errorf("%s is %s", id, state)
		}
		return false, nil
	})
	return id, err
}

// staged asks S3 for the SHA-256 of the object, which has to be the file's (and that sum, as it was when the build wrote it), and gives when it was
// written, with its ETag: the same answer twice means that nobody wrote it in between.  Of an upload
// in parts S3's sum is one over the parts' own.
func (a *amazon) staged(path, whole, key string) (string, error) {
	type object struct {
		ChecksumSHA256 string `json:"ChecksumSHA256"`
		LastModified   string `json:"LastModified"`
		ETag           string `json:"ETag"`
		ContentLength  int64  `json:"ContentLength"`
	}
	head := func(more ...string) (o object, err error) {
		s, err := a.run(append([]string{"s3api", "head-object", "--bucket", a.bucket, "--key", key, "--checksum-mode", "ENABLED", "--output", "json"}, more...)...)
		if err == nil {
			err = once.AnySpelling([]byte(s), &o)
		}
		return o, err
	}
	o, err := head()
	if err != nil {
		return "", err
	}
	other := fmt.Errorf("s3://%s/%s is not %s", a.bucket, key, path)
	if o.ChecksumSHA256 == "" || o.LastModified == "" {
		return "", other
	}
	size := int64(math.MaxInt64)
	_, _, parts := strings.Cut(o.ChecksumSHA256, "-")
	if parts {
		p, err := head("--part-number", "1")
		if err != nil {
			return "", err
		}
		if size = p.ContentLength; size <= 0 {
			return "", other
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var sums []byte
	is := sha256.New()
	for {
		h := sha256.New()
		n, err := io.Copy(io.MultiWriter(h, is), io.LimitReader(f, size))
		if err != nil {
			return "", err
		}
		if n > 0 || !parts {
			sums = h.Sum(sums)
		}
		if n < size {
			break
		}
	}
	if hex.EncodeToString(is.Sum(nil)) != whole {
		return "", fmt.Errorf("%s is no longer the disk that was built", path)
	}
	sum := base64.StdEncoding.EncodeToString(sums)
	if parts {
		all := sha256.Sum256(sums)
		sum = fmt.Sprintf("%s-%d", base64.StdEncoding.EncodeToString(all[:]), len(sums)/sha256.Size)
	}
	if sum != o.ChecksumSHA256 {
		return "", other
	}
	return o.LastModified + " " + o.ETag, nil
}

// importDisk brings the disk into a snapshot.
func (b *Build) importDisk(a *amazon, path, sum, name string) (snapshot string, err error) {
	// a key of this build's own: two builds, or two disks of one name, never share an object
	var own [16]byte
	if _, err := rand.Read(own[:]); err != nil {
		return "", err
	}
	at := "tie-build/" + hex.EncodeToString(own[:]) + "/" + filepath.Base(path)
	b.Say("# uploading %s to s3://%s, for the import", filepath.Base(path), a.bucket)
	if _, err := a.run("s3", "cp", "--only-show-errors", "--checksum-algorithm", "SHA256", path, "s3://"+a.bucket+"/"+at); err != nil {
		return "", err
	}
	// AWS imports what the bucket has at that moment: the object has to be the disk now, and not
	// written to since when the import is done.  One that somebody else wrote isn't ours to delete
	was, err := a.staged(path, sum, at)
	if err != nil {
		return "", fmt.Errorf("nothing was imported: %w", err)
	}
	defer func() { // whatever comes of it
		if now, e := a.staged(path, sum, at); e != nil || now != was {
			if snapshot != "" {
				e = errors.Join(e, fmt.Errorf("the snapshot %s may hold another disk: no image was made of it", snapshot))
				snapshot = ""
			}
			err = errors.Join(err, fmt.Errorf("s3://%s/%s is no longer what was uploaded, or can't be read, and stays", a.bucket, at), e)
			return
		}
		if _, e := a.run("s3", "rm", "--only-show-errors", "s3://"+a.bucket+"/"+at); e != nil {
			err = errors.Join(err, fmt.Errorf("s3://%s/%s is still there: %v", a.bucket, at, e))
		}
	}()
	task, err := a.run("ec2", "import-snapshot", "--description", name, "--disk-container",
		"Description="+name+",Format=RAW,UserBucket={S3Bucket="+a.bucket+",S3Key="+at+"}", "--query", "ImportTaskId", "--output", "text")
	if err != nil {
		return "", err
	}
	err = a.until(task, func() (bool, error) {
		s, err := a.run("ec2", "describe-import-snapshot-tasks", "--import-task-ids", task,
			"--query", "ImportSnapshotTasks[0].SnapshotTaskDetail.[Status,SnapshotId,StatusMessage]", "--output", "text")
		if err != nil {
			return false, err
		}
		f := strings.Split(s, "\t")
		switch {
		case f[0] == "completed" && len(f) > 1 && strings.HasPrefix(f[1], "snap-"):
			snapshot = f[1]
			return true, nil
		case strings.HasPrefix(f[0], "delet"):
			return false, fmt.Errorf("the import failed: %s", printable(s))
		}
		return false, nil
	})
	return snapshot, err
}
