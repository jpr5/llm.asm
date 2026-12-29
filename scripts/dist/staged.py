#!/usr/bin/env python3
"""staged.py FILE BUCKET KEY REGION -- is the object in the bucket this very file?

publish-aws.sh passes a disk through a bucket, and AWS imports what is in the bucket at that
moment. So the object is looked at after the upload and again after the import: the SHA-256 that
S3 worked out of it (aws s3 cp --checksum-algorithm SHA256; of an upload in parts, one over the
parts' own) has to be the file's. Prints when it was written, its ETag and that sum on one line:
the same line twice means that nobody wrote it in between. Exit status 1, and why, if it is
another object, or S3 has no such sum of it.
"""
import base64
import hashlib
import json
import subprocess
import sys


def head(bucket, key, region, *more):
    p = subprocess.run(["aws", "s3api", "head-object", "--bucket", bucket, "--key", key, "--region", region,
                        "--checksum-mode", "ENABLED", "--output", "json", *more], capture_output=True, text=True)
    if p.returncode:
        sys.exit("staged.py: aws s3api head-object: " + (p.stderr or p.stdout).strip()[-400:])
    return json.loads(p.stdout)


def digest(f, most):
    """The SHA-256 of the next bytes of f, `most` of them at most, and how many there were."""
    h, n = hashlib.sha256(), 0
    while n < most:
        b = f.read(min(most - n, 1 << 22))
        if not b:
            break
        h.update(b)
        n += len(b)
    return h.digest(), n


def file_sum(path, part):
    """S3's sum of a file: of one piece (part 0), or over the sums of its parts, and how many there are."""
    with open(path, "rb") as f:
        if not part:
            return base64.b64encode(digest(f, 1 << 62)[0]).decode()
        sums = []
        while True:
            h, n = digest(f, part)
            if n:
                sums.append(h)
            if n < part:
                return "%s-%d" % (base64.b64encode(hashlib.sha256(b"".join(sums)).digest()).decode(), len(sums))


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    path, where = sys.argv[1], sys.argv[2:]
    o = head(*where)
    have = o.get("ChecksumSHA256") or ""
    if not have or not o.get("LastModified") or not o.get("ETag"):
        sys.exit("staged.py: S3 has no SHA-256 of s3://%s/%s: it isn't what this run uploaded" % tuple(where[:2]))
    part = 0
    if "-" in have:
        part = int(head(*where, "--part-number", "1")["ContentLength"])
        if part <= 0:
            sys.exit("staged.py: S3 gives no size of the parts of s3://%s/%s" % tuple(where[:2]))
    if file_sum(path, part) != have:
        sys.exit("staged.py: s3://%s/%s is not %s" % (where[0], where[1], path))
    print(o["LastModified"], o["ETag"], have)


if __name__ == "__main__":
    main()
