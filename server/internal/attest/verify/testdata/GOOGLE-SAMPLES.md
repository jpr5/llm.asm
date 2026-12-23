# Google's samples

From [google/go-tpm-tools](https://github.com/google/go-tpm-tools) at commit
`df0d6752310165fd126de104877a313eb15ee91f`, unchanged but for their names:

| here | there |
|---|---|
| `google-ubuntu-1804-sev.eventlog` | `internal/test/eventlogs/ubuntu-1804-amd-sev.bin` |
| `google-cos-101-sev.eventlog` | `internal/test/eventlogs/cos-101-amd-sev.bin` |
| `google-ubuntu-2104-none.eventlog` | `internal/test/eventlogs/ubuntu-2104-no-secure-boot.bin` |
| `google-ak-cert.pem` | `internal/test/certificates/pca_tpm_ecc_sign_cert.pem` |
| `google-ek-cert.pem` | `internal/test/certificates/pca_tpm_ecc_enc_cert.pem` |
| `google-intermediate-v3.pem` | `server/ca-certs/gcp_ek_ak_ca_intermediate_v3.crt` |
| `../google-root.pem` | `server/ca-certs/gcp_ek_ak_ca_root.crt`, as PEM |

They are Google's, under the Apache License 2.0; its text is in
[licenses/Apache-2.0.txt](../../../../../licenses/Apache-2.0.txt). The
repository has no `NOTICE` file. The samples are used by the tests only; the
root certificate is built into `tie-attest`, and only its SHA-256 counts
(`GoogleRootSHA256`). The names of a project and a VM in the certificates are
those of a test of Google's.

`google-g4-ubuntu.eventlog` is ours: the boot log of a g4-standard-48 Confidential VM with Ubuntu's stock
image, December 23, 2026. It is the log alone. The rest of that evidence names our project and VM in Google's
certificate, and is not here.
