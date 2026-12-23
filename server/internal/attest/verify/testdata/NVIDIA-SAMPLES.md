# NVIDIA's sample evidence

`nvidia-hopper.json`, `nvidia-switch-ls10.json` and `nvidia-blackwell.cmw.json`
are unchanged copies of `common-test-data/serialized_test_evidence/hopper_evidence.json`,
`common-test-data/serialized_test_evidence/switch_evidence_ls10.json` and
`common-test-data/cmw/blackwell_evidence.cmw.json` from
[NVIDIA/attestation-sdk](https://github.com/NVIDIA/attestation-sdk) at commit
`a67d0552f640d286d458bd30e56bff29bd96ecf1`. `../nvidia-device-root.pem` is the
last certificate of the Hopper file.

They are NVIDIA's, under the Apache License 2.0; its text is in
[licenses/Apache-2.0.txt](../../../../../licenses/Apache-2.0.txt). The
repository has no `NOTICE` file. The samples are used by the tests only; the
root certificate is built into `tie-attest`.
