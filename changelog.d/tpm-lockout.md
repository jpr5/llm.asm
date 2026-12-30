## Fixed
- On Google Cloud (`google-vtpm`), hard stops lock the TPM too.  Google's key is made so that this can't be avoided; the server ends the lock when it starts ([docs](docs/ATTESTATION.md#google-cloud-with-an-nvidia-gpu)).
