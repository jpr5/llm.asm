# NVIDIA's reference file

`NV_GPU_DRIVER_GH100_550.90.07.xml`, for a driver of the H100, is an unchanged
copy of `testing/testdata/rim/NV_GPU_DRIVER_GH100_550.90.07.xml` from
[google/go-nvattest-tools](https://github.com/google/go-nvattest-tools) at commit
`fae0c65a695c0cacb5a0fe577216ded3b9969527` (Apache License 2.0; its text is in
[licenses/Apache-2.0.txt](../../../../licenses/Apache-2.0.txt), and the
repository has no `NOTICE` file). NVIDIA made and signed it. The tests use it.

`../rim-root.pem`, "NVIDIA CoRIM signing Root CA", is `server/cert/rim_root.pem`
there and the last certificate of the file. It is built into `tie-attest`.
