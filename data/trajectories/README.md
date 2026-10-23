# The 1,800 final paper trajectories

**[Download the full trajectories from the Figshare artifact record](https://doi.org/10.6084/m9.figshare.34744362).**
Download the 18 `.jsonl.gz` archives and `SHA256SUMS.txt` from that page.
This repository directory contains the trajectory index, not the archives;
downloading `pairing-matters-code-and-results.zip` does not include those archives.

This is one collection: **18 archives, 100 retained runs per archive, 1,800
runs in total**. Each archive contains one harness-model pairing on the
paper's 100 tasks, with exactly one retained run for each pairing–task slot.

The archive names follow `trace-<model>__<harness>.jsonl.gz`.
Inside each compressed archive, group the request/response records by `run_id`
to obtain a run's model-side trajectory. A trajectory contains many records,
so 1,800 runs does not mean 1,800 lines or 1,800 download files.

`index.json` lists all 1,800 retained run IDs and their archives. The archive
hashes, byte sizes, and artifact DOI are recorded in
[`../../release_manifest.json`](../../release_manifest.json).
Select each archive by its filename on the DOI landing page.
Use this package's `data/` and `scripts/` for labels and analysis; these
packaged records remain available independently of the full trajectories.

## Verify downloaded files

Keep the 18 archives and `SHA256SUMS.txt` in the same directory. Before
decompressing them, run one of the following commands from that directory:

```bash
# Linux
sha256sum -c SHA256SUMS.txt

# macOS
shasum -a 256 -c SHA256SUMS.txt
```

All 18 archives should report `OK`. The same SHA-256 values are recorded in
the repository's release manifest. A download interruption or a missing file
must be resolved before interpreting a checksum check as successful.

## Collection integrity

- All 18 archives cover exactly the final 100 task IDs and one run ID per
  task. There are no extra tasks, duplicate run IDs across task slots, or
  records assigned to a different harness.
- The reference archives are identified by their exact byte sizes and SHA-256
  checksums in the release manifest. Their decompressed contents match the
  study's retained run records.
- The eight retained infrastructure-failure replacements match their final
  rerun source records exactly, including record counts and content hashes.

The collection contains model-side request/response exchanges. Native
process logs are a separate evidence source. Call and token accounting
follows the [measurement policy](../../tasks/EXCLUSIONS.md).
