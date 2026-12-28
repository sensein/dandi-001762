# Settings of a dataset

One JSON file per dataset, `settings/<dataset>.json`. It holds what a script must know about the data and cannot measure. A script gets it with `--settings`, and stops if a value it needs is missing. It never falls back on the values of another dataset. The form is the same as in [allineate](https://github.com/sensein/allineate), so one file can serve both.

- **At the top:** `v` is the version of this form (1). `dataset` and `subject` say what the file is about.
- **Then one part per step.** Only steps that read the file have one.
- **`null` means that nobody knows the value.** A pixel size cannot be `null`.
- **An exception for single files** lists the files and has a `why`.
- No paths of your computer, no tokens, no contact data.

| Part | Script | Values |
|---|---|---|
| `convert` | `convert/slide.py` | `pixel_um`: size of a pixel in µm that the files must state, `bright` and `dark`. `no_pixel_size`, only if some files state none: `um`, `files` (names without `.jp2`) and `why`. The reason is written into the image |

The other scripts still hold the values of MR243 in their code (#7).
