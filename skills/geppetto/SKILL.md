---
name: geppetto
description: Turn pictures into 3D models (STL for printing) with the local Geppetto server. `/geppetto up` starts the web UI, `/geppetto status` says what the server is doing, `/geppetto process <file>` converts one image, `/geppetto process all [dir]` converts every image in a directory. Use when the user says "turn this into a 3D model", "make an STL of this", "image to 3D", "make this printable", or points at an image and asks for something to print, and when they ask whether Geppetto is stuck, slow or still working.
argument-hint: up | status | process <file> [--overwrite] | process all [dir] [--overwrite]
---

# Geppetto — picture to 3D model

Everything goes through one script, `geppetto.py`, in the same directory as this
file. It needs only the Python standard library. Do not read the Geppetto repo,
its HOWTO, or probe Docker first — the script starts the server itself, waits
for the model, and reports clear errors.

```bash
python "${CLAUDE_SKILL_DIR}/geppetto.py" $ARGUMENTS
```

Use `python3` where `python` is not Python 3.

| Command | What it does |
|---|---|
| `up` | Starts the server if needed, waits for the model, opens the web UI at `/app` |
| `status` | Lists the running job with its stage and time so far, the queue, and the last finished jobs. Starts nothing |
| `process <file> [<file>...]` | Writes `<name>.stl` beside each image |
| `process all [dir]` | The same for every image in `dir` (default: current directory, not recursive) |

Options for `process`:

- `--overwrite` — replace models that already exist. **Never add this unless the
  user asked for it.** Without it a single file is refused (exit 2, nothing
  generated) and a batch skips the images that already have a model.
- `--format stl|glb|obj|ply` — repeatable; default `stl`. GLB is the only format
  that carries the texture.
- `--resolution 512|1024|1536` — default 1024. 1536 takes several times as
  long as 1024; use it only when the user asks for maximum detail.

When the user gives an image without a subcommand ("make an STL of this"), run
`process` on it.

## Running it

- A cold start takes about 90 seconds. An image at 1024 takes 1–3 minutes and
  at 1536 about 7; the first job after a start is slower. Run the command with
  a 10-minute timeout; run `process all`, and anything at 1536, in the
  background.
- `process` prints each stage as it starts (`prepare structure shape texture
  decode mesh unwrap bake write`). Jobs run one at a time, so a job submitted
  while another runs prints `queued(n)` first.
- The server is `http://localhost:8080` unless `GEPPETTO_URL` says otherwise.
- If the script fails, report its message verbatim. Do not retry a failed
  generation: it is expensive and a real failure repeats. "Found no object in
  this picture" means the model saw no single subject: ask for a picture of one
  clear subject, or one with the background cut away.

## When it looks stuck

Run `status` before anything else, and do not probe Docker or the GPU first.
It shows the stage the running job is in, how long it has been there, and how
long that detail level usually takes. A job is working as long as its stage
keeps changing. The GPU going idle in the middle of a job is normal: the
`unwrap` stage runs on the CPU only, and is the longest part of the export.
The web UI at `/app` shows the same queue and progress, and keeps the download
links of finished jobs after a reload.

## Reporting

Give the path of each file written. Mention once that meshes are not
watertight, so a slicer repair pass may be needed before printing, and that STL
has no colour (offer `--format glb` if they seemed to want the texture).
