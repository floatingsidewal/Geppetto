# Release notes

What changed in Geppetto, newest first. Geppetto has no version tags yet, so
each entry is dated and names the commits it covers. Entries before December
2026 are a summary of the commit history; `git log` has the detail.

## 2026-12-31 — Queue and progress in the web UI, `status` in the skill

Commits `8b3405b`, `783f7e4`.

### Added

- **A job list in the web UI.** `/app` lists every job the server knows about,
  not only the one the page submitted, so reloading the page no longer loses a
  job or its download links.
  - The running job shows the stage it is in, the time so far, and a progress
    bar with the time left. The estimate comes from earlier jobs at the same
    detail level; with none to compare with, the page says so.
  - Queued jobs are listed in order with the number of jobs ahead, roughly when
    each starts, and a Cancel button.
  - More images can be submitted while a job runs.
- **Stages in the API.** A running job reports `stage`, one of `prepare`,
  `condition`, `structure`, `shape`, `texture`, `decode`, `mesh`, `unwrap`,
  `bake`, `write` and `preview`, with `stage_started_at`. A finished job keeps
  the seconds spent in each as `stage_timings`.
- **`geppetto.py status`** (`/geppetto status` from an agent). It lists the
  running job with its stage and time so far, the queue, and the last finished
  jobs, and starts nothing. It is the first thing to run when a job looks
  stuck.
- **Stage output from `geppetto.py process`.** Each stage is printed as it
  starts, and `queued(n)` first if another job is ahead.

### Changed

- **`queue_position` stays current.** It was set once when a job was submitted
  and never updated. It now counts down as the queue moves (1 is next to run)
  and is null once the job starts. `queue_depth` in `/healthz` no longer counts
  cancelled jobs.
- **`DELETE /v1/jobs/{id}` refuses the running job** with 409. Its files are
  still being written. Deleting a queued job cancels it, as before.
- **The API sends `Access-Control-Expose-Headers: Date`**, which the web UI
  uses to show elapsed times by the server's clock.
- **The Detail menu says that 1536 is several times slower** than 1024.
- **The STL note moved.** "STL carries geometry only" is now a tooltip on the
  STL download link instead of a line under every job. The API still returns it
  in `warnings`.

### Fixed

- **A picture the model finds no object in** failed with a torch error about
  `max()` of an empty tensor. It now fails at the `structure` stage with a
  message that says so and what to try.
- **The skill script waited about 21 seconds on every request** to the default
  `http://localhost:8080` on Windows. Python tries `::1` first, and Docker
  under WSL2 drops that attempt instead of refusing it. The script now reads
  `localhost` as `127.0.0.1`.

### Worth knowing

- **The GPU goes idle in the middle of a job, and that is normal.** Sampling
  runs on the GPU, but the UV unwrap in the export runs on the CPU only (it is
  xatlas, which has no GPU version) and is the longest part of the export. On
  one 1024 job the unwrap took 60 of the export's 75 seconds. The UI and
  `status` name the stage so this no longer looks like a hang.
- Time estimates use total time only until a job at that detail level has
  finished on the new server; after that they are per stage.

### Upgrading

1. Rebuild and restart: `docker compose build api && docker compose up -d api`.
   Only the last image layer changes, so the build takes seconds. The restart
   reloads the model (about 90 seconds) and fails any job in flight, so do it
   when the server is idle.
2. Reinstall the skill, which is a copy and not a link:
   `cp skills/geppetto/SKILL.md skills/geppetto/geppetto.py ~/.claude/skills/geppetto/`
3. Reload `/app` in the browser.

Job records written by earlier versions load unchanged; they have no
`stage_timings`.

## 2026-12-18

- HOWTO: the example host name is a placeholder (`03137e0`).

## 2026-11-15 to 2026-11-16 — Open-licence defaults

- **An open export backend.** The texture bake no longer needs nvdiffrast;
  `export_backend: "open"` is the default (`41e902d`).
- **Lazy, open-licence background removal.** BiRefNet is the default matting
  model and loads on first use; RMBG-2.0 is opt-in (`41e902d`, `c389de2`).
- A script that compares the export backends and matting models (`c389de2`).
- The licence switches are documented, with a register of every model's
  licence in [LICENSES-MODELS.md](LICENSES-MODELS.md) (`b307373`).
- **Offline mode** (`HF_HUB_OFFLINE=1`) and a documented backup of the weights
  volume (`af6bc61`).
- The agent skill became three commands backed by one script (`4c13aff`).

## 2026-08-30 to 2026-09-08 — Public release

- Prepared for public release: licensing, hardening and docs (`3ba1ab9`).
- The DGX Spark target was verified on real hardware (`f713160`), and its
  published container is documented (`4767937`).
- HOWTO.md was added, and CI was dropped in favour of local builds
  (`779c540`).
- The statue conversion was added as a worked example (`ca1c36b`, `4bf1b87`).
- The README links an STL repair tool where it is needed (`e131d0c`,
  `97762b0`).

## 2026-08-16 to 2026-08-29 — First versions

- A containerized TRELLIS.2 inference service with a REST API (`7d17ba4`).
- A standalone checker for access to the gated models (`42318d1`).
- Five defects that blocked a cold start were fixed (`9f5e1d1`).
- STL, OBJ and PLY export alongside the GLB (`c0eb301`).
- Two release targets, `nvidia-cuda` and `dgx-spark`, built from one
  Dockerfile (`51579eb`).
- A web UI and an agent skill were added, and the project was renamed Geppetto
  (`67a544a`).
