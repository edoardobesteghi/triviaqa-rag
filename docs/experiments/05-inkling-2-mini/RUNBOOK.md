# Runbook: running the Inkling 2 Mini comparison on a rented H100

This runbook takes you from a new vast.ai account to scored, committed results. It assumes one person on a Linux laptop. Budget about 30 minutes of preparation (no charge) and 1.5–2.5 hours of rented GPU time (roughly $3–8 on vast.ai).

Read [README.md](README.md) first for what the experiment measures and why.

Shell commands that run **on your laptop** start with `laptop$`. Commands that run **on the rented machine** start with `gpu#`. Copy only the text after the prompt.

## Part A. Before renting (laptop, free)

### A1. Put the code where the GPU machine can fetch it

The GPU machine clones this branch from GitHub, so push it first:

```bash
laptop$ cd ~/repo/triviaqa-rag
laptop$ git status                 # should say "On branch luka/inkling-2-mini" with no modified files
laptop$ git push -u origin luka/inkling-2-mini
```

The commit you push holds the frozen protocol (`docs/protocols/inkling-2-mini-course-test.json`). Pushing it before the run gives you a public timestamp showing that every setting was fixed before any result existed. Don't edit that file afterwards: the analysis checks its hash.

### A2. Create the vast.ai account and add credit

1. Sign up at <https://cloud.vast.ai/> and verify your email.
2. Go to **Billing → Add Credits** and add **$25**. The minimum deposit is $5. Unused credit stays in the account.

### A3. Give vast.ai your SSH key, before renting

vast.ai only installs keys on instances created *after* you add the key.

```bash
laptop$ ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -C "vast.ai"
laptop$ cat ~/.ssh/id_ed25519.pub
```

Copy the single line it prints (it starts with `ssh-ed25519`). Paste it at <https://cloud.vast.ai/manage-keys/> and save.

### A4. Make a template that uses the vLLM nightly image

Inkling 2 Mini needs vLLM 0.35 or newer. At the time of writing, that version existed only as a nightly build.

1. Open <https://cloud.vast.ai/templates/> and create a new template.
2. **Image Path:Tag**: `vllm/vllm-openai:nightly`. Always give the tag explicitly.
3. **Launch mode**: *Interactive shell server, SSH*. In this mode vast.ai does not start vLLM itself; our script starts and stops it.
4. **Disk space**: **150 GB**. It can't be changed after renting. The image, both models and caches need about 60 GB, so this leaves room.
5. Leave the Docker options and the on-start script empty. Name the template `vllm-nightly-ssh` and save it.

## Part B. Rent the machine (vast.ai console, billing starts once it runs)

### B1. Pick an offer

On the search page (<https://cloud.vast.ai/create/>), with your template selected:

- **GPU**: H100. SXM, PCIe and NVL are all fine. The script records which one you got.
- **Number of GPUs**: 1.
- **Instance type**: **On-demand**. Don't pick *interruptible*: it can be paused mid-run.
- **CUDA**: each offer shows the highest CUDA version its driver supports. Pick **13.2 or newer**, because the nightly build is compiled for CUDA 13.2. A lower version usually fails with "CUDA driver version is insufficient".
- **Reliability**: 98% or higher.
- **Download speed**: 1,000 Mbps or more. You'll download about 40 GB.

Sort by price; an H100 is typically $1.50–2.50 per hour. Click **RENT**. The instance shows *Loading* while it pulls the image, which can take 10–30 minutes and isn't billed. Wait until it shows *Running*.

### B2. Connect

On the **Instances** page, click **Connect** and copy the SSH command. It looks like `ssh -p 41234 root@203.0.113.7 -L 8080:localhost:8080`. You only need the `-p PORT root@IP` part:

```bash
laptop$ ssh -p PORT root@IP
```

Write the PORT and IP down; you'll need them to download the results. You land inside **tmux**, which keeps everything running if your connection drops. To come back after a disconnect, run `ssh -p PORT root@IP` and then `tmux attach`.

## Part C. Run the experiment (GPU machine)

### C1. Fetch the code and check the machine (about 2 minutes)

```bash
gpu# apt-get update -qq && apt-get install -y -qq git
gpu# mkdir -p /workspace && cd /workspace
gpu# git clone --branch luka/inkling-2-mini --depth 1 https://github.com/edoardobesteghi/triviaqa-rag.git
gpu# cd triviaqa-rag
gpu# python3 scripts/run_vllm_course_test.py check
```

`check` verifies the frozen input bundle and prints what it found. Look for:

```
GPU: NVIDIA H100 ...            <- must be an H100
Driver CUDA version: 13.x       <- 13.2 or newer
vLLM: 0.35...                   <- 0.35 or newer, otherwise you see a WARNING
Free disk: ... GB               <- over 60
```

If vLLM is older than 0.35, or the GPU or CUDA is wrong, stop here. Destroy the instance (step D2) and rent a different one, or use the fallback in section E.

### C2. Start the session (about 1–2 hours, mostly unattended)

```bash
gpu# python3 scripts/run_vllm_course_test.py session
```

The session does everything in order and prints progress about every 30 seconds:

| Step | What you see | Typical time |
|---|---|---|
| 1. Start Inkling | `Starting the inkling server`, then `still loading (...)` lines while it downloads 20 GB and compiles | 5–20 min |
| 2. Render check | `Render check, effort none: ok ['0']`, and likewise for low and high | seconds |
| 3. Smoke test on 30 training questions | `Smoke inkling-none: 30 prompts, 0 failed ...` and `Decoding for effort ...` lines | 2–5 min |
| 4. Accuracy runs: 954 prompts per effort level | `inkling-none accuracy: 412/954 sent ...` | 5–25 min |
| 5. Timed runs: 150 prompts per effort, one at a time | `inkling-high latency: ...` | 10–30 min |
| 6. Stop Inkling, start Qwen3-4B, repeat steps 3–5 | `Starting the qwen3 server` | 10–15 min |
| 7. Pack the results | `Packed /workspace/inkling-run.tar.gz` | seconds |

The smoke test and the render check are safety gates. If the answers can't be parsed, or the reasoning-effort setting doesn't reach the model, the session stops **before** any course-test question is sent. In that case nothing has been spent on the test set; see section E.

To watch the GPU while it runs, open a second tmux window (`Ctrl-b` then `c`) and run `watch -n 5 nvidia-smi`. `Ctrl-b` then `n` switches back.

**If anything stops the session**, read the line that starts with `STOPPED:`. Then run the same `session` command again: finished answers are kept and only the missing ones are sent.

### C3. When it finishes

The last lines look like this:

```
All runs are complete (1h12m in this session).
Packed /workspace/inkling-run.tar.gz (6.3 MB), sha256 ...
Next, on your laptop, download the archive with:
  scp -P <PORT> root@<IP>:/workspace/inkling-run.tar.gz .
```

## Part D. Download, then stop paying

### D1. Download (laptop, in a new terminal)

```bash
laptop$ cd ~/repo/triviaqa-rag
laptop$ RUN=results/inkling-2-mini-$(date +%F)
laptop$ mkdir -p $RUN/raw
laptop$ scp -P PORT "root@IP:/workspace/inkling-run.tar.gz*" $RUN/raw/     # fetches the archive and its .sha256
laptop$ (cd $RUN/raw && sha256sum -c inkling-run.tar.gz.sha256 && tar xzf inkling-run.tar.gz && rm inkling-run.tar.gz)
laptop$ ls $RUN/raw/inkling-run      # runs/  smoke/  servers/  session.log  environment.json ...
```

`sha256sum -c` must print `inkling-run.tar.gz: OK`. Only destroy the instance after that.

### D2. Destroy the instance

In the vast.ai console, open **Instances** and click the **trash icon** (Destroy). *Stop* is not enough: a stopped instance keeps charging for its disk. Check **Billing** a few minutes later; the hourly charge should be gone.

## Part E. If something goes wrong

| Symptom | What to do |
|---|---|
| `Permission denied (publickey)` when connecting | The key was added after renting. Destroy the instance and rent again (A3 first). |
| The instance stays in *Loading*, or shows an error | Some hosts fail to start this image. Destroy it and pick another offer. If two hosts fail, use the pip fallback below. |
| `STOPPED: The inkling server exited ...` | The message ends with the last 40 log lines. If they mention CUDA or the driver, rent a host with a newer CUDA version. If they mention memory, rerun with `--extra-serve-args --gpu-memory-utilization 0.85` at the very end of the session command. Otherwise send the full log (`/workspace/inkling-run/servers/inkling.log`) to the team. |
| `still loading` for more than 30 minutes | The download is slow. Check the host's bandwidth; consider destroying the instance and picking a faster host. |
| `STOPPED: The smoke test failed ...` or `Reasoning effort could not be confirmed ...` | No course-test prompt was sent. Don't change the protocol. Send `/workspace/inkling-run/session.log` and the `render_check/` folder to the team before continuing. |
| `Another model ... is being served on this port` | A server from an earlier attempt is still running. Run `pkill -f "vllm serve"`, wait 20 seconds, rerun the session. |
| The SSH connection dropped | Reconnect and run `tmux attach`. If the session itself died, run the same command again. |

**Extra server flags.** Anything after `--extra-serve-args` is added to every `vllm serve` command. It must be the last option on the line, for example `python3 scripts/run_vllm_course_test.py session --extra-serve-args --enforce-eager`. Each run's manifest records the flags, and the analysis lists them as deviations from the protocol.

**Pip fallback, if the nightly image won't start.** Rent with vast.ai's standard *PyTorch* template instead (same filters, 150 GB disk). Then install the vLLM nightly into its own environment before step C1:

```bash
gpu# pip install -q -U uv
gpu# uv venv /workspace/vllm-env --python 3.12 && source /workspace/vllm-env/bin/activate
gpu# uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
gpu# vllm --version          # must be 0.35 or newer; if not, repeat the install with --prerelease=allow
```

Keep that environment active (`source /workspace/vllm-env/bin/activate`) in every tmux window you use for C1 and C2.

**Running vLLM yourself.** If the script can't start the server but you can start it by hand:
1. Print the exact command with `python3 scripts/run_vllm_course_test.py serve-command inkling`, and run it in one tmux window.
2. In another window, run `python3 scripts/run_vllm_course_test.py session --external-server`.
3. When the Inkling part finishes, stop that server with `Ctrl-C` and start the one from `serve-command qwen3`.
4. Run the session command again.

## Part F. Score the results (laptop, CPU, about a minute)

```bash
laptop$ cd ~/repo/triviaqa-rag
laptop$ RUN=$(ls -d results/inkling-2-mini-* | tail -1)
laptop$ .venv/bin/python scripts/analyze_inkling_course_test.py --raw $RUN/raw/inkling-run --out $RUN/analysis
```

The script first rescores the archived Qwen3 answers and stops if it can't reproduce their published numbers exactly. That check guarantees the new rows are scored the same way as the old ones. It then writes:

| File | Contents |
|---|---|
| `analysis/summary.md` | Start here: the results in plain words, every table, and how to read them |
| `analysis/metrics.csv` | EM, F1, empty answers, token-limit stops and generated tokens for every model × condition |
| `analysis/latency.csv` | Seconds per question from the timed runs (median, mean, 90th percentile) |
| `analysis/paired.csv` | Every paired comparison with its 95% interval and McNemar p-value |
| `analysis/alias_subgroups.csv` | RAG accuracy split by whether an accepted answer string appears in the passages |
| `analysis/per_question.csv` | Every answer and its score, for finding examples |
| `analysis/report_table.tex` | A LaTeX table for the report |

[README.md](README.md#how-to-read-the-results) explains how to interpret them and what to write in the report.

## Part G. Put it on GitHub

Check the size first. Everything in the run folder is safe to publish: the folder contains no credentials, and the raw answers are model outputs.

```bash
laptop$ du -sh $RUN                                  # expect well under 50 MB
laptop$ git add $RUN
laptop$ git commit -m "Add the Inkling 2 Mini course-test run and its analysis"
laptop$ git push
```

If `du` reports more than 50 MB, the vLLM server logs are the likely cause (`$RUN/raw/inkling-run/servers/*.log`). Compress them with `gzip` before committing.
