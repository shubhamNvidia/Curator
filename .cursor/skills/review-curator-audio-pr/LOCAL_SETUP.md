# Curator review skill setup

This branch packages two checkout-local skills. Use `$review-nemo-curator-pr` for the full review, including upstream attribution and agent compatibility. Use `$review-curator-audio-pr` for the audio-focused review workflow. Both are under `.agents/skills`.

Run the existing helpers in a Bash environment with Python 3.10+, Git, and an authenticated GitHub CLI. On Windows, an existing WSL environment works. From the checkout root, check the setup:

```bash
gh auth status --hostname github.com
bash .cursor/skills/review-curator-audio-pr/scripts/review_audio_pr.sh --help
```

The helpers default to `NVIDIA-NeMo/Curator`. Set `CURATOR_PR_REVIEW_CACHE_ROOT` to a local directory when sharing the audio corpus cache across checkouts. Keep raw review data and generated digests in local scratch paths. GitHub posting requires an explicit user request.

The audio review workflow was imported from NVIDIA-NeMo/Curator PR #2051 at `167228030183e9c7d8d3b91caa922070cf93fa92`.
