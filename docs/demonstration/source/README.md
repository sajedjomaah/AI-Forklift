# AI Forklift demonstration sources

Run the following commands from the project root on Windows. Use a new temporary directory for each build. The capture uses the project's Python dependencies. The editor also requires Pillow, PyMuPDF, FFmpeg and a locally installed SAPI English Zira voice. Verification requires FFprobe. The capture needs a working Panda3D offscreen graphics driver.

```powershell
$videoWork = Join-Path $env:TEMP 'AI-Forklift-demo-rebuild'
$videoSource = Join-Path (Get-Location) 'docs/demonstration/source'
New-Item -ItemType Directory -Path (Join-Path $videoWork 'deliverable') -Force
Get-ChildItem docs/final -File | Get-FileHash |
    Export-Csv -NoTypeInformation (Join-Path $videoWork 'docs_before.csv')
python -B "$videoSource/capture.py" (Get-Location).Path $videoWork
& "$videoSource/narrate.ps1" -Work $videoWork
python -B "$videoSource/edit.py" $videoWork (Get-Command ffmpeg).Source
python -B "$videoSource/verify.py" (Get-Location).Path $videoWork (Get-Command ffmpeg).Source (Get-Command ffprobe).Source
```

The renderer verifies replay results before drawing any frames. Sections use archived confirmation seeds 71001 and 71005 and development seeds 60009 and 60001. The Random baseline uses NumPy's `default_rng(SeedSequence([71000456, seed]))`, matching independent confirmation. The DQN is evaluated on CPU with deterministic actions. The movie keeps the action from each recorded transition and displays its resulting state. Comparisons advance by the same step clock and hold the final state after termination.

The verification script writes factual checks and contact sheets in the work directory. Review the sheets and full-size stills before adding the inspection results to `verification.json`. Raw frames and voice takes belong in the work directory.

