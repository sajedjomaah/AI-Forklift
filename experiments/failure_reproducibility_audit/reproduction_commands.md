# Reproduction commands

Run from the repository root in PowerShell. The training blocks are documentation for a separately authorized reproduction. They were not executed during this audit. Use trusted local checkpoints.

## Environment and tests

The historical checkpoint metadata records Python 3.11.4. Select that interpreter before creating the environment. The dependency commands list the audited versions; a compatible CPU-wheel source for your platform is required.

```powershell
py -3.11 -m venv .venv
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
& $python -m pip install 'stable-baselines3==2.9.2' 'gymnasium==1.2.3' 'numpy==2.1.3' 'cloudpickle==3.1.3' 'matplotlib==3.10.1' 'pillow==11.2.0' 'pandas==2.2.3' 'panda3d==1.10.16'
& $python -B -m pip check
& $python -B -m unittest discover -v
$env:AI_FORKLIFT_SOURCE = (Get-Location).Path
$env:PYTHONPATH = $env:AI_FORKLIFT_SOURCE
$env:PYTHONIOENCODING = 'utf-8'
```

Use a distinct scratch directory for each command block. The verification audit itself used the existing installed environment, not a fresh dependency install.

## Restore checkpoint aliases for historical evaluation scripts

The public tree stores one file for each distinct checkpoint archive. The original scripts use the historical alias names. Restore the aliases below in a writable scratch copy before running the historical checkpoint evaluation or six-run comparison. The copies are byte-identical and are unnecessary for figure generation from the archived results.

```powershell
Copy-Item 'models/dqn_buffer200k_300k_best.zip' 'models/dqn_buffer200k_300k_step275000.zip'
Copy-Item 'models/dqn_buffer200k_300k_seed123_step275000.zip' 'models/dqn_buffer200k_300k_seed123_best.zip'
Copy-Item 'experiments/replay_buffer_three_seeds/models/dqn_300k_seed456_step275000.zip' 'experiments/replay_buffer_three_seeds/models/dqn_300k_seed456_best.zip'
```

## Original six training runs and validation

```powershell
$training = Join-Path $env:TEMP ('forklift-training-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $training | Out-Null
New-Item -ItemType Directory -Path (Join-Path $training 'logs') | Out-Null
Copy-Item 'experiments/replay_buffer_three_seeds/run_original_trainer.py' $training
foreach ($seed in 42,123,456) {
    foreach ($buffer in 100000,200000) {
        $tag = if ($buffer -eq 200000) { 'dqn_buffer200k_300k' } else { 'dqn_300k' }
        if ($seed -ne 42) { $tag += "_seed$seed" }
        & $python -Bu (Join-Path $training 'run_original_trainer.py') --seed $seed --buffer-size $buffer --timesteps 300000 2>&1 |
            Tee-Object -FilePath (Join-Path $training ($tag + '_run.txt'))
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $tag" }
    }
}
& $python -B evaluate_dqn.py --validation --model models/dqn_buffer200k_300k_best.zip
```

The trainer already evaluates the original 90 missions at checkpoints. The optional last command evaluates only the archived official checkpoint on the same validation set. For exact early-run audit and the archived six-run learning figure, use the scratch recipe below with the **archived** seed-456 logs and models. The historical analyzer reads seeds 42 and 123 from AI_FORKLIFT_SOURCE and seed 456 beside the script.

```powershell
$curves = Join-Path $env:TEMP ('forklift-curves-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $curves | Out-Null
$archive = 'experiments/replay_buffer_three_seeds'
Copy-Item (Join-Path $archive 'analyze_comparison.py') $curves
Copy-Item (Join-Path $archive 'logs'),(Join-Path $archive 'models') $curves -Recurse
& $python -B (Join-Path $curves 'analyze_comparison.py')
```

## Independent confirmation and scientific figures

The archived audit was performed before the independent evaluation. It cannot be repeated as a fresh-seed audit against a tree that already contains the 71000–71599 results. Repeating the frozen protocol uses that pre-evaluation audit and the original checkpoint manifest; it is replication of an existing evaluation.

```powershell
$confirm = Join-Path $env:TEMP ('forklift-confirm-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $confirm | Out-Null
$archive = 'experiments/scientific_confirmation_71000'
foreach ($file in 'seed_audit.json','evaluate_confirmation.py','analyze_confirmation.py') {
    Copy-Item (Join-Path $archive $file) $confirm
}
& $python -Bu (Join-Path $confirm 'evaluate_confirmation.py')
if ($LASTEXITCODE -ne 0) { throw 'Confirmation failed' }
& $python -B (Join-Path $confirm 'analyze_confirmation.py')
```

To regenerate only the scientific figures from saved results, use a different empty scratch directory and copy analyze_confirmation.py, checkpoint_manifest.csv, mission_fingerprints.csv, verification.json, and the episodes directory from the confirmation archive. Then run analyze_confirmation.py there with AI_FORKLIFT_SOURCE pointing to the original project. This avoids new inference and retains the original role assignments.

## Read-only diagnostic and failure figures

```powershell
$drl = Join-Path $env:TEMP ('forklift-drl-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $drl | Out-Null
$archive = 'experiments/deep_rl_analysis_seed42'
foreach ($file in 'replay_analysis.py','plot_and_summarize.py','write_report.py') {
    Copy-Item (Join-Path $archive $file) $drl
}
& $python -B (Join-Path $drl 'replay_analysis.py')
& $python -B (Join-Path $drl 'plot_and_summarize.py')
& $python -B (Join-Path $drl 'write_report.py')

$audit = Join-Path $env:TEMP ('forklift-audit-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $audit | Out-Null
$archive = 'experiments/failure_reproducibility_audit'
Copy-Item (Join-Path $archive 'analyze_failures.py'),(Join-Path $archive 'audit_reproducibility.py') $audit
& $python -B (Join-Path $audit 'analyze_failures.py')
& $python -B (Join-Path $audit 'audit_reproducibility.py')
```

The diagnostic replay uses the six named development seeds and builds all six DRL figures. To regenerate those figures without replay, copy its trajectory_transitions.csv, q_value_decisions.csv, episode_reward_decomposition.csv, matched_checkpoint_preferences.csv and replay_verification.json alongside plot_and_summarize.py in fresh scratch. The failure analysis uses only archived CSVs.


## Historical Scenario C experiment entry points

For an authorized historical replication, preserve the same project-root environment variable and copy the selected entry point into a fresh output directory. Run run_experiment.py for the worker-relative comparison, run_weighted_experiment.py for the weighted treatment, or run_shaping.py from approach_risk_verified_seed42 for the shaped treatment. The weighted and shaped runners import run_experiment.py from the archived worker_relative_seed42 folder and train only their respective treatment. The standalone run_treatment.py also requires its sibling run_experiment.py. None of these training entry points were run in this audit.
