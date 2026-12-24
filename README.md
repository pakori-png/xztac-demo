# Explainable Zero Trust Access Control (prototype)

Research prototype for the MSc dissertation of Igwe Chukwu Walter, G2025/MSC/CPSS/CSS/FT/024, University of Port Harcourt.
All users, files and requests in the web prototype are simulated. Do not use it to protect real systems.

## Run it

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt        (Windows: .venv\Scripts\pip)
    .venv/bin/python app.py                          (Windows: .venv\Scripts\python)

Python 3.12 or later is needed. Open http://127.0.0.1:7860 after about 15 seconds.
Test accounts: `ada` (staff), `bola` (senior staff), `chidi` (IT administrator), `secadmin` (security administrator).
Password for all four: `ZeroTrust-Demo`. Set the environment variable DEMO_PASSWORD before the first start to change it.

## Five-minute test

1. Sign in as `ada`, enter the code shown, and press **Send request**. An ordinary request is granted.
2. Change the action to download, the size to 60 and the hour to 20. Extra authentication is requested, with reasons.
3. Also choose an unknown device, location Unknown and the VPN. The request is restricted.
4. Sign out. Sign in as `bola`, continue without the second factor, and request a level 4 Finance file: download, 900 MB, hour 2, unknown device, location Unknown, VPN, five failed sign-ins, data leaves the organisation. The request is denied and the account is suspended.
5. Sign in as `secadmin`. Open the decision, read the explanation and what would change it, record a judgement, and restore the account.

## Repeat the experiments

    cd experiments
    python run_access.py 10 ../results        about 20 minutes
    python run_explain.py ../results          after run_access.py
    python run_adfa.py PATH_TO/ADFA-LD ../results
    python -m pytest ../tests                 needs: pip install pytest

`results/` holds the figures behind every table in Chapter Four. ADFA-LD is available from UNSW Canberra and is not included.
Times differ between computers; the detection results repeat with the same library versions.

## CERT dataset

`xztac/cert.py` loads CERT releases 4.2 to 6.2. It has been checked on a small hand-made sample only. After downloading r6.2 and the answers folder:

    from xztac.cert import load_cert
    sim = load_cert("r6.2", "answers", release="r6.2")
    sim, X, y, parts = prepare(1, sim)      # from experiments/common.py

## Put it online

GitHub stores the code but does not run it. Two free hosts can run it:

- **Render:** sign in with GitHub, choose New > Blueprint, and select this repository. `render.yaml` holds the settings.
- **Hugging Face:** create a Docker Space, upload these files, and add `sdk: docker` and `app_port: 7860` between `---` lines at the top of this README.

On a free host the first page can take a few minutes to open after a quiet period. Accounts and records are cleared when the app restarts.

## Use of AI

The code, tests and simulator were written with Claude (Anthropic) in December 2026 and must be declared as such in the dissertation.
