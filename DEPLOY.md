# Deploying the dashboard (GitHub + Streamlit Community Cloud)

The app needs only `requirements.txt` (NumPy inference, **no PyTorch**). All model
weights (`models/*.npz`, ~23 MB, largest file 7.5 MB) and result files are in the
repository, so no secrets, LFS or build steps are needed.

## 1. Check locally (optional, ~2 min)
```bash
pip install -r requirements.txt pytest
python -m pytest -q          # simulator, NumPy parity (skipped without torch), dashboard smoke test
streamlit run app.py         # opens http://localhost:8501
```

## 2. Push to GitHub
Create an empty **public** repository `every1320/xband-radar-ai` (no README, no license -
both are already included), then from the project folder:
```bash
git init
git add .
git commit -m "X-band Radar AI: FMCW MIMO radar simulator with CFAR/DOA/micro-Doppler AI comparison"
git branch -M main
git remote add origin https://github.com/every1320/xband-radar-ai.git
git push -u origin main
```
`.gitignore` already excludes `models/*.pt` (PyTorch checkpoints, only needed for
re-training) and training logs.

## 3. Deploy on Streamlit Community Cloud
1. https://share.streamlit.io -> **Create app** -> *Deploy a public app from GitHub*
2. Repository `every1320/xband-radar-ai`, branch `main`, main file `app.py`
3. App URL: `xband-radar-ai` -> https://xband-radar-ai.streamlit.app
4. **Advanced settings** -> Python 3.12 or 3.13 (tested on 3.13). No secrets.
5. **Deploy**. The first build takes ~3-5 min; afterwards the app wakes in ~30 s.

## After deployment
- Check each tab once (the End-to-end demo runs a full radar frame, ~0.5 s).
- The PDF report and README already point to `github.com/every1320/xband-radar-ai`;
  if you choose another repository name or app URL, update `scripts/build_report.py`
  (header) and `README.md`, then run `python scripts/build_report.py`.
