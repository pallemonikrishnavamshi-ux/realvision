# GITHUB_SETUP.md — Connecting REALVISION to GitHub

**Developer:** Krishna Vamshi (Individual Project)

Currently, this local repository has **no GitHub remote configured** and the `gh` CLI is not installed. Follow these exact steps to publish safely to a **private** repository under your GitHub account.

## 1. Sign in / Create Private Repository
1. Go to https://github.com/new and sign in.
2. Repository name: **`realvision`**
3. Visibility: **Private** *(recommended so private research notes stay private)*
4. Leave **"Add a README"**, **".gitignore"**, and **"license"** **unchecked**.
5. Click **Create repository**.

## 2. Verify Clean Repo & Push (PowerShell)
Run these commands inside the project folder (never paste passwords or tokens into chat):

```powershell
cd "C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL"
git status
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/realvision.git
git push -u origin main
```

When prompted for authentication on Windows, Git Credential Manager will open a secure browser sign-in window.

## 3. Future Update Workflow (Repeatable)
```powershell
git status
git add .
git commit -m "Describe your verified update"
git push origin main
```
GitHub Actions (`.github/workflows/ci.yml`) will automatically run:
- `pytest tests -v` (including automatic video/audio routing & VAD tests)
- `tsc -b && vite build`
- `scripts/check_react_hooks.py`

## 4. Rollback Command
```powershell
git log -n 10 --oneline
git revert <BAD_COMMIT_HASH>
git push origin main
```
> **Note:** Databases (`*.db`, `*.db-wal`, `*.db-shm`), uploaded media, backups, `.env` files, downloaded audio pilots, and large model weights are excluded via `.gitignore`.
