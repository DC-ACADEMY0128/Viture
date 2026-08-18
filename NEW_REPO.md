# Make `V1.0` into its own GitHub repository

This branch is the **V1.0 tracker tree**, cleaned up so it can be the `main` branch of a new repo (default name: **`DC-ACADEMY0128/Viture-V1`**).

Cloud agents **cannot create GitHub repositories** (token is read-only for `createRepository`). You create the empty repo once in the UI, then push.

## 1. Create the empty repo (GitHub UI)

1. Open https://github.com/new
2. Owner: **DC-ACADEMY0128**
3. Repository name: **Viture-V1**
4. Private (recommended)
5. **Do not** add a README, `.gitignore`, or license (must stay empty)
6. Create repository

## 2. Push V1 into it

From a clone of this repo (or this branch):

```bash
cd /path/to/Viture
git fetch origin
git checkout cursor/viture-v1-standalone-4841
# or: git checkout V1.0
chmod +x scripts/push-v1-to-new-repo.sh
./scripts/push-v1-to-new-repo.sh
```

Custom name/URL:

```bash
./scripts/push-v1-to-new-repo.sh https://github.com/DC-ACADEMY0128/YourName.git
```

Equivalent one-liner without the script:

```bash
git remote add new-v1 https://github.com/DC-ACADEMY0128/Viture-V1.git
git push -u new-v1 V1.0:main
```

## 3. Verify

```bash
git clone https://github.com/DC-ACADEMY0128/Viture-V1.git
cd Viture-V1
git submodule update --init --recursive
ls viture_tension_tracker.py
```

## What gets copied

| Included | Notes |
|----------|--------|
| Full `V1.0` commit history | Pushed as `main` |
| `viture_tension_tracker.py`, README, requirements | Standalone docs point at `Viture-V1` |
| Submodule pointers | `external/pressurevision2`, `external/segmentation_models.pytorch` |
| `weights/hand_landmarker.task` | Shipped; still download `paper_29.pth` separately |

The parent **`Viture`** repo and its other branches are unchanged.
