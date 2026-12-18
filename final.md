# Final summary: Breaking the Frame (AI4S Open Innovation, Kaggle)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the files in this repo. A line that uses a different source says so.

## 1. Summary

- **Competition:** [AI4S Open Innovation: AI for Life Science](https://www.kaggle.com/competitions/ai-4-s-open-innovation-artificial-intelligence-for-life-scien) on Kaggle, category "Model & Algorithm". I worked alone, as team "Striker".
- **Problem:** Labs grow small tissue samples on "organ-on-a-chip" devices and take microscope photos of them. A person must find the poor-quality samples, and this takes time.
- **What I built:** A review aid. It sorts the photos so that the likely poor samples come first. A person makes the final decision.
- **Main result:** Ranking score (AUC) 0.850 on 672 locked final photos. The whole photo alone gave 0.810.
- **Competition result:** I reached the final round. In the selection round I was rank 7 (tied) of 20 finalists, with 86.50 of 100 points. In the final round (30 Oct 2026) I did not win 1 of the 3 prizes.

## Words used in this file

| Word | Meaning |
|---|---|
| **AUC** | A ranking score from 0.5 (random order) to 1.0 (all poor photos come before all good photos). It is not accuracy. |
| **Feature** | A list of numbers that describes a photo. |
| **DINOv2** | A large public image model from Meta. It turns a photo into a feature. |
| **Frozen** | I use the model as it is. Its weights do not change. |
| **Logistic regression** | A simple scorer that weighs each feature number and gives 1 score. |
| **Development photos** | 2,397 photos for all training and all choices. |
| **Locked final set** | 675 photos that I opened only once, at the end. |
| **Cross-validation** | Split the development photos into parts. Train on some parts and check on the other part, in turn. |
| **A01, X01, B01, R02** | My own codes for experiments. |

## 2. Final algorithm and model

- **Feature model:** DINOv2 ViT-L/14 (`vit_large_patch14_dinov2.lvd142m`, through `timm`), frozen.
- **2 views of each photo:** 1 feature for the whole photo, and 1 feature for each of 9 tiles in a 3 x 3 grid. The tiles show local detail.
- **Scorer:** Logistic regression with a strong penalty (C = 0.001). It turns the joined features into 1 score for each photo.
- **Format check:** The tool scores only the 2 camera formats that the training data supports (grey 2056 x 1542 and colour 2048 x 1536). Other formats, and small 640 x 480 photos, go to manual review with no score.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A folder of microscope photos (`.png`, `.jpg` or `.tif`). |
| **Inside the tool** | Each photo becomes grey. DINOv2 reads the whole photo at long side 518 px, and 9 tiles at long side 1036 px. The tile features are joined by their mean and their maximum. |
| **Output** | `ranking.csv` with the columns `photo`, `format`, `route`, `p_bad`, and `rank`. Rank 1 is the first photo to review. An optional `sheet.png` shows example photos with their scores. |

**1 real example** (from the scorer rebuild check in `Research_and_Experiments/Evidence/`):

```
photo,format,route,p_bad,rank
230424_19.png,L/2056x1542,automatic,0.8595,1
220706_6.png,RGB/2048x1536,automatic,0.7769,3
```

The 1st row means: a grey photo in the large supported format, scored automatically, with the highest "poor sample" score, so a person reviews it first. `p_bad` is a ranking score, not a true chance of 86%.

## 4. Libraries and frameworks

- Python 3.12 / 3.13, PyTorch 2.14.1, timm 1.0.30 (DINOv2)
- scikit-learn 1.9.1 (logistic regression), scikit-image, NumPy, SciPy, pandas, Pillow, tifffile, matplotlib
- Gymnasium and Stable-Baselines3 (the droplet-control simulator study)
- Compute: Modal cloud (A100 GPU), Kaggle notebooks (T4 GPU), and my Mac

## 5. Training pipeline

1. Download the Organ-on-a-Chip Image Dataset ([Zenodo 10203721](https://zenodo.org/records/10203721)). Check the files, the decoding, and duplicates.
2. Split the photos by filename group into 2,397 development photos and a locked final set of 675 photos.
3. Make each photo grey. Calculate the DINOv2 features for the whole photo and the 3 x 3 tiles.
4. Train the logistic regression on the development photos. Pick the settings with grouped cross-validation.
5. Freeze all choices on 7 Oct 2026 ([code/final_config.json](code/final_config.json)).
6. Open the locked final set once and score it.
7. Rebuild the chip pipeline in a fresh Kaggle GPU notebook to prove that it runs again.

## 6. How I checked the model

**Data split**

- **Locked final set:** 675 photos, opened once. The tool scored 672 of them automatically. The other 3 went to manual review.
- **Development set:** 2,397 photos, checked with 5-fold grouped cross-validation. Photos from the same filename group stay in the same fold, so near-copies do not leak between training and checks.
- **Weak point:** The dataset has no chip ID. The filename groups are a guess at the real chip groups, not a proven match.

**How I stopped overfitting**

- The big model is frozen, so only the small scorer learns.
- The scorer has a strong penalty (C = 0.001). This keeps its weights small and the model simple.
- All choices were frozen before I opened the final set.

**Error analysis (where the tool fails)**

- **Small 640 x 480 photos:** AUC only 0.537 in development, close to random. So the tool sends them to manual review.
- **Photo edges:** The photo edges alone kept about 97% of the signal. So the model may use photo-wide clues, not only the cells. I do not claim that it looks only at cells.
- **Explanation heat maps:** They failed a removal check, so I do not show them as explanations.

## 7. What I tried

| What I tried | What it is | Result (AUC) | What I learned |
|---|---|---|---|
| A01: simple methods | Hand-made photo measures and a simple scorer | 0.695 | The task can be learned. |
| A02: ResNet18 | A small, older image model | 0.768 | A small model is not enough. |
| A02: DINOv2 ViT-L | The big frozen model, whole photo only | 0.843 | A big, modern model gave the largest gain. |
| X01: whole photo + tiles | Add the 3 x 3 tile features | 0.877 in development (+0.034) | Local detail helps. This became the final method. |
| A05: photo changes | Flips, turns, and brightness changes | +0.005 | Too small to use. |
| A06, A07, A10: extra parts | Class weights, sample details, a 2-model guard | No gain | Extra parts did not help. |
| A08: Platt scaling | A correction that turns scores into chances | Worse (0.829) | Keep the raw scores. |
| Fine-tune DINOv2 | Train the last part of the big model | No clear gain | The frozen model was enough. |
| B01, B02: nucleus counting | A small U-Net (a network that marks each pixel) vs a rule method (threshold + watershed) | Count error 4.45 vs 6.73 | A small network counts better than rules. |
| R02: droplet control | A reinforcement-learning controller (PPO) vs rule controllers, in a simulator | Better in the simulator | It helped only in simulation. |
| R05: pick labels with RL | Reinforcement learning chooses which photos to label | Worse than random | Not useful here. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| Small 640 x 480 photos scored badly (AUC 0.537). | Send them to manual review with no score. |
| The dataset has no chip ID, so related photos could leak between splits. | Split by filename groups, and state this limit. |
| The first simulator evaluation had 2 scoring problems. | Repair the scoring and score again on 50 new scenarios. The gain stayed. |
| A saved scikit-learn model loads only with the same library version. | Pin all versions, and add a script that rebuilds the scorer. |
| A strict install test (F06) failed on Kaggle. The cause is unknown. | Reported as a failure. |
| The dataset licence differs between the record and the paper. | Apply the stricter licence (CC BY-SA 4.0) to derived files. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Random seeds | Fixed seeds in the scripts (for example `SEED = 20261006`, `random_state=0`). The nucleus models used seeds 0 and 1. |
| Frozen choices | [code/final_config.json](code/final_config.json), saved on 7 Oct 2026. |
| Library versions | All pinned in [code/requirements.txt](code/requirements.txt) (for example scikit-learn 1.9.1, torch 2.14.1, timm 1.0.30). |
| Run the tool | `python inference.py --photos path/to/photos --out ranking.csv --sheet sheet.png` (in `code/`). |
| Rebuild proof | A fresh Kaggle T4 notebook rebuilt the chip pipeline in about 42 minutes. `python scripts/train_final_model.py` rebuilds the scorer. |
| Tests | No unit tests. The checks are rebuild-and-compare scripts (`scripts/f03_compare.py`). |

## 10. Impact and results

| Result | Value | Source |
|---|---|---|
| Chip photos, whole photo + 3 x 3 tiles | AUC 0.850 | 672 locked final photos, [README](README.md) |
| Chip photos, whole photo only | AUC 0.810 | Same photos |
| Gain from tiles | +0.040 (95% range 0.015 to 0.067) | Same photos |
| Nucleus counting error | 4.93 to 4.31 nuclei | 50 final BBBC039 images |
| Nucleus outline score (F1 at 0.75) | 0.855 to 0.901 | 50 final images |
| Droplet control simulator, mean size error | 1.333 um vs 1.946 and 2.062 for 2 rule controllers | Simulation only |
| Selection round | Rank 7 (tied) of 20 finalists, 86.50 / 100 | Kaggle overview page, saved in my research notes |
| Final round (30 Oct 2026) | No prize. Only the top 3 teams won prizes. | [Kaggle writeups page](https://www.kaggle.com/competitions/ai-4-s-open-innovation-artificial-intelligence-for-life-scien/writeups), read on 2 Nov 2026 |

In the selection round, "Breaking the Frame" was the highest-ranked finalist tool that reviews chip photos only.

## 11. Lessons learned

- A big frozen model plus a simple scorer is a strong, cheap start.
- Lock a final test set early. Open it only once.
- Report the failures and limits. Reviewers trust a report that shows them.
- In the selection round, "Technical Innovation" lost the most marks (25 of 30). "Explainability and Reliability" had the lowest share (8 of 10). Next time, add a new model part and a tested way to explain or refuse a score.
- Human time savings were not measured. Do not claim them.
