# Final summary: Breaking the Frame (AI4S Open Innovation, Kaggle)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the files in this repo. A line that uses a different source says so.

## 1. Summary

- **Competition:** [AI4S Open Innovation: AI for Life Science](https://www.kaggle.com/competitions/ai-4-s-open-innovation-artificial-intelligence-for-life-scien) on Kaggle, category "Model & Algorithm".
- **Team:** "Striker". I was the only member.
- **What I built:** A review aid for microscope photos of organ-on-a-chip samples. It sorts the photos so that the likely poor-quality samples come first. A person makes the final decision.
- **Main result:** Ranking score (AUC) 0.850 on 672 locked final photos. The whole photo alone gave 0.810.
- **Competition result:** I reached the final round. In the selection round I was rank 7 (tied) of 20 finalists, with 86.50 of 100 points.

## 2. Final algorithm and model

- **Feature model:** DINOv2 ViT-L/14 (`vit_large_patch14_dinov2.lvd142m`, through `timm`). It is a large, public image model. I keep it "frozen": its weights do not change.
- **Feature:** A list of numbers that describes a photo. DINOv2 makes 1 list for the whole photo and 1 list for each of 9 tiles in a 3 x 3 grid.
- **Scorer:** Logistic regression (a simple straight-line classifier) with strength setting C = 0.001. It turns the features into 1 score for each photo.
- **Format check:** The tool scores only the 2 camera formats that the training data supports (grey 2056 x 1542 and colour 2048 x 1536). Other formats, and small 640 x 480 photos, go to manual review with no score.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | A folder of microscope photos (`.png`, `.jpg` or `.tif`). |
| **Inside the tool** | Each photo becomes a grey photo. DINOv2 reads the whole photo at long side 518 px. It also reads 9 tiles cut from the photo at long side 1036 px. The tile features are joined by mean and max. |
| **Output** | `ranking.csv` with `photo`, `format`, `route`, `p_bad` and `rank`. Rank 1 is the first photo to review. An optional `sheet.png` shows example photos with their scores. |
| **Score meaning** | `p_bad` is a ranking score, not a true probability. AUC 0.850 means good ordering. It does not mean 85% accuracy. |

## 4. Libraries and frameworks

- Python 3.12 / 3.13, PyTorch 2.14.1, timm 1.0.30 (DINOv2)
- scikit-learn 1.9.1 (logistic regression), scikit-image, NumPy, SciPy, pandas, Pillow, tifffile, matplotlib
- Gymnasium and Stable-Baselines3 (the control-simulator study)
- Compute: Modal cloud (A100 GPU), Kaggle notebooks (T4 GPU), and my Mac

## 5. Training pipeline

1. Download the Organ-on-a-Chip Image Dataset ([Zenodo 10203721](https://zenodo.org/records/10203721)). Check the files, the decoding, and duplicates.
2. Split the photos by filename group into 2,397 development photos and a locked final set of 675 photos.
3. Turn each photo into a grey photo. Calculate DINOv2 features for the whole photo and the 3 x 3 tiles.
4. Train the logistic regression on the development photos. Pick the settings with grouped cross-validation inside the development set.
5. Freeze all choices on 7 Oct 2026 ([code/final_config.json](code/final_config.json)).
6. Open the locked final set once and score it.
7. Rebuild the whole chip pipeline in a fresh Kaggle GPU notebook to prove that it runs again.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| Simple methods (A01) | AUC 0.695 | The task is learnable. |
| Small model, ResNet18 (A02) | AUC 0.768 | A small model is not enough. |
| Big frozen model, DINOv2 ViT-L (A02) | AUC 0.843 | A big, modern model gave the largest gain. |
| Whole photo + tiles (X01) | AUC 0.877 in development (+0.034) | Tiles add local detail. This became the final method. |
| Flips, turns, brightness changes (A05) | +0.005 | Too small to use. |
| Class weighting, sample details, 2-model guard (A06, A07, A10) | No gain | Extra parts did not help. |
| Confidence correction, Platt scaling (A08) | Worse (0.829) | Keep the raw scores. |
| Train the last part of DINOv2 | No clear gain | The frozen model was enough. |
| Heat maps to explain the score (A12) | Failed a removal check | I do not show heat maps as explanations. |
| Nucleus counting: U-Net vs threshold + watershed (B01, B02) | Count error 4.45 vs 6.73 | A small neural network counts better than rules. |
| Learned droplet control with PPO vs rule controllers (R02) | Better in the simulator | Reinforcement learning helped only in simulation. |
| Reinforcement learning to pick labels (R05) | Worse than random | Not useful here. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| Small 640 x 480 photos scored badly (AUC 0.537 in development). | Send them to manual review with no score. |
| Photo edges alone kept about 97% of the signal. The model may use photo-wide clues, not only cells. | I do not claim that the model looks only at cells. |
| The dataset has no chip ID. Related photos could leak between splits. | Split by filename groups. I state this limit. |
| The first simulator evaluation had 2 scoring problems. | I repaired the scoring and scored again on 50 new scenarios. The gain stayed. |
| A saved scikit-learn model loads only with the same library version. | Pin all versions in [code/requirements.txt](code/requirements.txt). Add a script that rebuilds the scorer. |
| A strict install test (F06) failed on Kaggle. The cause is unknown. | Reported as a failure in the report. |
| The dataset licence differs between the record and the paper. | Apply the stricter licence (CC BY-SA 4.0) to derived files. |

## 8. My own contribution

This was a solo entry. I designed the experiments, wrote all the code, ran all the jobs, wrote the report, and made the demo video and the final-round talk. All commits in this repo are mine.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Chip photos, whole photo + 3 x 3 tiles | AUC 0.850 | 672 locked final photos, [README](README.md) |
| Chip photos, whole photo only | AUC 0.810 | Same photos |
| Gain from tiles | +0.040 (95% range 0.015 to 0.067) | Same photos |
| Nucleus counting error | 4.93 to 4.31 nuclei | 50 final BBBC039 images |
| Nucleus outline score (F1 at 0.75) | 0.855 to 0.901 | 50 final images |
| Droplet control simulator, mean size error | 1.333 um vs 1.946 and 2.062 for 2 rule controllers | Simulation only |
| Selection round | Rank 7 (tied) of 20 finalists, 86.50 / 100 | Kaggle overview page, saved in my research notes |
| Final round (30 Oct 2026) | Not recorded in the repo | - |

Among the finalists, "Breaking the Frame" was the highest-ranked tool that reviews chip photos only.

## 10. Lessons learned

- A big frozen model plus a simple scorer is a strong, cheap start.
- Lock a final test set early. Open it only once.
- Report the failures and limits. Reviewers trust a report that shows them.
- In the selection round, "Technical Innovation" lost the most marks (25 of 30). "Explainability and Reliability" had the lowest share (8 of 10). Next time, add a new model part and a tested way to explain or refuse a score.
- Human time savings were not measured. Do not claim them.
