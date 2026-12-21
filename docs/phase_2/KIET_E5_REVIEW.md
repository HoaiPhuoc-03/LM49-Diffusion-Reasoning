# Kiệt’s E5 reward review

Evidence comes from Thi’s [runtime report](E5_AND_RUNTIME.md) and the two E5 `rollouts.jsonl` files in the [shared Drive folder](https://drive.google.com/drive/folders/1oXfyv79UWSY1y9M0TFxr8ui1DAVUyECw). The raw outputs remain on Drive.

| Estimator | Prompts | Completions rescored | Reward mismatches | Mixed-reward groups |
|---|---:|---:|---:|---:|
| Sampled PKL | 10 | 20 | 0 | 2 |
| Mean-field | 10 | 20 | 0 | 3 |

The shared numeric scorer reproduces all 40 saved rewards. The mixed groups are `main/train/3272` and `main/train/3833` for both runs, plus `main/train/3365` for mean-field. For example, 3833 has gold 6 and completions ending in boxed 9 and boxed 6, yielding `[0, 1]`.

For `main/train/957`, the first completion ends with `\boxed{240} minutes` and the second with `\boxed{44}`. Gold is 240. The current scorer returns `[0, 0]`. Accepting trailing units could change the group to `[1, 0]`. Discuss the rule with Phước before changing the shared scorer and training reward. For 3272, the malformed boxed answer contains 4500 against gold 1800, so accepting units would not make it correct.

These are E5 smoke results. They establish neither final checkpoint accuracy nor completion of the final comparison. The resumable evaluation CLI still needs a real GPU run on the integrated branch.
