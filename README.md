# Can a phone tell if you're depressed?

I tested this on [GLOBEM](https://physionet.org/content/globem/), a research dataset of phone and wearable data. At first it looked like yes. Then I added one simple comparison, and the phone data turned out to add nothing.

**[Read the report](report/main.pdf)** (48 pages, research project at Hamburg University of Technology)

## What happened

Scores go from 0.5 (guessing) to 1 (always right).

| What the model could see | Score |
|---|---:|
| Phone data | 0.69 |
| Only how often that person had screened positive before | **0.84** |
| Both | 0.84 |

On its own, 0.69 looks useful. But knowing someone's earlier answers did much better, and adding phone data on top didn't help (difference −0.003, 95% CI −0.013 to 0.007).

I also checked whether phone data could tell one person's better weeks from their worse ones. It scored 0.51, about the same as flipping a coin, though there was little data per person to test that with.

![Bar chart: phone data alone scores 0.691, earlier answers alone 0.844, both together 0.841](report/figures/validity_boundary_auroc.png)

## What it could predict

Phone data was better at predicting behaviour, like what someone's phone would record tomorrow. Even there, most of it came from what that person had been doing recently (R² of 0.24, against 0.27 for the full model).

I also tried a small experiment on one Android phone. My first attempt did worse than doing nothing, and that's in the report too.

## Check my numbers

You don't need the original data for this:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .
python scripts/reproduce_report.py verify
```

The [claim map](report/CLAIM_SOURCE_MAP.md) links each number in the report to the file it came from. To rerun everything, you need your own [access to GLOBEM](DATA_ACCESS.md), then follow [these steps](REPRODUCIBILITY.md).

## Limits

- This is one dataset. Its depression label comes from short questionnaires that changed between years, and it isn't a medical diagnosis.
- It doesn't show that phone data can never help, only that it didn't here.
- The raw data isn't in this repo, because access to GLOBEM is controlled.

Code is [MIT](LICENSE).
