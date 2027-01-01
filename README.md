# Creator Analytics + Content Idea Generator

**Find out what actually works on a creator's channel, then turn that into ranked content ideas.**

A Python analytics project for YouTube and Instagram creators. It cleans post-level data, works out which formats, topics, posting times and packaging choices drive reach, trains a model that predicts how a new post will perform, and generates content ideas scored by that model. You can use it through an interactive Streamlit dashboard or from the command line. Claude can optionally write the ideas, and the project works fully without an API key.

![CI](https://github.com/digvijay-data/creator-analytics-idea-generator/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://creator-analytics-idea-generator.streamlit.app)

![Demo](docs/images/demo.gif)

## At a glance

| | |
|---|---|
| **Business problem** | Creators and agencies guess what to post next. Raw view counts hide what actually works, so time and money go into content that under-performs. |
| **How it solves it** | Normalises every post against the creator's own baseline, measures which formats, topics, posting times and title/thumbnail choices lift reach, predicts how a draft will perform, and turns the findings into ranked content ideas. |
| **Technology** | Python, pandas, scikit-learn (gradient boosting), Streamlit, Plotly, Matplotlib, Anthropic Claude API (optional), pytest, GitHub Actions |
| **Final output** | An interactive dashboard, a static report with charts ([`reports/RESULTS.md`](reports/RESULTS.md)), a ranked idea list (CSV) and a draft-post scorer |
| **Run or test it** | [Live demo](https://creator-analytics-idea-generator.streamlit.app), or `pip install -r requirements.txt` then `streamlit run app/streamlit_app.py`. Tests: `pytest -q` |

---

## Business problem

Creators post every day but rarely know *why* one video gets 5x the usual views and the next one flops. Raw view counts are misleading: a creator's audience grows over time, Shorts naturally get more views than long videos, and one viral post skews every average. This project answers four practical questions:

1. **What should I post?** Which topics are strong and still rising in my niche?
2. **In what format?** Shorts and Reels versus long videos, for reach and for follower growth.
3. **When should I post?** Which day and time give the best results?
4. **How should I package it?** Does a number in the title, a question, a face on the thumbnail or Hinglish help?

**Who it is for:** individual creators, social media managers and creator agencies who need a repeatable, data-backed content plan instead of guesswork. In a freelance setting, the same pipeline can be pointed at a client's own export to deliver a content audit and a 30-day idea plan.

**Business value:** posting the same amount of content, but choosing formats, slots and packaging the data favours, means more reach per post. In the sample data, posting in prime time, using a face on the thumbnail and a 40 to 65 character title are each worth about a 20 to 27% lift on their own.

## How it works

```mermaid
flowchart LR
    A[(Post-level CSV<br/>YouTube Studio / Instagram export<br/>or sample dataset)] --> B[data.py<br/>validate, map columns,<br/>feature engineering]
    B --> C[Performance index<br/>views vs creator's<br/>own rolling median]
    C --> D[analysis.py<br/>formats, timing heatmap,<br/>packaging lifts, topics,<br/>viral outliers]
    C --> E[model.py<br/>gradient boosting,<br/>time-based split]
    D --> F[ideas.py<br/>rules engine]
    D --> G[ideas.py<br/>Claude engine<br/>optional]
    F --> H{Score every idea<br/>with the model}
    G --> H
    E --> H
    H --> I[Ranked ideas<br/>with reasons]
    D --> J[Streamlit dashboard]
    E --> J
    I --> J
    D --> K[report.py<br/>PNG charts + RESULTS.md]
```

1. **Ingest and validate:** load a CSV, map common export column names, drop broken rows and fill optional fields.
2. **Normalise:** compute the performance index so that big and small creators, and old and new posts, are compared fairly.
3. **Analyse:** find which formats, posting slots, topics and title/thumbnail choices lift performance.
4. **Predict:** train a gradient boosting model on older posts and test it on newer ones.
5. **Generate ideas:** pick strong and rising topics the creator has not over-used, apply the winning format, slot and title hooks, then score each idea with the model. Claude can write the ideas instead when an API key is set.
6. **Deliver:** an interactive dashboard, a static report and a downloadable idea list.

## Tested on 300 real YouTube channels

The sample data below is generated, with effects I planted, so good scores on it prove only that the code works. I therefore ran the same analysis on **75,708 videos from 300 real channels** in the [YouNiverse](https://zenodo.org/record/4650046) research dataset (Ribeiro & West, CC BY 4.0). It changed the project.

| On real channels | What I found |
|---|---|
| **Title tricks** | Small. A question title goes with +4% views, a 40 to 65 character title with +2%, a number with nothing clear |
| **Best weekday** | The usual method promises **+46%**; later videos on that day got **+2%**. The estimate used here promises +6%, and they got +3% |
| **First version of the prediction model** | Useless: R² -0.01, rank correlation 0.07 |
| **Current model** | R² **0.24**, rank correlation **0.42**. The fifth of new videos it rates highest got a median **1.69x** of the channel's usual views, the rest 0.85x |

What fixed the model is the creator's own history: a title that shares words with their earlier hits tends to do well again ([`history.py`](src/creator_analytics/history.py)). I developed this on 279 other channels; the table shows the 300 that were kept apart for testing. The split is by time, so the model only ever predicts later videos.

**Limits:** the videos are in English, from 2006 to 2019, so before Shorts. The dataset has dates but no times, thumbnails or follower counts, so posting hours and faces on thumbnails are still tested only on generated data. The model is good for ranking ideas, not for forecasting exact views: a few viral videos keep its average error close to the baseline (2.47 against 2.56). These are links between title and views, not proof that changing a title causes more views.

Pick **Real YouTube channels** in the dashboard's sidebar to explore 8 of them. To reproduce the table, follow the steps at the top of [`evaluate_real_channels.py`](scripts/evaluate_real_channels.py) (120 MB download, about 30 seconds to run). Output: [`reports/real_channels.json`](reports/real_channels.json).

![Model tab on real YouTube channels](docs/images/real_channels_model.png)

## Key results (sample dataset)

> These figures come from the bundled synthetic dataset of 3,073 posts by 8 creators (Jan 2024 to Dec 2025). Full tables are in [`reports/RESULTS.md`](reports/RESULTS.md).

| Insight | Finding |
|---|---|
| **Format** | YouTube Shorts (1.27x) and Reels (1.24x) out-reach long videos (0.86x), but long videos gain **3.4x more followers per 1,000 views** |
| **Timing** | Posting in the evening (18:00 to 21:59 IST) lifts the median performance index by **+27%**. Saturday evening is the best slot: expect about **1.21x** from new posts there (past posts: 1.47x) |
| **Packaging** | Face in thumbnail **+23%**, a 40 to 65 character title **+20%**, Hinglish **+15%**, a number in the title **+9%**. A question title shows +10%, but its 95% range includes zero, so it is marked "could be chance" |
| **Topics** | "AI tools" (2.55x, rising), "AI for students" (2.21x, rising) and "high protein meals" (1.44x, +65% momentum) are the strongest opportunities |
| **Model** | On the most recent 20% of posts it explains 25% of the variance in log performance (R² 0.25 against 0.00 for the baseline), with a Spearman rank correlation of 0.50 |

### Advice that holds up on the next posts

A dashboard that shows the best cell of a day-by-hour heatmap mostly shows luck: there are 56 cells, and a single creator has only a few posts in each. I tested this on 197 generated channels. The slot was picked from each creator's first 70% of posts, then checked on their last 30%.

| How the best slot is chosen | What it promises | What later posts got |
|---|---:|---:|
| Highest past median (the usual way) | 1.70x | 1.21x |
| **Day effect + time effect, shrunk by sample size (used here)** | **1.17x** | **1.22x** |

The slots are about equally good. The difference is that the second number is one you can plan with. Reproduce it with `python scripts/check_slots.py`.

Packaging lifts come with a 95% range for the same reason, and any range that includes zero is marked "could be chance". When I shuffled the performance numbers so that nothing had a real effect, only 2 of 105 lifts were called clear.

### Model performance

| Metric (test set: 615 most recent posts) | Model | Baseline (always predict the median) |
|---|---:|---:|
| R² on log performance index | **0.252** | -0.002 |
| Mean absolute error on index | **0.773** | 0.864 |
| Spearman rank correlation | **0.500** | n/a |

On this generated data the most important features are format and topic. On real channels it is the creator's own history (see [`reports/figures/feature_importance.png`](reports/figures/feature_importance.png)).

<table>
<tr>
<td><img src="reports/figures/format_performance.png" alt="Format performance"></td>
<td><img src="reports/figures/feature_lift.png" alt="Packaging lifts"></td>
</tr>
<tr>
<td><img src="reports/figures/posting_heatmap.png" alt="Posting heatmap"></td>
<td><img src="reports/figures/topic_opportunity.png" alt="Topic opportunity map"></td>
</tr>
</table>

## Features

- **Performance index:** each post's views divided by the creator's median over their previous 30 posts. 1.0 means a typical post. This removes audience size and channel growth, so a creator with 7k views and one with 150k can be compared fairly.
- **Format, timing and packaging analysis:** lifts with 95% ranges, a day-by-hour heatmap, and best posting slots with the result to expect from new posts.
- **Topic opportunity map:** each topic's strength plotted against its momentum (last 6 months versus earlier).
- **Viral outlier detection:** a Tukey fence on the log performance index.
- **Performance prediction model:** gradient boosting with a time-based train/test split, so it is always tested on future posts, plus permutation feature importance.
- **Content idea generator** with two engines:
  - **Rules engine (default, no API key):** combines high-opportunity topics (strong, rising, not yet over-used by the creator), the creator's best formats and posting slot, and title hooks that the data favours.
  - **Claude engine (optional):** sends the same analytics summary to Claude for more creative ideas. If the API key is missing or the call fails, it falls back to the rules engine.
  - Ideas from both engines are scored by the prediction model and come with a plain-language explanation.
- **Draft scorer:** type a title, pick a format, topic and time, and get the expected performance before you post.
- **Bring your own data:** upload a CSV export. Common YouTube Studio column names are mapped automatically.
- **Tests and CI:** 33 pytest tests, including checks that the analysis recovers the effects planted in the synthetic data and finds almost nothing in shuffled data, plus ruff linting on GitHub Actions.

## Dashboard

| Formats & timing | Topics |
|---|---|
| ![Timing](docs/images/dashboard_timing.png) | ![Topics](docs/images/dashboard_topics.png) |
| **Idea generator** | **Model and draft scorer** |
| ![Ideas](docs/images/dashboard_ideas.png) | ![Model](docs/images/dashboard_model.png) |

### More screenshots

| Single-creator view (Masala Lab) | Formats & timing for one creator |
|---|---|
| ![Creator view](docs/images/creator_view.png) | ![Creator timing](docs/images/creator_timing.png) |
| **Scoring a draft post before publishing** | **Analysing an uploaded YouTube Studio export** |
| ![Draft scorer](docs/images/draft_scorer.png) | ![Upload](docs/images/upload_csv.png) |

All screenshots are of the app running locally with `streamlit run app/streamlit_app.py`.

## Quick start

```bash
git clone https://github.com/digvijay-data/creator-analytics-idea-generator.git
cd creator-analytics-idea-generator
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py                    # open http://localhost:8501
```

### Command line

```bash
export PYTHONPATH=src                                  # or: pip install -e .

python -m creator_analytics.cli generate-data          # regenerate data/creator_posts.csv
python -m creator_analytics.cli report                 # charts + reports/RESULTS.md
python -m creator_analytics.cli ideas --creator "Masala Lab" -n 8 --csv ideas.csv
```

Example output:

```
1. High protein meals: the simple step-by-step guide for 2026
   YouTube Short | post Wed 18:00-21:00 | predicted 2.85x typical
   Why: 'high protein meals' runs at 1.44x a typical post in food and is rising (+65% in the last 6 months)...
```

### Optional: ideas from Claude

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # see .env.example
python -m creator_analytics.cli ideas --creator "Byte Bazaar" --llm
```

The default model is `claude-opus-5-5`. You can change it with `CREATOR_IDEAS_MODEL`. In the dashboard, the "Use Claude" switch turns on automatically when a key is set.

### Deploy your own live demo (Streamlit Community Cloud, free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **Create app**, choose this repository, branch `main`, main file `app/streamlit_app.py`.
3. Under **Advanced settings**, pick Python 3.12 and set the app URL to `creator-analytics-idea-generator`.
4. Optional: add `ANTHROPIC_API_KEY = "..."` under **Secrets** to turn on the Claude idea engine.

The app uses the bundled sample dataset, so it works immediately with no setup.

### Tests

```bash
pytest -q        # 33 tests, about 10 seconds
```

## Using your own data

Upload a CSV in the dashboard's sidebar, or pass `--data my_posts.csv` on the command line.

| Column | Required | Notes |
|---|---|---|
| `published_at` | yes | Any date-time format pandas can read |
| `title` | yes | |
| `views` | yes | |
| `likes`, `comments`, `shares`, `saves`, `followers_gained` | no | Used for engagement and follower growth |
| `format` | no | `long_video`, `short`, `reel` or `carousel` |
| `topic` | no | Guessed from title keywords if missing |
| `creator`, `niche`, `language`, `thumbnail_has_face` | no | |

YouTube Studio names such as `Video title`, `Video publish time` and `Subscribers` are recognised automatically. See [`data/upload_template.csv`](data/upload_template.csv) for the minimal format, or try uploading [`data/example_youtube_studio_export.csv`](data/example_youtube_studio_export.csv), which uses YouTube Studio column names.

## About the data

Real per-post analytics are private to each channel, so next to the real channels above, which lack posting times and follower counts, the project ships with a **documented synthetic dataset** generated by [`synthetic.py`](src/creator_analytics/synthetic.py). It contains 8 fictional Indian creators across food, tech, finance, fitness, education and travel. It models:

- audience growth for each creator and different posting frequencies
- format effects, prime-time and weekend lifts, and packaging effects (number, question, face, Hinglish, title length)
- topic strength with yearly trends, for example rising "AI tools" and falling "tech news"
- log-normal noise and a 2% chance of a viral spike (5x to 20x)

Every planted effect is listed in `GROUND_TRUTH`, and the tests check that the analysis recovers them. This is how you validate an analytics pipeline before trusting it on real data. The model's R² of 0.25 is close to the roughly 0.27 ceiling that the deliberate noise allows: post-level reach is inherently noisy, which is why the project reports ranking quality (Spearman) and compares the model with a baseline.

## Project structure

```
creator-analytics-idea-generator/
├── app/streamlit_app.py          # interactive dashboard
├── src/creator_analytics/
│   ├── synthetic.py              # documented synthetic data generator
│   ├── data.py                   # loading, validation, feature engineering
│   ├── analysis.py               # KPIs, lifts, heatmap, topics, outliers
│   ├── history.py                # how a creator's earlier titles did
│   ├── model.py                  # performance prediction model
│   ├── ideas.py                  # rules engine + optional Claude engine
│   ├── report.py                 # static charts + RESULTS.md
│   └── cli.py                    # command-line interface
├── tests/                        # pytest suite
├── scripts/                      # checks on real channels and on slot advice
├── data/                         # sample dataset, 8 real channels, upload template, example export
├── reports/                      # generated figures and RESULTS.md
└── docs/images/                  # dashboard screenshots
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · Plotly · Matplotlib · Anthropic Claude API (optional) · pytest · GitHub Actions

## Ideas for extension

- Pull data directly from the YouTube Data API and the Instagram Graph API
- Add thumbnail image features with a small vision model
- Run A/B title tests and log the outcomes to improve the model over time

## License

Code: MIT, see [LICENSE](LICENSE). `data/real_youtube_sample.csv` is a selection from YouNiverse by Manoel Horta Ribeiro and Robert West, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with fewer columns and channel ids replaced by numbers.
