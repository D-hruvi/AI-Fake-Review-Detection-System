# Training data (hotel reviews)

| File | Source | In repo |
|---|---|---|
| `maide_english.csv` | MAiDE-up (Ignat, Xu & Mihalcea, Findings of NAACL 2025), English subset: real hotel reviews (`label=0`) and GPT-4-generated hotel reviews (`label=1`) from 10 cities. Upside/downside fields joined into one text; reviews under 8 words dropped. MIT licence, see `MAIDE_UP_LICENSE.txt`. Original: https://github.com/MichiganNLP/multilingual_reviews_deception | yes |
| `deceptive-opinion.csv` | Ott et al. Deceptive Opinion Spam Corpus v1.4 (ACL 2011, NAACL 2013): 1,600 Chicago hotel reviews, truthful vs human-written deceptive. Available on Kaggle as "Deceptive Opinion Spam Corpus". | add locally |
| `llm_fake_reviews.json` | Own multi-style Claude-generated hotel reviews: list of `{"text", "prompt_style"}` | add locally |

Columns of `maide_english.csv`: `text, label, group (maide_real | maide_gpt4), city, sentiment`.
