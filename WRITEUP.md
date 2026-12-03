# Bucky BookWorm: Badger Scribe Writeup

### Submission card

```
code_url: https://github.com/zwaseem128/Bucky-Bookworm---Badger-Scribe-MLM-26-/tree/v1.0-submission
writeup_url: https://github.com/zwaseem128/Bucky-Bookworm---Badger-Scribe-MLM-26-/blob/v1.0-submission/WRITEUP.md
models: stanford-oval/churro-3B + our LoRA adapters (Kade vision LoRA; Kade+survey; Dominy dominy484; Dominy dominy484 vision LoRA); yale-cultural-heritage/LightOnOCR-3-4B-cultural-heritage-eng + our Dominy LoRA; Dominy rows combined by a three-model word vote (churro-finetune/scripts/vote.py)
peak_vram: under 24 GB (every training and reading job ran on one 24 GB A10G; the exact peak was not logged)
leaderboard_cer: 0.109                  # selected submission: predictions/combined-e43af1f0/vote-9e5f4882/submission.csv
external_data: released train set only (LoRA, whole-document holdouts); machine-drafted Dominy labels re-checked against their own images by a second model pass (Claude Opus); no outside images
hardware: AWS SageMaker ml.g5.xlarge, NVIDIA A10G 24 GB   # informational, not scored
eval_wall_clock: about 2 h 10 min       # informational, not scored; ~0.3 min/page x 238 test pages with one adapter, plus ~30 min for each of the two extra Dominy voters
```

All of the pipeline code lives in [`churro-finetune/`](churro-finetune/): three SageMaker notebooks and the scripts they run. The tag `v1.0-submission` pins the exact code that produced the selected submission.

![Held-out CER by collection, before and after fine-tuning](writeup/fig1_cer_by_collection.png)

*Figure 1. Fine-tuning and reading rules suited to each collection cut held-out error four- to fivefold. Dominy is still twice as hard as the other two collections.*

## 1. Summary

We transcribe all three Badger Scribe collections with CHURRO-3B, a vision-language model pretrained on about 100,000 historical handwritten pages. Each collection gets its own small LoRA adapter and its own reading rules, and on Dominy three models vote on every word. Our selected submission scores **0.109 CER** on the public leaderboard. On whole documents we held out of training, it scores 0.063 on Kade, 0.066 on survey and 0.140 on Dominy.

Three decisions carried us there. Because the leaderboard weighs the three collections equally, we treated them as three problems rather than one. When Dominy stalled, we found that more and better training labels helped far more than bigger models: four other models, one of them nine times CHURRO's size, never beat fine-tuned CHURRO, while going from 24 to 484 reviewed Dominy pages cut error on the same pages by a third. And when no single model would improve further, we let three of them vote, which took the leaderboard from 0.119 to 0.109.

Dominy was the surprise. It is about two-thirds of our leaderboard error, and its test pages read much worse than our held-out ones (about 0.21 against 0.140). When we looked hard at our worst held-out page, much of its error turned out not to be the model's at all: the label contains a line that is not on the page (Section 6). The rest of this report follows that path, from one pipeline for everything, to one per collection, to the vote, to the labels themselves.

## 2. Pipeline architecture

The pipeline is three SageMaker notebooks. Notebook 1 ([`1_prepare_data.ipynb`](churro-finetune/1_prepare_data.ipynb)) downloads images and labels from S3 and holds out whole documents for evaluation. It splits survey spreads at the fold and drops the final postmark line from Kade training labels, because that line describes the side of the postcard that was never scanned. Notebook 2 ([`2_finetune.ipynb`](churro-finetune/2_finetune.ipynb)) trains each adapter as a SageMaker job on one A10G, scores the held-out pages after every epoch with the organizers' unchanged `metric.py`, and keeps every epoch's adapter so we can choose the best one. Notebook 3 ([`3_predict_test.ipynb`](churro-finetune/3_predict_test.ipynb)) reads the test pages with the chosen run for each collection, exactly as the held-out pages were read, and writes `submission.csv`.

Every collection uses `stanford-oval/churro-3B` (built on Qwen2.5-VL) with a rank-16 LoRA on the language layers. The Kade adapter also adapts the image encoder ("vision LoRA"). Survey uses an adapter trained on Kade and survey together. Dominy is read three times: by CHURRO with the dominy484 adapter, by `yale-cultural-heritage/LightOnOCR-3-4B-cultural-heritage-eng` with a LoRA trained on the same pages, and by CHURRO with a vision-LoRA version of the Dominy adapter. [`scripts/vote.py`](churro-finetune/scripts/vote.py) then combines the three readings word by word (Section 4).

Before reading, we enlarge small Kade postcards, boost Dominy contrast and cap every image at about one megapixel. While reading, a handful of rules can each be switched on or off. Short Dominy pages are read at all four rotations and the most confident reading is kept. The page's catalog record goes into the prompt. An ink check estimates how much text the page holds from its dark pixels and, if the model stops early, rereads the page in halves and then quarters. Readings that look far too short or too long are retried, and a mild repetition penalty (1.05) discourages loops. Section 5 measures what each rule is worth.

### One page through the pipeline: dominy_001_p003 (CER 0.083)

This held-out page shows the rules doing their job. It is the outside of an 1834 letter to Major Felix Dominy from George B. Brown of Sag Harbor about repairing a gold watch, and when folded it carried the address. The address runs sideways up the scan, next to pencil doodles. Short, rotated backs like this are about a fifth of the Dominy test set and the hardest part of it.

| As scanned: the only writing (red box) runs sideways. | Turned upright. Green regions are read correctly; orange regions hold the errors. |
|---|---|
| <img src="writeup/dominy_001_p003_scan.jpg" width="300"> | <img src="writeup/dominy_001_p003_upright.jpg" width="500"> |

|  | Text | CER |
|---|---|---|
| Reviewed label | Majr F Dominy / with a Watch E Hampton | – |
| Final model | Majr Fe Domeny / with a watch E Hampton | 0.083 |
| Rotation re-reading off | Mr Fe Domeny / Need a Watch & Spring / Cts | 0.528 |
| Catalog record off | Majr H Lanning / With a watch E Hampton | 0.222 |

1. "Majr" keeps the writer's abbreviation rather than modernising it to "Major". The initial comes out as "Fe", one extra character.
2. "with a Watch" loses only its capital W, which counts because the metric is case-sensitive.
3. "E Hampton", where the Dominys lived, is exact despite a heavy ink stroke through it.
4. The flourished D and the run of short strokes in "ominy" become "Domeny". With "Fe" and the w, that is 3 of 36 characters, the whole 0.083.

Rotation re-reading is what made this page work. The model read it at all four turns and kept the one it was surest of, by mean token log-probability: −0.737 at 0°, −0.706 at 90°, −1.027 at 180° and −0.318 at 270°. The winner was clear. With the rule off, the model reads the page sideways and invents a plausible repair note (0.528). The catalog record supplies the addressee's name; without it the model still finds the layout but writes "H Lanning" (0.222). The page also shows why we reviewed labels. The organizers' original label had the lines in a different order, and because the metric joins lines into one string, the same good reading scored 0.528 against it.

## 3. Data

The three collections are different problems. Kade is the letters of Anna Seifert (1932 to 1942) in Kurrent and Sütterlin script, and all 295 of its training labels were written by people. Survey is two-page field-notebook spreads, dense with chain measurements, where the reading order across the fold is unclear. Dominy mixes bills, letters and the backs of folded bills. Fronts are fairly readable; backs are short (median about 50 characters), often rotated and clouded by ink showing through from the other side.

Most English labels are machine drafts, and the drafts sometimes modernise historical spelling. Since the metric expects exact transcription, we estimate a floor of about 0.06 to 0.08 CER that no reader can get under. In November the organizers grew Dominy training from 36 to 484 pages and moved 30 pages into the test set, leaving 1,070 training and 238 test pages (141 Kade, 31 survey, 66 Dominy). We removed the 28 pages we had trained on that were now test pages and retrained.

Because nearly every Dominy label was a machine draft, we had Claude Opus check each one against its image using a written labeling guide. About 1.4% of characters changed: shifted money columns, misread names and modernised spellings were corrected, and digits that could only be inferred from page totals were marked illegible. We held out whole documents to match the test split: kade_007 and kade_112 (88 pages), survey_010 (35 pages) and seven Dominy documents (17 pages, fronts and backs). We never opened a test image and used no outside images.

## 4. What we tried

**One model, then three.** We started with one model for everything. Training on all three collections together took held-out CER from 0.375 to 0.205 in a single epoch, and a second epoch added nothing. That pattern of most of the gain arriving in epoch 1 held for nearly every later run. A single shared model was also hiding three different problems, so we split them.

Kade alone reached 0.094 by epoch 3 while its training CER fell to 0.02, so it was memorising pages rather than learning the hand. Starting from the Kade adapter and training on Kade and survey together at a lower learning rate brought survey from 0.099 to 0.066.

Dominy took most of the work. With only 27 training pages, our first Dominy run improved ordinary pages from 0.30 to 0.17 and then overfit in two telling ways: it wrote memorised ledger text onto short backs, and it stopped after a few hundred characters on 2,000-character ledgers. The reading rules in Section 2 grew out of those failures, along with rotated training images, gentler training and backs in the holdout. Together they took Dominy from 0.622 to 0.321 after training, and to 0.303 with reading changes alone.

**Bigger models did not fix it.** The obvious next step was a stronger model, and it did not pay off. On the same 24 pages, Qwen3-VL-8B reached 0.326 and olmOCR-2-7B 0.316: both started ahead of CHURRO and finished level with it. Later, Qwen3.8-27B on four 48 GB GPUs started at 0.220 on final Dominy but reached only 0.182 after three epochs, with training CER still at 0.171. It was underfitting, and where writing was unclear it wrote fluent text that was not on the page. Permissions, scarce capacity and a crash from the loss landing on the wrong GPU cost most of a week, and a single-GPU 4-bit version got worse with training (0.262 to 0.287) and was stopped. None of these larger models is part of the submitted pipeline.

![Dominy held-out CER by model, before and after fine-tuning](writeup/fig2_dominy_models.png)

*Figure 2. Each model was fine-tuned once on the same 484 Dominy pages. The smallest model finished best, no model beat CHURRO alone, and only the vote (dashed line) did better.*

**More and better labels did.** What did work was data. With 484 reviewed pages, CHURRO reached 0.149 on the 17 held-out pages (fronts 0.082, backs 0.206), and on ten pages shared with the earlier rounds it went from 0.293 to 0.197. The better model also overturned an earlier lesson. Reading short pages in patches had helped the 24-page model, but on the 484-page model it raised CER to 0.244, keeping dark printed letterheads and losing faint handwriting. A rule that rescues a weak model can hurt a strong one, so we re-measured every rule on the final model (Section 5).

**Vision LoRA.** Adapting the image encoder helped most where the script was least like CHURRO's pretraining. On Kade it took CER from 0.105 to 0.063 and improved 87 of 88 pages, matching the Bücherwurm team's finding on German. On survey, a matched pair of runs trained and read in the same kind of job gave 0.101 against 0.133, and it still won (0.058 against 0.067) when three nearly blank half-spreads were left out. On Dominy it was slightly worse (0.156 against 0.149).

**Different mistakes, so a vote.** By the last week no single model beat fine-tuned CHURRO on Dominy, but they failed on different pages. LightOnOCR-3-4B reached 0.159 after training, and choosing the better of it and CHURRO on each page, with the label in hand, would have given 0.104. The question was how to choose without the label. Model confidence often favoured broken readings, matching reading length to ink gave only 0.162, and routing backs to one model and fronts to the other gained 0.006.

So we let the models vote word by word. The two other readings are aligned to the base CHURRO reading, with line breaks treated as words so line order survives. Where two models agree their word wins; where all three disagree the base wins; a missing line or extra word is added only if both others agree. No confidence scores are used. On the 17 held-out pages the vote moved CER from 0.149 to 0.140, and it held when any one document was left out. We expected about 0.003 on the leaderboard. Instead the vote changed 43 of 66 test pages and moved the leaderboard from 0.119 to 0.109, roughly 0.03 on Dominy alone.

The vote has a weakness we found afterwards. Two of its three voters are CHURRO adapters trained on the same 484 pages, so they share mistakes and can outvote a correct LightOnOCR reading. Counting, on the held-out pages, how often each model also misses the words base CHURRO misses makes this concrete, and it predicts which third voter works best:

| Third voter (with CHURRO and LightOnOCR) | Word error rate alone | Also wrong when CHURRO is wrong | Vote CER (17 pages) |
|---|---|---|---|
| CHURRO with vision LoRA (submitted) | 18.0% | 86.7% | 0.140 |
| olmOCR-2-7B | 19.4% | 80.0% | 0.154 |
| Qwen3.8-27B | 21.6% | 72.6% | 0.129 |
| For reference: LightOnOCR-3-4B / base CHURRO | 15.1% / 15.9% | 65.9% / – | CHURRO alone 0.149 |

Qwen3.8-27B is the weakest model on its own and the best third voter, because its mistakes overlap least with CHURRO's. That held when any one document was left out (0.005 to 0.014 better), but it rests on 17 pages, and submitting it would need one more four-GPU job over the 66 test pages ($10 to $15). The lesson we would pass on is that a voter should be chosen for how differently it fails, not for how well it scores alone.

Two held-out pages show both sides of this. On dominy_027_p003, a short back, CHURRO scored 0.20 and LightOnOCR 0.525, but vision-LoRA CHURRO read it almost perfectly (0.03). The vote kept most of that (0.075), and this one page is most of the vote's held-out gain. On the letter page dominy_078_p005, LightOnOCR scored 0.074 against CHURRO's 0.315, and there two agreeing CHURRO adapters can outvote the better reader. On dominy_078_p004 the roles reverse (CHURRO 0.191, LightOnOCR 0.404), and vision-LoRA CHURRO read only the seal and postmark (0.53). Every model has pages it reads badly, which is why they vote.

## 5. Results

Our leaderboard score moved in three steps, each from one change we could name:

| Submission | Change | Public leaderboard CER |
|---|---|---|
| First combined submission | Kade + survey adapter; CHURRO dominy484 for Dominy | 0.129 |
| Kade vision LoRA | Kade rows from the vision-LoRA adapter | 0.119 |
| **Dominy word vote (selected)** | Dominy rows from the three-model vote | **0.109** |

To see where the error lives, we submitted Dominy predictions alone, leaving every other row at 1.0. A score of 0.746 means Dominy's test CER is 3 × 0.746 − 2 = 0.238 for CHURRO alone, which leaves about 0.06 each for Kade and survey. The vote's 0.010 leaderboard gain then puts Dominy at roughly 0.21.

### How the submitted file was produced

The selected file is `predictions/combined-e43af1f0/vote-9e5f4882/submission.csv`, written under the SageMaker working folder `churro-work/`. To regenerate it on an `ml.g5.xlarge` (or as SageMaker jobs launched from a small notebook instance):

1. Run [`1_prepare_data.ipynb`](churro-finetune/1_prepare_data.ipynb) top to bottom. It downloads the competition data from S3 and writes the held-out split from [`dev_ids.csv`](churro-finetune/dev_ids.csv).
2. Train the four CHURRO adapters with [`2_finetune.ipynb`](churro-finetune/2_finetune.ipynb), Step 4: the Kade vision-LoRA run (`RUN = "kade"` with holdout A, kade_007 and kade_112, and vision LoRA on), the Kade + survey run (`RUN = "kade-survey"`, `INIT_ADAPTER` = the Kade adapter), and the two Dominy runs on the 484-page set (`RUN = "dominy"` with the `DOMINY_HOLDOUT` documents as checked in, vision LoRA off and on). Train the LightOnOCR Dominy adapter with [`2_finetune_lightonocr.ipynb`](churro-finetune/2_finetune_lightonocr.ipynb). Each run's settings are saved as `job_args.json` next to its adapters in `churro-work/runs/`, and the run folder name spells out every setting (for example `dominy-ep4-lr0.0001-r16-augall-overnone-vis1-px1003520-...-dominy484`).
3. In [`3_predict_test.ipynb`](churro-finetune/3_predict_test.ipynb), set `USE` in Step 3 to the Kade vision-LoRA run for `kade_letters`, the Kade + survey run for `survey_notes` and the dominy484 run (vision LoRA off) for `dominy_accounts`; the chosen names are saved to `predictions/combined-e43af1f0/runs_used.json`. Steps 4 and 5 write `predictions/combined-e43af1f0/submission.csv` (leaderboard 0.119).
4. Run Step 5c with `VOTE` as checked in (base = the Dominy run from `USE`, then the LightOnOCR run, then the vision-LoRA Dominy run). It prints the held-out check (0.1495 → 0.1397) and writes `predictions/combined-e43af1f0/vote-9e5f4882/submission.csv`, which replaces only the 66 Dominy rows.

Training uses seed 42 throughout. We pin `transformers` 4.57.6 and `peft` 0.21.2 for CHURRO, olmOCR and Qwen3-VL ([`requirements.txt`](churro-finetune/requirements.txt)), and `transformers` 5.24.0 and `peft` 0.22.0 for LightOnOCR and Qwen3.8-27B, whose newer architectures need them. Readings repeat exactly within one job but can drift slightly across machines (below), so a rerun should land very close to, but not always byte-identical with, the submitted file.

### Held-out numbers by model

Every model we screened was read on the same held-out pages with `metric.py` and the same reading rules, before and after one training run with CHURRO's settings. Models that could not beat CHURRO on Dominy, where it needed help most, were not run on Kade or survey, where it already scored about 0.06.

| Model | Training | Kade (88 pages) | Survey (35) | Dominy (17) |
|---|---|---|---|---|
| CHURRO-3B | None | 0.327 | 0.356 | 0.551 |
| CHURRO-3B | LoRA, language layers | 0.105 | 0.066 (submitted) | 0.149 |
| CHURRO-3B | LoRA, language + vision | 0.063 (submitted) | 0.101 (survey only) | 0.156 |
| LightOnOCR-3-4B | None / LoRA | Dominy voter only | Dominy voter only | 0.189 / 0.159 |
| olmOCR-2-7B | None / LoRA | screened out | screened out | 0.333 / 0.226 |
| Qwen3.8-27B | None / LoRA, 3 epochs | screened out | screened out | 0.220 / 0.182 |
| Qwen3.8-27B, 4-bit | None / QLoRA, stopped | screened out | screened out | 0.262 / 0.287 |
| Word vote of three | | | | **0.140 (submitted)** |

![What each reading rule is worth on the final Dominy model](writeup/fig3_reading_rules.png)

*Figure 3. On the final Dominy model, three reading rules are each worth about 0.04. Patch reading, which helped an earlier and weaker model, now costs almost 0.10.*

### What each rule adds

Fine-tuning was the largest gain everywhere. To see what each reading rule adds on top, we switched one rule at a time on the final models and reread the same pages in the same job, which avoids the machine-to-machine differences described below. Kade was measured on 24 held-out pages, survey on all 35, Dominy on all 17.

| Change | Collection | Without | With | What it shows |
|---|---|---|---|---|
| More training pages (24 to 484, reviewed) | Dominy | 0.293 | 0.197 | Data beat every model swap (same 10 pages) |
| Catalog record in the prompt | Dominy | 0.194 | 0.149 | Names who a bill was for; mostly backs |
| Ink check (reread halves, then quarters) | Dominy | 0.193 | 0.149 | Catches readings that stop early |
| Rotation re-reading of short pages | Dominy | 0.187 | 0.149 | 4 pages better, 3 worse |
| Contrast boost | Dominy | 0.161 | 0.149 | One page (dominy_078_p004) |
| Repetition penalty 1.05 | Dominy | 0.139 | 0.149 | Hurts backs, where short words truly repeat |
| Patch reading of short pages | Dominy | 0.149 | 0.245 | Keeps letterheads, drops faint ink |
| Three-model word vote | Dominy | 0.149 | 0.140 | Leaderboard 0.119 to 0.109 |
| Vision LoRA | Kade / survey / Dominy | 0.105 / 0.133 / 0.149 | 0.063 / 0.101 / 0.156 | Helps unfamiliar script most |
| Splitting spreads at the fold | Survey | 0.122 | 0.080 | Stops pages being mixed or reordered |
| Repetition penalty 1.05 | Survey | 0.092 | 0.080 | Prevents loops on two pages |
| Postmark guess on small cards | Kade | 0.076 | 0.070 | Four pages |
| Retry, enlarging, catalog spelling fix | All | – | – | Neutral or slightly worse; retry never helped |

Three rules carry Dominy: the catalog record, the ink check and rotation re-reading, each worth about 0.04. The repetition penalty is a genuine trade-off. It costs Dominy about 0.01, all of it on backs, but saves two survey pages from looping, and we kept one setting for both. (The survey figures here are 0.080 rather than the 0.066 in the model table because they were reread on a different machine, as explained below.)

**Label review.** Our label review gave a mixed result. Trained on the organizers' original labels and scored against our reviewed ones, the final Dominy setup led at epochs 1 and 2 (0.143 and 0.168 against 0.182 and 0.229) but fell behind at epochs 3 and 4 (0.177 and 0.198 against 0.150 and 0.149), and epoch 4 is the one we submit. The best epochs are close, so the review did not clearly raise the best reachable score, though it did give a run that kept improving. Scoring against reviewed labels slightly favours the reviewed run, and one run per label set cannot separate these effects from training noise.

**Where it is strong and weak.** By page type, Kade is our strongest collection and survey is close behind, apart from nearly blank half-spreads. Dominy fronts (0.076 after the vote) read almost as well as Kade, while Dominy backs (0.190) remain our weakest page type. The 17-page Dominy holdout is small: one page contributes about 0.04 of the 0.149, and a 0.5 swing on one page moves the total by 0.03. Readings also repeat exactly within one job (the final Dominy setup scored 0.1495 twice) but not across machines. The same survey adapter scored 0.066 on the GPU notebook on November 11 and 0.080 with the same settings and labels on November 30, which is why every comparison above reads both variants in one job.

## 6. Failure analysis

Our failures fall into three kinds: pages where the label, not the reading, is wrong; pages where the model invents text because training never showed it anything like the page; and reading rules that rescue some pages while breaking others.

### dominy_013_p003: a bad score that is mostly a bad label (CER 0.76)

This is the back of an 1822 bill from Thomas Richards of New York for clock and watch repair supplies, scanned upside down with wax-seal stains and show-through. It is the worst of our 17 held-out Dominy pages, worth about 0.04 of the 0.149, and every model and setting we tried scored between 0.76 and 1.0 on it. That consistency made us look at the image itself.

| As scanned: the writing in the red box is upside down. | Turned upright. Green: model and label match the page; orange: one or both differ. |
|---|---|
| <img src="writeup/dominy_013_p003_scan.jpg" width="380"> | <img src="writeup/dominy_013_p003_upright.jpg" width="300"> |

| # | On the page (our reading) | Label | Final model |
|---|---|---|---|
| 5 | So far (faint, set apart) | do fa (placed first) | To far (placed last) |
| 1 | Bill of | bill of | Bill of |
| 2 | things Got at | (missing) | things Paid at |
| 3 | Thos Richards | Thomas Richds | Thos Richards |
| – | (not on this page) | No 36 Cheapside | – |
| 4 | N. York | N york | N. York |

1. The page has a large flourished B. The model is right and the label's small b costs it a character.
2. The second line is missing from the label altogether. The model gets its first and last words and guesses the middle one; "Got" is our best reading, not a certain one.
3. The writer abbreviated the first name and spelled out the surname, and so did the model. The label does the opposite, so the model is penalised twice for reading what is there.
4. "N. York" is exact; the label drops the full stop and the capital.
5. A faint "So far" sits near the fold. The model is one letter off; the label has "do fa" and places it first.

Worst of all, the label contains a whole line, "No 36 Cheapside", that is not on this page. It is probably Richards' shop address from the front of the bill, carried over by the drafting process. No model can read a line that is not in the image, and that line alone is 15 of the label's 55 characters. Meanwhile the model did its job: rotation re-reading chose 180° decisively (−0.334 against −0.575 for the next-best turn), and against our reading of the page the same output scores about 0.10 (0.36 if "So far" belongs first). The rules also kept it from being far worse. With rotation off, the model invents an addressee from the catalog record ("Mr Tuthill / Easthampton", 0.96); with the catalog record off, it counts dollar amounts up to $1500 until it runs out of tokens (1.0).

Correcting this single label would bring our held-out Dominy CER from 0.149 to about 0.11 with no change to the model. The test set's backs were drafted the same way, so part of the gap between our held-out Dominy score and the test score is probably label error that no model can remove. Our reading of this page has not yet been checked by a second person, so it should be confirmed before the label is changed or the 0.11 is quoted.

### Blank half-pages and invented text

Survey pages p0036 and p0037 score 1.0 and 0.58 because the model writes chain measurements such as "10.00 / 12.50" onto halves that are nearly empty. No survey training item is shorter than 176 characters, and 102 of 165 training spreads are trained whole but read in halves, so the model has never seen a blank half and assumes there must be text. Larger models fail the same way with more confidence: on dominy_001_p002, Qwen3.8-27B wrote a fluent phrase that is not on the page ("he proposes") and scored 0.247 against CHURRO's 0.064.

### Rules that rescue one page and break another

Patch reading took the clean letter dominy_078_p002 from 0.01 to 0.77, because only its printed letterhead passed the ink threshold. Vision LoRA added an address panel above an otherwise perfect transcription of dominy_017_p002 (0.05 to 0.27), most likely copied from the catalog record in the prompt, the same record that rescued dominy_001_p003. Beyond these, the common errors are familiar ones: expanded abbreviations (Nathl to Nathaniel), modernised spelling (expence to expense), dropped lines on backs and readings that run on too long. We suspected the larger models would modernise more, but a word-frequency count on the held-out Dominy pages found the opposite: Qwen3.8-27B modernised about half as often as CHURRO (4.7 against 10.6 per 1,000 label words). Its extra errors were invented text instead.

## 7. Borrowed and built

We built on Stanford OVAL's CHURRO-3B and Yale's cultural-heritage LightOnOCR-3-4B, and compared them against AllenAI's olmOCR-2-7B, Qwen3-VL-8B and Qwen3.8-27B. Training follows the Carpentries Incubator "ML with AWS SageMaker" workshop, and all scoring uses the organizers' `metric.py`. The Bücherwurm team's finding that vision LoRA helps German matched ours. Two of their findings did not hold for final Dominy: removing catalog metadata raised our CER from 0.149 to 0.194, and olmOCR did not beat CHURRO with 484 training pages. Kevin C. and Hayden E. helped us read Dominy and survey documents. We used Claude for coding and Claude Opus for label review.

Other teams can reuse the switchable reading rules ([`scripts/transcribe.py`](churro-finetune/scripts/transcribe.py), [`scripts/common.py`](churro-finetune/scripts/common.py)), the workshop-compatible SageMaker launcher ([`scripts/sagemaker_job.py`](churro-finetune/scripts/sagemaker_job.py)), a tiny-model smoke test that catches crashes on a laptop before any GPU is billed, the cost estimator ([`scripts/cost.py`](churro-finetune/scripts/cost.py)) and scripts for averaging epoch adapters and cross-checking models ([`scripts/average_adapters.py`](churro-finetune/scripts/average_adapters.py), [`scripts/cross_check.py`](churro-finetune/scripts/cross_check.py)). The word vote ([`scripts/vote.py`](churro-finetune/scripts/vote.py)) is about 130 lines with no dependencies and works on any three transcriptions of the same page. Our reviewed Dominy labels are available if the organizers want them.

## 8. Deployability

Everything runs on one 24 GB NVIDIA A10G (ml.g5.xlarge, $1.2575 an hour in us-east-2), and the notebook itself can sit on a small CPU instance because training and reading run as separate jobs. An adapter reads a page in about 0.3 minutes, so 1,000 pages take about five GPU-hours, or $6 to $7. The Dominy vote triples that work; each extra model took about 30 minutes for the 66 test pages, start-up included. Through November 23 our 35 jobs used 32.7 billed hours and cost about $45. Running work as jobs rather than on an open GPU notebook mattered: an idle notebook costs about a dollar an hour, and a failed launch about 12 minutes of billing.

An archivist would need an AWS account, scans uploaded to S3, and Notebook 3 with the run for each collection filled in. A new hand or a new kind of document would likely need a small labelled set and its own adapter, which Notebook 2 trains in a few hours.

## 9. Scaling to unlabelled pages (required)

**Which outputs can be accepted unread?** We tested the obvious answer first, and it does not work. Average token log-probability once preferred a broken upside-down reading (−0.017) to the correct upright one (−0.204). Choosing between LightOnOCR and CHURRO by confidence gave 0.159, no better than LightOnOCR alone, and two badly read Dominy pages had perfectly normal confidence. A confidence filter would wave through exactly the short, faint, rotated pages that cause most of our errors.

Structural checks were more trustworthy. The text length we estimate from dark pixels correlates with Dominy label length at r = 0.95, so a reading much shorter or longer than its ink is a reliable warning, and repeated text is trivial to detect. Agreement between models was the most useful signal of all: where two models agree on a word they are usually right, and the vote that relies on that cut Dominy test CER by about 0.03 without any confidence score. We have not yet measured how well disagreement predicts a wrong page, so we cannot yet give a librarian an accuracy figure for "accept when the models agree".

**What we compared.** As label generators on the 17 held-out Dominy pages, untrained CHURRO scored 0.551, olmOCR 0.333 and Qwen3.8-27B 0.220, against 0.149 for fine-tuned CHURRO. No off-the-shelf model was close to usable without training. Our own machine-assisted review changed 1.4% of Dominy characters, and dominy_013_p003 shows that a drafted label can still be badly wrong.

**What we would hand the Digital Collections Center.** Scans go to S3 by collection and are read by Notebook 3 with that collection's adapter on one 24 GB GPU. A page is flagged for a person if its text length does not match its ink, its text repeats, it needed rotating, or two models disagree on it. Staff review the flagged pages plus a small random sample of unflagged ones, which measures how many errors the flags miss, and every correction becomes a training label for the next adapter. Short backs should be checked first, since one wrong line there costs more than half the page.

## 10. Limitations and next steps

Our biggest open question is the Dominy gap between held-out and test pages: 0.149 against 0.238 for CHURRO alone, and 0.140 against about 0.21 with the vote. The holdout is small, and dominy_013_p003 suggests that some of the test error is in the labels. Below about 0.06 CER we may be measuring draft-label errors as much as model errors. The submitted adapters were trained with the held-out documents left out; we did not retrain on all labels before the deadline. Every run used seed 42, and base models are loaded by name rather than pinned to a commit. Training data was not versioned either: Dominy changed twice under the same filenames. Saving the model commit and a hash of `train.csv` in each run's `job_args.json` would close those gaps. Peak GPU memory was not logged; we only know every job fit on a 24 GB card.

With the time left, the most valuable step is to check the 32 Dominy labels our review marked as low-confidence the way we checked dominy_013_p003, since a single such page moves held-out CER by 0.04. After that we would retrain on all labels, teach survey what a blank half looks like, and test Qwen3.8-27B as the third voter on the test set. With another month we would read Dominy line by line from zoomed crops, hand-correct a small gold-standard English set, train Qwen3.8-27B further, and add the public Dominy collection if permitted.

## 11. Team contributions

- **Lokesh Sai Dasari:** built the SageMaker pipeline (three notebooks and job launcher), ran the fine-tuning experiments, led the Dominy label review and produced the submissions.
- **Chloe Oh:** gathered data from the Dominy dataset, assisted with the pipeline and developed the plots.
- **Zain Waseem:** gathered data, assisted Lokesh with the pipeline, and helped write the report with Chloe and Lokesh.
