# ISHARA

Feedback-efficient adaptation of small language models to Roman Urdu pragmatics.

This repository holds the benchmark, the adaptation code, the scored outputs and the analysis for the ISHARA study. The adapted model is MiniCPM5-2B at a pinned revision. The teacher is Qwen2.5-7B-Instruct. All runs used one NVIDIA T4 on Colab or Kaggle.

## Results

Held-out score out of 8, seed 0, 64 prompts per condition. Each answer was scored by two independent coders under `rubric_v2.md`. Dimension scores that differed by one point were averaged, and the 364 dimension scores that differed by two points were resolved in a blind adjudication pass.

| Condition | Mean | English | Roman Urdu | Gap |
|---|---|---|---|---|
| A0, base model | 3.85 | 5.63 | 2.08 | 3.55 |
| Handcrafted prompt | 4.06 | 5.36 | 2.77 | 2.59 |
| Translate-En | 4.34 | 5.58 | 3.09 | 2.48 |
| A1@10, similarity ICL | 5.22 | 6.52 | 3.92 | 2.59 |
| Random ICL | 5.73 | 6.98 | 4.48 | 2.50 |
| A3@96, LoRA on human thumbs up | 5.51 | 6.84 | 4.17 | 2.67 |
| A4@25, LoRA on teacher answers | 5.82 | 7.16 | 4.48 | 2.67 |
| A4@31, LoRA on teacher answers | 5.13 | 7.14 | 3.11 | 4.03 |
| Qwen2.5-7B teacher | 7.23 | 7.59 | 6.86 | 0.73 |

A4@25 scored 1.97 [1.18, 2.77] above A0 and 1.41 [0.81, 2.04] below the teacher. The handcrafted prompt and Translate-En did not differ clearly from A0. Before adjudication the coders agreed weakly on single answers (quadratic weighted kappa 0.32 on the total) and closely on the ranking of conditions (Spearman 0.92 over the nine condition means). Seeds 1 and 2 were run for A0, A1@10 and A4@25 and scored by the first coder only.

## Scores

`results/scores` holds every scored sheet. Item ids are hashed, and each `*_key.csv` maps an id to its condition, prompt, language and context.

| File | Contents |
|---|---|
| `main_key.csv`, `main_coder1.csv`, `main_coder2.csv` | A0, A1@10, A3@96, A4@25 and A4@31, seed 0, 320 answers |
| `baselines_key.csv`, `baselines_coder1.csv`, `baselines_coder2.csv` | handcrafted prompt, Translate-En, random ICL and the teacher, seed 0, 256 answers |
| `seeds12_key.csv`, `seeds12_coder1.csv` | A0, A1@10 and A4@25, seeds 1 and 2, 384 answers |
| `calibration_scored.csv` | the 20 pool answers used to write rubric v2 |
| `adjudicated_*.csv` | for each dimension, the scores where the coders differed by two points (95, 69, 138 and 62), with the adjudicated score |

`python scripts/coder_analysis.py` joins the sheets to the keys and prints the agreement between the coders, the number of two-point disagreements per dimension, each coder's condition means and the final adjudicated scores reported above.

## Rubrics

`rubric.md` is the first rubric, frozen in `rubric.lock.json` before any adapted run. It was used for the feedback labels and the earlier budget sweep. `rubric_v2.md` adds one deciding rule per score level, written after a 20-item calibration round, and was used for all held-out scores above.

## Setup

Colab or Kaggle with a T4 GPU. Clone the repository into your Drive, open `notebooks/ishara_colab.ipynb` and run the cells in order. On Kaggle, use `/kaggle/working/ishara` as the project folder. Before the first run, check `configs/default.yaml`. `model.hf_id` holds the MiniCPM5-2B repository id and pinned revision, and `judge.hf_id` and `judge.revision` are only needed for A2.

## Prompt file

`data/prompts.csv` has one row per prompt.

| Column | Values |
|---|---|
| prompt_id | unique id |
| scenario_id | shared by the four prompts of a scenario |
| language | english or roman_urdu |
| context | explicit or implicit |
| prompt | the text sent to the model |

There are 40 scenarios and 160 prompts. `python -m ishara check` enforces one prompt per cell for every scenario and flags any English prompt that contains a word from the Roman Urdu list in `ishara/lexicon.py`. `data/split.json` holds the frozen split: 24 pool scenarios (96 prompts) and 16 held-out scenarios (64 prompts). Every later command checks that the prompt file has not changed since the split.

## Commands

Run any command as `python -m ishara <command>`.

| Step | Command | Output |
|---|---|---|
| 1 | `check`, `split`, `freeze-rubric` | `data/split.json`, `rubric.lock.json` |
| 2 | `a0 --split heldout`, `a0 --split pool --seeds 0`, `label-sheet` | baseline outputs and the sheet for thumbs labels |
| 3 | `a1`, `a2` | gradient-free arms |
| 4 | `teacher-inputs`, then `a3`, `a4` | LoRA arms |
| 5 | `plan`, `sheets`, `kappa`, `analyze` | blind scoring sheets and results |

## Arms

| Arm | Budget unit | What it does |
|---|---|---|
| A0 | none | base model |
| A1 | labelled signals | up to 3 thumbs-up examples per held-out prompt, chosen by character n-gram similarity |
| A2 | oracle calls | evolutionary search over subsets of `configs/prompt_fragments.txt` with a Qwen2.5-7B judge |
| A3 | labelled signals | LoRA on the thumbs-up outputs in the budget |
| A4 | synthetic examples | LoRA on teacher outputs, same hyperparameters as A3 |

A thumbs up is a total of 6 or more with no dimension at 0. Thirty-one of the 96 pool answers got a thumbs up. LoRA uses rank 8, alpha 16, all linear layers, 3 epochs and learning rate 2e-4, with loss on answer tokens only. Generation uses temperature 0.7, top_p 0.9, thinking mode off and at most 512 new tokens.

The four comparison conditions use no new feedback. The handcrafted prompt adds a system prompt with politeness and indirectness rules. Translate-En translates the Roman Urdu situation line into English before the model answers. Random ICL places three thumbs-up pairs drawn at random from all 31 positives. The teacher condition runs Qwen2.5-7B-Instruct zero-shot on the held-out prompts.

## Tests

`python -m pytest tests -q` runs the full pipeline with a stand-in model, and runs the real transformers and peft code on CPU with a tiny random model. Tested with transformers 5.17.0 and peft 0.21.0.

## Licence

MIT.
