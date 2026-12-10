# Teacher guide

## The idea

Students have no practical experience of medical images, PyTorch, Git or web apps. The course makes them do
one small project from start to finish, slowly, so that the basics stay. It follows last year's notebook and
web app step by step, moved from chest X-rays to CT.

- Little material, on purpose. Everything a student must do is written as numbered instructions, with the
  expected result after each step ("You should see").
- **The guaranteed result is the lung model**: every student must reach the end of the project (notebook 03,
  STEP 13) with a trained U-Net. While they work we walk around and help who is behind.
- **Who is ahead does not wait.** After the project they go on to notebook 04, lung nodules: the same code on
  a harder problem. Lungs are easy and leave little to improve; with nodules the choices change the result,
  so the experiments are there (baseline, noise between two runs, loss, augmentation, and a list of others).
- The theory is in one PDF, `theory/theory.pdf`, in the order of the course. Each section says in which
  notebook it is used; the notebooks contain only the minimum explanation.

## Material

| File | What it is | Size |
|---|---|---|
| `SETUP.md` | accounts, Kaggle, laptop: three parts with checks | 2 pages |
| `00_environment_check.ipynb` | libraries, GPU, dataset: prints OK or what to fix | 5 minutes |
| `01_medical_images.ipynb` | lesson: CT, HU, windowing, masks, DICOM, NIfTI, 3D. 4 exercises | 60-75 min |
| `02_monai_transforms.ipynb` | lesson: dataset, MONAI transforms one by one, augmentation. 3 exercises | 60-75 min |
| `03_project_lung_segmentation.ipynb` | the project, 13 steps | days 2 to 4 |
| `04_nodule_segmentation.ipynb` | advanced, for who has finished the project: nodule patches, baseline, experiments. 10 steps | 3 hours or more |
| `05_optional_3d_segmentation.ipynb` | optional: the same pipeline in 3D, 8 steps | 2 hours |
| `theory/theory.pdf` | handbook for the students, 28 pages (source `theory.tex`, bibliography `references.bib`, figures from `make_figures.py`) | |
| `webapp/` | day 5: guide (`README.md`), `app.py` to complete in 6 steps, Dockerfile, 3 sample slices | day 5 |
| `solutions/` | the same notebooks completed, with the answers to the "Check yourself" questions; `app.py` completed | |
| `teachers/` | this guide, `find_the_bugs.md`, the script that builds the dataset | |
| `seminars/` | the list of the slide decks (one per seminar) with their links, and the outline of each | |
| `extra_multimodal/` | separate optional module on multimodal fusion: notebook (10 steps), solution, handbook with a chapter on embeddings and a bibliography | 2 hours |

Give the students everything except `solutions/`, `teachers/`, `seminars/` and `extra_multimodal/solutions/`.

## Schedule (24 hours)

| Day | Hours | Opening | Hands-on |
|---|---|---|---|
| 1 | 5 | Course presentation (15 min), seminar 1: deep learning in medicine (30 min), seminar 2: medical images and their files (40 min) | Setup part B and notebook 00 (30 min). Notebook 01. Notebook 02. |
| 2 | 5 | Seminar 45 min: segmentation, U-Net, Dice | Project STEP 1 to 7 |
| 3 | 5 | Seminar 45 min: how a network learns, curves, overfitting; then a preview of day 4 (test set, looking at failures, nodules and experiments) | Project STEP 8 to 11. Everybody downloads `lung_segmenter.pth`. Fast students: STEP 12 and 13, then notebook 04. |
| 4 | 5 | No seminar | Project STEP 12 and 13 for who still has them, with our help. Everybody else: notebook 04. At the end of the day, if there is time: parts 1-3 of the web app guide (laptop, venv, first run), for a lighter day 5. |
| 5 | 4 | Short seminar: MLOps, Docker, the last part of the project | Web app guide parts 1 to 7 |

Rough time per step of the project, for a class with no experience:

| Steps | Content | Time |
|---|---|---|
| 1 - 3 | files, look at the data, split | 45 min |
| 4 | transforms | 45 min |
| 5 | Dataset and DataLoader | 45 min |
| 6 - 7 | model, loss, optimizer, metric | 60 min |
| 8 | one training step by hand | 30 min |
| 9 | training loop (plus the training itself) | 75 min |
| 10 - 11 | curves, predictions, download | 45 min |
| 12 | test set and worst cases | 60 min |
| 13 | function for a new image | 45 min |

That is about 7.5 hours of the 13.5 available on days 2 to 4. A student at this pace finishes the project in
the first half of day 4 and has two or three hours for the nodules; a fast one reaches them on day 3; a slow
one uses all of day 4 for the lungs, and that is fine. These times are estimates: nobody has taught this
version yet.

Notebook 04, for reference: STEP 1 to 4 (data) 40 min, STEP 5 to 7 (baseline and its mistakes) 40 min,
STEP 8 (noise) 15 min, STEP 9 (two guided experiments, then free ones) from one hour up, STEP 10 (test) 15 min.

## Before the course

1. **Put the dataset on Kaggle** (one-page guide in Italian: `teachers/guida_kaggle_dataset.pdf`). The ready zip is `luna16-lung-slices.zip` (390 MB; 888 patients, 1184
   nodules, 28 low-resolution scans): upload it as a Kaggle dataset named `luna16-lung-slices`
   (`teachers/data_prep/README.md`). How it
   was built from LUNA16, and why, is in `teachers/data_prep/DATASET.md`; `build_dataset.sh` rebuilds it.
2. **Run the solution notebooks on Kaggle with the GPU and the full dataset.** Write down: the time of one
   epoch, the validation Dice after 20 epochs, the mean test Dice. Then check the three sentences in
   notebook 03 that state expected values ("around 0.5 - 0.6" in STEP 7, "between 0.98 and 0.99" in STEP 9, "about 0.97 - 0.98"
   in STEP 12): they come from a run on CPU and should hold, correct them if needed. Do the same for notebook 04: note the baseline Dice, the noise between the two
   seeds and the effect of the two guided experiments, so that you know what to expect when students show you
   their numbers. See "What was tested" below.
3. **Spare model**: `teachers/lung_segmenter.pth` is ready for students who arrive on day 5 without one.
   Replace it with yours if you prefer.
4. **The path of the dataset**: Kaggle mounts an attached dataset under `/kaggle/input/datasets/<owner>/` (seen
   in November 2026). The notebooks do not depend on it: they look under `/kaggle/input` for a folder named
   `luna16-lung-slices`. What matters is that the dataset keeps exactly this name.
5. **Check the names of buttons and menus** in `SETUP.md` and `webapp/README.md` against the current Kaggle,
   VS Code and Streamlit Cloud screens. They were written from the documentation, not from the screens.
6. **Publish the reference app once** (`solutions/app.py` renamed `app.py`, with your model) on Streamlit
   Community Cloud. The installation of `requirements.txt` was tested as Community Cloud does it (uv, Python
   3.12), the real publication was not.
7. **Docker in class.** The image builds and runs (tested on 9 December 2026). Docker Hub limits anonymous
   downloads to 100 every 6 hours per internet address, and the whole classroom shares one: ask the students
   who use Docker to sign in to Docker Desktop with a free account, or keep Docker as your demonstration.
8. **Ask who has a Mac with an Intel processor.** Recent PyTorch versions have no installer for it:
   those students work in pairs on day 5.
9. Remind the students: Kaggle phone verification before day 1, setup part C before day 5.

## Things students get wrong

Day 1
- Forgetting `.T` when plotting (the image appears rotated).
- DICOM pixels are not Hounsfield units before slope and intercept.
- `"bilinear"` for the mask: values like 0.5 appear. Check 02, section 8.

Days 2 - 4
- The dataset is not attached, or the GPU is off: STEP 0 prints `cpu`.
- STEP 4: a transform missing or in the wrong order. The check cell under the step shows it: label values
  must be `[0. 1.]`.
- STEP 6: images not moved to the GPU (`Expected all tensors to be on the same device`).
- STEP 8 and 9: one of the five lines missing. Without `zero_grad` the loss behaves strangely; without
  `backward` or `step` it does not change.
- STEP 9: running the training cell twice continues the training of the same model. To start again, run from
  STEP 6.
- STEP 11: closing Kaggle without downloading the model.
- STEP 12: the worst test case is sometimes a patient whose reference mask is wrong (in subset 0, `case_0011`:
  the air around the body is labelled as lung). The model is right. Use it: this is the moment to explain
  that the masks are automatic and what that means for the numbers.

Day 5
- `uv` not recognised right after installing it: the terminal (or VS Code) must be closed and opened again.
- `streamlit run app.py` without `uv run` in front: `streamlit` is not found.
- `uv run` launched outside the folder `lung-app`: `Failed to spawn: streamlit`.
- The network in `app.py` different from the one trained: error when loading the weights.
- `.venv` pushed to GitHub: only if they removed `.gitignore`.

Notebook 04
- Comparing two runs that differ in more than one thing.
- Calling a difference smaller than the noise (STEP 8) an improvement.
- Forgetting to create a new model before an experiment: the training continues from the previous one.
- Reading the nodule Dice as if the masks were a perfect truth: radiologists disagree on borders (see below).

## For who is ahead, in order

1. Inside the steps of the project: one-line "Extra" suggestions.
2. **Notebook 04, lung nodules**: the main path after the project.
3. At the end of notebook 03, three short challenges on the lungs: threshold baseline, right and left lung,
   find the bugs (`teachers/find_the_bugs.md`).
4. Notebook 05, 3D.
5. Day 5: Dice with the reference mask, sliders, download button, choice among several models.
6. Only for who has finished notebooks 03 and 04 and wants one more topic: `extra_multimodal/`, images and clinical data together. It is outside
   the path of the course on purpose: its clinical data are invented and it runs on CPU.

## About the nodule data

The nodule masks of notebook 04 are the outlines drawn by the radiologists of LIDC-IDRI (up to four for each
nodule, combined into one mask; how they were combined is not documented). Each mask is cut from the slice
through the annotated centre of the nodule, in a 64 x 64 patch where the nodule is shifted at random from the
centre. A few patches (55 of 1184) contain a second nodule: it is in the mask too.

Radiologists do not agree exactly on the border of a nodule. The notebook says so to the students: the mask
is a good reference, not a perfect truth, and the agreement between experts is the real ceiling for a model.

Every patch contains a nodule. Patches without nodules, and detection in a whole scan, are only mentioned in
the questions at the end.

## What was tested

Everything was run on a computer without GPU, on the full dataset (888 patients, 1184 nodules).

| | Result |
|---|---|
| Notebooks 00, 01, 02 (solutions) | run without errors |
| Notebook 03 (solution) | 16 minutes on CPU (about 40 seconds per epoch). Validation Dice 0.93 after the first epoch, 0.989 at the best epoch. Test: mean Dice 0.978 on 134 patients, lowest 0.17 |
| Notebook 03, worst test cases | the three lowest are all errors of the reference mask (air around the body labelled as lung, or one lung missing): the model is right. This is the discussion of STEP 12 |
| Notebook 04 (solution) | 34 minutes on CPU for six trainings (masks of the radiologists). Baseline validation Dice 0.833, second seed 0.827 (noise 0.006), DiceCE loss 0.821, augmentation 0.866, final test Dice 0.852 on 178 nodules |
| Notebook 05 (solution) | run on a smaller sample only (6 training scans: validation Dice 0.94 after 30 epochs) |
| Web app | the completed app runs with the trained model: upload, three pictures, area, Dice. The student `app.py` runs as it is, with nothing filled in |
| Web app, end to end (9 December 2026) | notebook 03 run on the Kaggle dataset, model downloaded and loaded in the app (saved with a newer PyTorch than the app's: no problem). `case_0010` gives 361 cm² and Dice 0.996 with the spare model. Installation with uv and Python 3.12 as in the guide, a few seconds with the packages already downloaded |
| Docker | `docker build` and `docker run` of the finished app: the container answers on port 8501 and segments correctly. Image about 2 GB |
| Community Cloud installation | `requirements.txt` installed with uv and Python 3.12, as Community Cloud does. The app uses about 265 MB of memory |
| Handbook | compiles with pdflatex, 28 pages; figures made from the full dataset and the spare model |
| Student notebooks | every cell is valid Python. They were not completed by hand as a student would |

`teachers/lung_segmenter.pth` is the model of the run above: the spare for students without a model on day 5.

The extra module (`extra_multimodal/`): solution notebook run on CPU in about one minute, AUCs as in its README; student version checked for syntax only.

Not tested: a GPU, Kaggle itself, the real publication on Streamlit Community Cloud, the GitHub steps.

**About the nodule experiments.** The gains are small: the best of the guided experiments improves the
baseline by 0.03. They are readable because the noise between two runs is about 0.01, but do not promise
large improvements.

## Changing the material

The notebooks are plain `.ipynb` files: edit them directly. When you change an exercise, change the same cell
in `solutions/`.
