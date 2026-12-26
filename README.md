# From Detection to Estimation: Continuous Fall Risk for Assistive Robotics

**Martin Vogel** and **Tomohiro Shibata**, Kyushu Institute of Technology. Published in the *Proceedings of the 2nd International Conference on Robotics, Engineering, Science and Technology* (RESTCON 2026), Fukuoka, Japan, pp. 104–112.

**Fall detection asks "is this a fall?" and answers once, after the event. A robot that assists a person needs something else: how unstable are they now?** This work replaces the yes/no label by a continuous risk signal `r(t)` between 0 and 1, estimated from 2D body pose, and compares three kinds of temporal model to produce it.

<p align="center"><img src="figures/fall_example.gif" width="420" alt="A fall seen as a skeleton, with the risk signal rising until the alarm"></p>

## How it works

```
video ─► YOLO26 pose ─► graph network ─► [position, velocity] ─► temporal model ─► r(t) ─► decision layer ─► alarm
         13 joints       one frame         256 values             Mamba, LSTM            smoothing,
                                                                  or Transformer         two thresholds
```

- **The target is graded**: 0 while the person is stable, 1 once they have fallen, a straight ramp in between. The ramp is a simple substitute, not a biomechanical truth.
- **Only the temporal model changes** between runs: Mamba (2.40 M parameters), LSTM (2.49 M) and a causal Transformer (2.46 M). Everything else is identical.
- **The decision layer** smooths the signal and uses two thresholds (0.65 to switch on, 0.35 to switch off), so that the alarm does not flicker.

## Results

OmniFall-Staged annotations, cross-subject split, 930 training and 223 test videos, 5 seeds, one-second windows, raw signal.

| | Falls detected | Videos with a false alarm | Lead before the "fallen" label |
|---|---|---|---|
| **Mamba** | 95.6 % | 12.4 % | **740 ms** |
| LSTM | 94.3 % | 14.2 % | 680 ms |
| Transformer | 93.7 % | 15.4 % | 667 ms |

1. **All three detect about the same falls.** On the same videos, Mamba and the Transformer do not differ significantly (McNemar, p = 0.458).
2. **Mamba raises the alarm earlier** than the LSTM (p = 0.007) and the Transformer (p = 0.022).
3. **The decision layer halves the switching of the alarm** (3.31 to 1.57 changes per video for Mamba), at the cost of 143 ms of lead.

![Detection against false alarms for the three models](figures/fig2_operating_point.png)

## Read this before using the numbers

**Two people are in both training and test.** We later found that the split files used here place subjects 15 and 16 of UP-Fall on both sides: 66 of the 223 test videos. Without these videos, the same models give:

| | Falls detected | Videos with a false alarm | Lead before the "fallen" label |
|---|---|---|---|
| **Mamba** | 94.1 % | 15.6 % | **830 ms** |
| LSTM | 92.3 % | 17.3 % | 723 ms |
| Transformer | 91.5 % | 16.4 % | 767 ms |

Detection is 1.5 to 2 points lower and false alarms 1 to 3 points higher. Mamba still gives the earliest alarm; the difference remains significant against the LSTM (p = 0.005) but no longer against the Transformer (p = 0.059). The models were not retrained.

**The lead is not the time left before the impact.** It is measured to the annotated "fallen" label, which, on UP-Fall, starts about 0.9 s *after* the physical impact. The time left before the impact is the subject of the follow-up paper.

**Speed.** The speed comparison of the paper needs to be done again and is not reported here.

**Other limits.** The falls are simulated by healthy people and filmed from a single view, UP-Fall makes up most of the test set (69 % of the windows), and nothing was tested in closed loop with a robot.

## Using the code

Python 3.10 and an NVIDIA GPU (`mamba-ssm` needs CUDA to build). Comments are partly in French.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Pose, for each dataset (videos obtained from their authors; settings in configs/datasets.yaml)
python preprocessing/extract_keypoints.py    --dataset Le2i
python preprocessing/clean_keypoints.py      --dataset Le2i
python preprocessing/normalize_keypoints.py  --dataset Le2i
python preprocessing/resample_to_30fps.py    --dataset Le2i

# 2. Windows, from the OmniFall annotations
python preprocessing/make_windows.py

# 3. Training (mamba, lstm or transformer; seeds of the paper: 1, 7, 42, 123, 2024)
python training/train.py --model mamba --seed 42

# 4. Evaluation
python evaluation/evaluate.py --checkpoint results/checkpoints/mamba_seed42_best.pth --model mamba --strategy 2
```

`results/` contains the summary tables behind the numbers above; `clean_eval.csv` gives them with and without the two shared subjects. Datasets and trained weights are not included. Since the paper, the LSTM and the Transformer encode all the frames of a window in a single call at inference, as Mamba did; their outputs are unchanged.

## Follow-up

*Forecasting Time-to-Impact from Fall-Risk Models for Assistive Robotics* (ICAROB 2027) measures the impact with a belt sensor and asks how much time is left: [code](https://github.com/martinvgl/time-to-impact). It uses the same model.

## Citation

```bibtex
@inproceedings{vogel2026restcon,
  author    = {Vogel, Martin and Shibata, Tomohiro},
  title     = {From Detection to Estimation: Continuous Fall Risk for Assistive Robotics},
  booktitle = {Proc. 2nd Int. Conf. Robotics, Engineering, Science and Technology (RESTCON2026)},
  address   = {Fukuoka, Japan},
  pages     = {104--112},
  year      = {2026}
}
```

## Main references

- D. Schneider et al., *OmniFall: A Unified Multi-Domain Dataset for Robust Fall Detection*, arXiv:2505.19889
- A. Gu and T. Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv:2312.00752
- L. Shi et al., *Skeleton-Based Action Recognition with Directed Graph Neural Networks*, CVPR 2019

## About

Martin Vogel, Shibata Laboratory, Kyushu Institute of Technology, and Polytech Nancy. Contact: vogel.martin-romain7334@mail.kyutech.jp

Released under the [MIT License](LICENSE).
