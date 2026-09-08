dataset.mat evaluation summary
================================
File: NeuroWeave/dataset.mat
Source: Cui et al. SADT driver drowsiness (Figshare)
Shape: EEGsample (2022, 30, 384) @ 128 Hz, 3 s windows
Labels: substate 0=alert, 1=drowsy (balanced 1011/1011), 11 subjects

Adaptation for NeuroWeave BiLSTM:
- Selected 10 channels (Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2)
- Resampled to 256 Hz, used first 2 s (512 samples)
- Entropy + blink features (same pipeline as project)
- Binary map: Alert->alert; EarlyFatigue|SevereFatigue->drowsy

------------------------------------------------------------
1) EXISTING MODEL (lstm_retrained.pt, trained on synthetic session)
   Binary accuracy: 50.0%  (chance)
   Behavior: predicted EarlyFatigue on 1964/2022 epochs
   -> does NOT transfer to this real dataset without retraining

2) RETRAINED BiLSTM on dataset.mat features
   Random 80/20 split:     accuracy 66.9%  macro-F1 0.669
   Held-out subjects 10+11: accuracy ~59–60%
   Classical RF/SVM on same features: ~63–66% (same ceiling)

------------------------------------------------------------
Why not >80%?
- Feature separation on this set is weak (entropy only mildly lower in drowsy)
- Blink detector rarely fires on this preprocessed signal (peak threshold)
- Event samples are not continuous streams, so LSTM temporal context is limited
- Published >80% results on this set typically use CNN/raw-EEG models (e.g. Cui CompactCNN), not this entropy+blink feature set

Artifacts:
- paper/eval_outputs/dataset_mat/summary.txt          (zero-shot)
- paper/eval_outputs/dataset_mat/retrained_summary.txt
- fatigue-detection/data/features/dataset_mat_features.npy
- fatigue-detection/packages/model/artifacts/lstm_dataset_mat.pt
