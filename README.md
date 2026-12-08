# Same-window feature construction and study-adherence prediction (OULAD)

Reproduces all results in Obiekwe & Oliha, "Same-window features inflate study-adherence prediction: Evidence from learning-platform logs".

1. Obtain OULAD (Kuzilek et al., 2017, https://doi.org/10.1038/sdata.2017.171) and save each table as a pandas pickle in `data/`
   (`student_vle.pkl`, `student.pkl`, `student_registration.pkl`, `assessment.pkl`, `student_assessment.pkl`, `vle.pkl`).
   One route: the dataset authors' R package `oulad` (github.com/jakubkuzilek/oulad) read with `pyreadr`.
2. `python build.py`      - builds the learner-week dataset (same-week and previous-weeks features)
3. `python experiment.py` - three evaluation designs x two feature regimes x models 
4. `python extra.py`      - ablations, week strata, activity AUC, bootstrap CI
5. `python figs.py`       - figures
Requires: pandas, numpy, scikit-learn (tested 1.9.1), matplotlib.
