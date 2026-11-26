# Figures

`make_fig_accumulation.py` draws the 27B relative-L2 curve around a window of sparse steps from the accumulation run outputs; `make_figs.py` draws the error-curve, speed-quality and hybrid-versus-Transformer figures from the small-model and quality outputs. Both read run outputs under `$PINPOINT_ROOT` (see `experiments/accumulation` and `experiments/small_models`) and write PDFs into the parent folder (`experiments/`). They need `matplotlib`.
