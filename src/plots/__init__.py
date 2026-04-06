"""Visualisation scripts for benchmark results.

This sub-package generates publication-ready plots that visualise model
performance across the extrapolation axes defined by the benchmark.

Modules
-------
``plot_length``
    Accuracy vs. input length (token count).  Tests whether models
    generalise to longer sequences than seen during training — the
    primary extrapolation axis for hierarchical models, which should
    maintain accuracy as length grows (since their per-segment workload
    stays constant) while flat models may degrade.

``plot_noise``
    Accuracy vs. distractor / noise ratio.  Tests robustness to
    increasing irrelevant information.  Hierarchical models that
    successfully learn to filter distractors at the local level should
    show flatter degradation curves.

``plot_depth``
    Accuracy vs. structural depth / complexity (tree depth, number of
    carry-propagation steps, circuit depth).  Positive-case tasks with
    deeper compositional structure should increasingly favour
    hierarchical models.

``plot_sample_efficiency``
    Test accuracy vs. training set size (log scale).  Measures how
    quickly each model converges.  The hierarchical inductive bias should
    provide a stronger learning signal per example, resulting in steeper
    sample-efficiency curves on positive-case tasks.

All plotting functions accept a ``results`` dict (model name -> split
name -> metrics dict) and produce PNG files with consistent styling.
"""
