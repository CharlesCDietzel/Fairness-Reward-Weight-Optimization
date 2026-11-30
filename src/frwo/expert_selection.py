"""
Choosing EXPERT_MIN_CATEGORY_FREQ, the rare category merging of the
OptClfMDPPol expert's MDP (see `frwo.rl.rare_categories`), for each dataset:
`uv run frwo-select-expert`.

The expert is part of the benchmark every technique is scored against, so the
choice looks at no technique and at none of the data they are validated or
tested on. Instead, each candidate percentage's expert is scored against the
same expert with nothing merged, by the subdominance every technique is scored
by. In each trial, on its training split alone:

1. The training split is drawn exactly as the experiment's trial of the same
   index draws it (see `frwo.experiment_utils.bias_and_split_dataset()`).
2. The unmerged expert demonstrates on it. Its demonstrations are cross-fit,
   as always: each row's decision comes from an expert fit on the other fold.
   The subdominance groups are sampled from them, as an experiment samples
   them from its expert's.
3. Each candidate's expert demonstrates on the same rows, cross-fit on the
   same folds, and its decisions are scored against the unmerged expert's on
   those groups, exactly as a learned policy's are scored against the expert.
   The unmerged expert scores 1.0 against itself; a candidate under 1.0
   dominates it.

The metrics compare the decisions with the rows' true labels and groups, so a
candidate scores under 1.0 by deciding better than the unmerged expert on rows
the fold it was fit on didn't have, not by agreeing with it. A candidate is
recommended only if its mean sum_abs subdominance over the trials is
significantly under 1.0 (one-sided t-test, Holm-corrected across the
candidates); of those, the one with the lowest mean. Otherwise the
recommendation is 0: no merging.

With several OptClfMDPPol entries in EXPERT_ALGOS, each is scored against its
own unmerged self, and a trial's score is their mean, since the one setting
applies to all of them.

When it finishes, it writes configs/base.yaml.new: a copy of
configs/base.yaml with each dataset's recommended value set in its entry under
`datasets`, under a comment with the evidence for it. To keep the values,
review the file and replace configs/base.yaml with it.
"""

import argparse
import datetime
import logging
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from frwo.config import (
    BASE_CONFIG_PATH,
    OPT_CLF_MDP_POL,
    REPO_ROOT,
    build_experiment_plan,
    expert_settings,
    load_config,
    parse_assignment,
    resolve_config_arg,
    with_dataset_setting,
)
from frwo.experiment_utils import (
    _build_objective_sets,
    _derived_key,
    _generate_expert_demonstrations,
    _seeded_global_random_state,
    bias_and_split_dataset,
    compute_iteration_subdominance,
    generate_expert_algo_lookup,
    generate_subdominance_groups,
    load_experiment_dataset,
    trial_bias_type_list,
)
from frwo.rl.rare_categories import check_min_category_freq

KEY = "EXPERT_MIN_CATEGORY_FREQ"
DEFAULT_CANDIDATES = (1, 2, 4, 7, 12)

# What `frwo-select-expert` writes its recommendations to, for review.
BASE_OUTPUT_PATH = BASE_CONFIG_PATH.with_name(BASE_CONFIG_PATH.name + ".new")


def score_trial(exp_info, experts, X, y, feature_types, trial_i, candidates):
    """
    Score every candidate's expert against the unmerged expert on one trial's
    training split (see the module docstring).

    Parameters
    ----------
    exp_info : dict
        The experiment's `exp_info`, from `build_experiment_plan()`.
    experts : list<frwo.config.ExpertSpec>
        The OptClfMDPPol experts to score.
    X, y, feature_types
        The dataset, as `load_experiment_dataset()` returns it.
    trial_i : int
        The trial whose training split to use.
    candidates : list<float>
        The positive percentages to score.

    Returns
    -------
    scores : list<dict>
        One per expert and percentage, 0 (the unmerged expert itself)
        included: its sum_abs and max_abs subdominance against the unmerged
        expert, and its reward (the expert's reward weights times the feature
        expectations of its demonstrations).
    """
    bias_type_list = trial_bias_type_list(exp_info)
    _, (train_idxs, _, _) = bias_and_split_dataset(
        exp_info, X, y, feature_types, bias_type_list, trial_i
    )
    X_train, y_train = X.iloc[train_idxs], y.iloc[train_idxs]

    scores = []
    for expert in experts:
        expert_info = exp_info | expert_settings(expert, exp_info)
        feat_obj_set, perf_obj_set = _build_objective_sets(expert_info)
        expert_algo_lookup = generate_expert_algo_lookup(
            feature_types, expert_info, trial_i
        )
        weights = np.array(
            [
                expert_info["EXPERT_REWARD_WEIGHTS"][name]
                for name in expert_info["FEAT_EXP_OBJECTIVE_NAMES"]
            ]
        )

        def demonstrate(freq):
            return _generate_expert_demonstrations(
                expert_info | {KEY: freq},
                X_train,
                y_train,
                expert_algo_lookup,
                feat_obj_set,
                perf_obj_set,
            )

        reference = demonstrate(0)
        # The groups are drawn from a seed of their own, so that they are the
        # same whichever experts and candidates are scored.
        with _seeded_global_random_state(
            _derived_key(expert_info, "expert_selection", trial_i)
        ):
            groups = generate_subdominance_groups(expert_info, reference.demo)
        for freq in [0, *candidates]:
            demos = reference if freq == 0 else demonstrate(freq)
            max_abs, sum_abs, _, _ = compute_iteration_subdominance(
                expert_info, *groups, demos.demo
            )
            scores.append(
                {
                    "dataset": exp_info["DATASET"],
                    "expert": expert.name,
                    "trial": trial_i,
                    "freq": freq,
                    "sum_abs": float(sum_abs),
                    "max_abs": float(max_abs),
                    "reward": float(weights @ demos.mu[0]),
                }
            )
    return scores


def holm_adjust(pvalues):
    """Holm-adjusted p-values of `pvalues`, a dict, by the same keys."""
    order = sorted(pvalues, key=pvalues.get)
    m = len(order)
    adjusted, running_max = {}, 0.0
    for i, key in enumerate(order):
        running_max = max(running_max, min(1.0, (m - i) * pvalues[key]))
        adjusted[key] = running_max
    return adjusted


def _p_below_one(values):
    """One-sided p-value of the mean of `values` being under 1.0."""
    values = np.asarray(values, dtype=float)
    if np.ptp(values) == 0:
        # No spread to test with: certain either way.
        return 0.0 if values[0] < 1.0 else 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(stats.ttest_1samp(values, 1.0, alternative="less").pvalue)


def recommend(scores, alpha):
    """
    The recommended percentage of one dataset (see the module docstring).

    Parameters
    ----------
    scores : pandas.DataFrame
        The dataset's `score_trial()` scores, of every trial.
    alpha : float
        The significance level.

    Returns
    -------
    choice : float
        The recommended percentage, 0 if no candidate is significantly under
        1.0.
    table : pandas.DataFrame
        By percentage: the means (over experts, then trials) of sum_abs,
        max_abs and reward, sum_abs's standard deviation over the trials, and
        the Holm-adjusted p-value of sum_abs being under 1.0.
    """
    per_trial = scores.groupby(["freq", "trial"])[["sum_abs", "max_abs", "reward"]].mean()
    table = per_trial.groupby("freq").mean()
    table["sum_abs_sd"] = per_trial["sum_abs"].groupby("freq").std()
    candidates = [freq for freq in table.index if freq != 0]
    adjusted = holm_adjust(
        {freq: _p_below_one(per_trial.loc[freq, "sum_abs"]) for freq in candidates}
    )
    table["p_holm"] = pd.Series(adjusted, dtype=float)
    passed = [freq for freq in candidates if adjusted[freq] <= alpha]
    choice = min(passed, key=lambda freq: table.loc[freq, "sum_abs"]) if passed else 0
    return choice, table


def _format_freq(freq):
    return f"{freq:g}"


def _config_value(freq):
    """`freq` as the config writes it: an int if it is a whole number."""
    return int(freq) if float(freq).is_integer() else float(freq)


def _note(choice, table, n_trials):
    """The comment written above a dataset's recommended value."""
    head = f"frwo-select-expert {datetime.date.today().isoformat()} ({n_trials} trials):"
    if choice == 0:
        return f"{head} none significantly under 1.0"
    return (
        f"{head} sum_abs {table.loc[choice, 'sum_abs']:.3f},"
        f" Holm p {table.loc[choice, 'p_holm']:.2g}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            f"Recommend each dataset's {KEY}: the rare category merging of the"
            " OptClfMDPPol expert's MDP, chosen by scoring each candidate's"
            " expert against the unmerged expert, by subdominance, on the"
            " training split alone. Writes configs/base.yaml.new, a copy of"
            " configs/base.yaml with the recommended values set, for review."
        )
    )
    parser.add_argument(
        "--config",
        default="main",
        metavar="NAME_OR_PATH",
        help="The experiment config whose datasets and experts to use. Default: main.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one config value, as for `frwo`. Repeatable.",
    )
    parser.add_argument(
        "--dataset",
        dest="datasets",
        action="append",
        default=[],
        metavar="NAME",
        help="A dataset to choose for. Repeatable. Default: the config's SELECTED_DATASETS.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="How many trials' training splits to score on (at least 2). Default: 20.",
    )
    parser.add_argument(
        "--candidates",
        type=float,
        nargs="+",
        default=list(DEFAULT_CANDIDATES),
        metavar="PERCENT",
        help=(
            "The positive percentages to score, besides 0. Default:"
            f" {' '.join(_format_freq(c) for c in DEFAULT_CANDIDATES)}."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="The significance level of the Holm-corrected tests. Default: 0.05.",
    )
    parser.add_argument(
        "--out",
        metavar="CSV",
        help="Also write every trial's scores to this CSV file.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Log the experiment code's progress."
    )
    args = parser.parse_args(argv)
    if args.trials < 2:
        parser.error("--trials must be at least 2.")
    for freq in args.candidates:
        try:
            check_min_category_freq(freq)
        except ValueError as e:
            parser.error(str(e))
        if freq == 0:
            parser.error("--candidates are the positive percentages; 0 is always scored.")
    args.candidates = sorted(set(args.candidates))
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1.")
    return args


def select_main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    config = load_config(resolve_config_arg(args.config), tuned=False)
    plan = build_experiment_plan(
        config, overrides=dict(parse_assignment(text) for text in args.overrides)
    )
    experts = [expert for expert in plan.experts if expert.algo == OPT_CLF_MDP_POL]
    if not experts:
        sys.exit(
            f"{plan.config_name}: EXPERT_ALGOS has no {OPT_CLF_MDP_POL} expert, so"
            f" {KEY} changes nothing."
        )
    datasets = args.datasets or list(plan.selected_datasets)
    by_dataset = {exp_info["DATASET"]: exp_info for exp_info in plan.experiments}
    unknown = [dataset for dataset in datasets if dataset not in by_dataset]
    if unknown:
        sys.exit(f"{plan.config_name}: no dataset {unknown}. Available: {sorted(by_dataset)}.")

    all_scores, results = [], {}
    for dataset in datasets:
        exp_info = by_dataset[dataset]
        if exp_info[KEY]:
            print(
                f"{dataset}: note that the config sets {KEY}: {exp_info[KEY]}; the"
                " candidates are scored against the unmerged expert regardless.",
                file=sys.stderr,
            )
        X, y, feature_types = load_experiment_dataset(exp_info)
        start = time.monotonic()
        scores = []
        for trial_i in range(args.trials):
            scores += score_trial(
                exp_info, experts, X, y, feature_types, trial_i, args.candidates
            )
            print(
                f"{dataset}: trial {trial_i + 1}/{args.trials}"
                f" ({time.monotonic() - start:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
        scores = pd.DataFrame(scores)
        all_scores.append(scores)
        choice, table = recommend(scores, args.alpha)
        results[dataset] = (choice, _note(choice, table, args.trials))

        print(
            f"\n{dataset}: {args.trials} trials' training splits;"
            f" {', '.join(expert.name for expert in experts)} scored against the"
            " unmerged expert (0)"
        )
        shown = table.rename_axis(f"{KEY} (%)").rename(index=_format_freq)
        print(
            shown[["sum_abs", "sum_abs_sd", "p_holm", "max_abs", "reward"]].to_string(
                float_format=lambda x: f"{x:.4f}", na_rep=""
            )
        )
        print(f"recommended {KEY}: {_format_freq(choice)}", flush=True)

    if args.out:
        pd.concat(all_scores, ignore_index=True).to_csv(args.out, index=False)

    text = BASE_CONFIG_PATH.read_text()
    for dataset, (choice, note) in results.items():
        text = with_dataset_setting(text, dataset, KEY, _config_value(choice), note)
    BASE_OUTPUT_PATH.write_text(text)
    print(
        f"\nWrote {BASE_OUTPUT_PATH.relative_to(REPO_ROOT)}:"
        f" {BASE_CONFIG_PATH.relative_to(REPO_ROOT)} with each dataset's {KEY}"
        " set to its recommended value:"
    )
    for dataset, (choice, _) in results.items():
        current = by_dataset[dataset][KEY]
        change = "unchanged" if choice == current else f"now {_format_freq(current)}"
        print(f"  {dataset}: {_format_freq(choice)} ({change})")
    print(
        f"To keep them, review it and replace {BASE_CONFIG_PATH.relative_to(REPO_ROOT)}"
        " with it. Changing a dataset's value changes its demonstrations, so every"
        " technique has to be tuned on it again."
    )


if __name__ == "__main__":
    select_main()
