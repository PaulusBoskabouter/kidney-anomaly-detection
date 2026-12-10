import sys, optuna
import pandas as pd

from sklearn.metrics import roc_auc_score
from pathlib import Path
from optuna.trial import TrialState
from classifiers.dataloader import SlideLoader, get_split
from classifiers.models.svm import SVMClassifier


def make_objective(files, labels, agg):
    # Load the tuning subsets once per aggregation, not once per trial
    train = SVMClassifier.to_arrays(SlideLoader(files['tune_train'], labels['tune_train'], agg))
    val = SVMClassifier.to_arrays(SlideLoader(files['tune_val'], labels['tune_val'], agg))

    def objective(trial):
        kernel = trial.suggest_categorical("kernel", ["linear", "rbf"])
        p = dict(kernel=kernel, C=trial.suggest_float("C", 1e-3, 1e3, log=True))
        if kernel == "rbf":
            p["gamma"] = trial.suggest_float("gamma", 1e-6, 1e-1, log=True)
        clf = SVMClassifier(f"trial_{trial.number}", Path("models") / "svm_optuna", **p)
        auroc = clf.train_model(train, val, save=False)
        trial.set_user_attr("n_support", clf.history["n_support"])
        trial.set_user_attr("fit_seconds", clf.history["fit_seconds"])
        trial.set_user_attr("train_auroc", clf.history["train"]["auroc"])
        trial.set_user_attr("hit_max_iter", clf.history["hit_max_iter"])
        return auroc
    return objective


if __name__ == "__main__":
    MODELS = ['h-optimus-1', 'conchv15', 'gigapath', 'virchow2', 'dinov2-large']
    N_TRIALS = 2

    try:
        model = sys.argv[1]
        emb_dir = Path(sys.argv[2])
    except Exception as e:
        print(e)
        print("Script should be called as: `uv run svm_classifier.py <model name>, <embedding file directory>`")
        print(f"Where model_name should be one of: {list(MODELS)}")
        print("And <embedding file directory should point to /dir/to/.../embeddings/")
        print("The underlying expected file structure under embeddings/ is  <model name>/tile_embeddings/*.pt")
        print("Example: `uv run svm_classifier.py conchv15, output/embeddings`")
        quit()
    assert model in MODELS, f"{model} doesn't exist, try one of {list(MODELS)}."

    final_dir = Path('output')/ 'models' / "svm" / model
    final_dir.mkdir(parents=True, exist_ok=True)
    db_path = final_dir / 'optuna'
    db_path.mkdir(parents=True, exist_ok=True)


    files, labels = get_split(model, emb_dir)
    studies = {}
    for agg in ["max", "min", "std", "mean"]:
        study = optuna.create_study(
            study_name=f"svm_{model}_{agg}",
            storage=f"sqlite:///{(db_path / 'optuna.db').resolve()}",
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=0),
        )
        study.sampler = optuna.samplers.TPESampler(seed=len(study.trials))  # no repeated configs on resume

        done = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)))
        remaining = N_TRIALS - done
        print(f"{model}/{agg}: {done} finished, {max(remaining, 0)} to go")
        if remaining > 0:
            study.optimize(make_objective(files, labels, agg), n_trials=remaining)
        studies[agg] = study

    summary = pd.DataFrame({a: {"best_val_auroc": s.best_value, **s.best_params} for a, s in studies.items()}).T
    print(summary.sort_values("best_val_auroc", ascending=False))
    for a, s in studies.items():
        s.trials_dataframe().to_csv(db_path /  f"results_{model}_{a}.csv")


    # Final models: best params, trained on the full train split, scored on val
    rows, curves = [], {}

    for agg, study in studies.items():
        p = study.best_params
        train_set = SlideLoader(files['train'], labels['train'], agg)
        val_arrays = SVMClassifier.to_arrays(SlideLoader(files['val'], labels['val'], agg))  # load once

        svm = SVMClassifier(f"{model}_{agg}", final_dir / agg, **p)
        svm.train_model(train_set, val_arrays)          # also stores val metrics in history.json
        scores, y = svm.predict_dataset(val_arrays)     # (decision scores, labels)


        auroc = roc_auc_score(y, scores)
        curves[agg] = dict(y=y, scores=scores, auroc=auroc)

        # raw per-slide scores: lets you bootstrap CIs or compute AUPRC later without retraining
        pd.DataFrame({"y_true": y, "score": scores}).to_csv(final_dir / agg / "val_scores.csv", index=False)

        rows.append({"model": model, "agg": agg, "val_auroc": auroc, **p})

    final = pd.DataFrame(rows)
    final.to_csv(final_dir / f"final_results_{model}.csv", index=False)
