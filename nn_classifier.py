import pandas as pd
import sys, json, optuna

from optuna.trial import TrialState
from pathlib import Path
from classifiers.models.dataloader import SlideLoader, get_split
from classifiers.models.neuralnet import LinNetwork



def make_objective(model, agg, files, labels):
    train_set = SlideLoader(method=agg, files=files['tune_train'], labels=labels['tune_train'])
    val_set = SlideLoader(method=agg, files=files['tune_val'], labels=labels['tune_val'])

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
        wd = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])

        name = f"trial_{trial.number}"
        results_dir = out_dir / "optuna" / agg
        network = LinNetwork(
            model_name=name,
            input_dim=MODELS[model],
            results_dir=results_dir,
            epochs=2,
            batch_size=batch_size,
            lr=lr,
            weight_decay=wd,
            patience=15,
        )

        def report(epoch, val_loss):
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        network.train_model(train_set=train_set, val_set=val_set, on_epoch_end=report)


        h = json.loads((results_dir / name / "history.json").read_text())
        trial.set_user_attr("best_epoch", h["best_epoch"])
        return h["best_val_loss"]
    return objective



if __name__ == "__main__":
    MODELS = {'h-optimus-1': 1536, 'conchv15': 768, 'gigapath': 1536, 'virchow2': 2560, 'dinov2-large': 1024}
    N_TRIALS = 2

    try:
        model = sys.argv[1]
        emb_dir = Path(sys.argv[2])
        assert model in MODELS.keys(), f"{model} doesn't exist, try one of {list(MODELS)}."
    except Exception as e:
        print(e)
        print("Script should be called as: `uv run nn_classifier.py <model name>, <embedding file directory>`")
        print(f"Where model_name should be one of: {list(MODELS)}")
        print("And <embedding file directory should point to /dir/to/.../embeddings/")
        print("The underlying expected file structure under embeddings/ is  <model name>/tile_embeddings/*.pt")
        print("Example: `uv run nn_classifier.py conchv15, output/embeddings`")
        quit()

    out_dir = Path("output") / 'models' / 'neural_net' / model
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "optuna"
    db_path.mkdir(parents=True, exist_ok=True)


    files, labels = get_split(model, emb_dir)
    studies = {}

    for agg in ["max", "min", "std", "mean"]:
        study = optuna.create_study(
            study_name=f"mlp_{model}_{agg}",
            storage=f"sqlite:///{(db_path/ "optuna.db").resolve()}",
            load_if_exists=True,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=0),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5),
        )

        done = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)))
        remaining = N_TRIALS - done
        print(f"{model}/{agg}: {done} finished, {max(remaining, 0)} to go")

        if remaining > 0:
            study.optimize(make_objective(model, agg, files, labels), n_trials=remaining)
        studies[agg] = study

    summary = pd.DataFrame({
        a: {"best_val_loss": s.best_value, **s.best_params}
        for a, s in studies.items()
    }).T
    print(summary.sort_values("best_val_loss"))

    # Train models with best hyperparameters
    for a, s in studies.items():
        s.trials_dataframe().to_csv(db_path / f"results_{a}.csv")
        rows, curves = [], {}

        for agg, study in studies.items():
            p = study.best_params
            print(f"\nFinal model {model}/{agg} with {p}")

            train_set = SlideLoader(method=agg, files=files['train'], labels=labels['train'])
            val_set = SlideLoader(method=agg, files=files['val'], labels=labels['val'])
            test_set = SlideLoader(method=agg, files=files['test'], labels=labels['test'])

            network = LinNetwork(
                model_name=agg,
                input_dim=MODELS[model],
                results_dir=out_dir,
                epochs=2,
                batch_size=p["batch_size"],
                lr=p["lr"],
                weight_decay=p["weight_decay"],
                patience=15,
            )
            if (out_dir / agg / 'best.pt').exists():
                print("loading previously trained model")
                network.load(out_dir / agg, "best", load_history=False)
            network.train_model(train_set=train_set, val_set=val_set)   # saves best.pt, history.json, training_curves.png

            y_prob, y_true = network.predict_dataset(test_set)
            curves[agg] = (y_true, y_prob)
            rows.append({"model": model, "agg": agg, "best_epoch": network.best_epoch, **p})

        final = pd.DataFrame(rows)
        final.to_csv(out_dir / f"final_results.csv", index=False)
