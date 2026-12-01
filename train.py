"""Train the Paddy Doctor CNN on labeled competition images.

Adapted from paddydoc/paddy-doctor-dataset/cnn.ipynb (Apache-2.0).
Changes: current Keras imports and optimizer API, CSV-based stratified splits,
training-only augmentation, best-validation checkpoint, and evaluation exports.
See LICENSE-PaddyDoctor.txt for the upstream license.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers as L
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build(size, classes):
    layers = [L.Input((size, size, 3))]
    for filters, repeats, pool in [(32, 1, 3), (64, 2, 2), (128, 2, 2)]:
        for _ in range(repeats):
            layers.extend([
                L.Conv2D(filters, 3, padding="same"),
                L.ReLU(),
                L.BatchNormalization(),
            ])
        layers.extend([L.MaxPooling2D(pool), L.Dropout(0.25)])
    layers.extend([
        L.Flatten(),
        L.Dense(1024),
        L.ReLU(),
        L.BatchNormalization(),
        L.Dropout(0.5),
        L.Dense(classes, activation="softmax"),
    ])
    model = tf.keras.Sequential(layers)
    lr = tf.keras.optimizers.schedules.InverseTimeDecay(
        0.001, 1, 0.001 / 100
    )
    model.compile(
        tf.keras.optimizers.Adam(lr),
        "binary_crossentropy",
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(123)
    df = pd.read_csv(args.data / "train.csv")
    if df.image_id.duplicated().any() or df[["label", "image_id"]].isna().any().any():
        raise ValueError("CSV có nhãn trống hoặc image_id trùng.")
    df["path"] = [
        str((args.data / "train_images" / r.label / r.image_id).resolve())
        for r in df.itertuples()
    ]
    for path in df.path:
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    classes = sorted(df.label.unique())
    train, rest = train_test_split(
        df, test_size=.30, stratify=df.label, random_state=123
    )
    val, test = train_test_split(
        rest, test_size=.5, stratify=rest.label, random_state=123
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(dict(
        classes=classes, size=args.size, batch=args.batch,
        epochs=args.epochs, seed=123, tensorflow=tf.__version__,
    ), indent=2))
    pd.concat([
        part.assign(split=name)
        for part, name in [(train, "train"), (val, "val"), (test, "test")]
    ])[["image_id", "label", "split"]].to_csv(args.out / "split.csv", index=False)

    def batches(part, training=False):
        aug = dict(
            rotation_range=5,
            shear_range=.2,
            zoom_range=.2,
            width_shift_range=.05,
            height_shift_range=.05,
            horizontal_flip=True,
        ) if training else {}
        return ImageDataGenerator(rescale=1/255, **aug).flow_from_dataframe(
            part,
            x_col="path",
            y_col="label",
            classes=classes,
            target_size=(args.size, args.size),
            batch_size=args.batch,
            shuffle=training,
            seed=123,
            class_mode="categorical",
        )

    model = build(args.size, len(classes))
    checkpoint = args.out / "best.weights.h5"
    model.fit(
        batches(train, True),
        validation_data=batches(val),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                str(checkpoint),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
            ),
            tf.keras.callbacks.CSVLogger(str(args.out / "history.csv")),
        ],
    )
    model.load_weights(checkpoint)
    test_batches = batches(test)
    prob = np.concatenate([
        model.predict_on_batch(test_batches[i][0])
        for i in range(len(test_batches))
    ])
    pred = np.array(classes)[prob.argmax(axis=1)]
    test.assign(
        prediction=pred, confidence=prob.max(axis=1)
    )[["image_id", "label", "prediction", "confidence"]].to_csv(
        args.out / "predictions.csv", index=False
    )
    report = classification_report(
        test.label, pred, labels=classes, output_dict=True, zero_division=0
    )
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(
        confusion_matrix(test.label, pred, labels=classes),
        index=classes,
        columns=classes,
    ).to_csv(args.out / "confusion.csv")
    print(f"Test accuracy = {np.mean(pred == test.label):.2%}")


if __name__ == "__main__":
    main()
