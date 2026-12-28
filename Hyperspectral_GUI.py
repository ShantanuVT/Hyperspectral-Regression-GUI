import os

# Reproducibility settings: must be set BEFORE TensorFlow is imported.
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import random
import threading
import warnings
import traceback

import numpy as np
import pandas as pd
import customtkinter as ctk
from tkinter import filedialog, messagebox

warnings.filterwarnings("ignore")

try:
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.svm import SVR
    from sklearn.cross_decomposition import PLSRegression
    SKLEARN_OK = True
    SKLEARN_ERROR = ""
except Exception as exc:
    SKLEARN_OK = False
    SKLEARN_ERROR = str(exc)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_OK = True
    TENSORFLOW_ERROR = ""
except Exception as exc:
    TENSORFLOW_OK = False
    TENSORFLOW_ERROR = str(exc)

# Matplotlib is optional; the GUI still works without the plot.
try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    MPL_OK = True
except Exception as exc:
    MPL_OK = False
    MPL_ERROR = str(exc)


# ============================================================
# Data utilities
# ============================================================

def _numeric_array(values, name):
    """Convert values to finite floats or raise a useful error."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"{name} contains {bad} non-numeric/invalid value(s).")
    return arr


def _header_as_float(value):
    """Return a float for a wavelength-like header, otherwise None."""
    try:
        x = float(str(value).strip())
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _normalise_header(value):
    """Normalise a column name for exact-but-tolerant matching."""
    s = str(value).strip()
    try:
        return f"{float(s):.10g}"
    except Exception:
        return s.lower().replace(" ", "")


def _relative_purity_scores(values, reference_y):
    """
    Convert a Dry Matter value to a continuous 0-100 relative score using
    the observed training-target range. This is NOT a measured purity value.
    It avoids percentile thresholds and preserves decimal percentages.
    """
    values = np.asarray(values, dtype=float)
    reference_y = np.asarray(reference_y, dtype=float)
    lo = float(np.min(reference_y))
    hi = float(np.max(reference_y))
    if hi <= lo:
        return np.full(values.shape, 100.0, dtype=float)
    return np.clip((values - lo) / (hi - lo) * 100.0, 0.0, 100.0)


def _purity_label(score):
    """Binary display label for the relative 0-100 index, using a fixed 50% midpoint."""
    return "Pure" if float(score) >= 50.0 else "Impure"


def _format_classification_rows(ids, dry_matter, reference_y):
    scores = _relative_purity_scores(dry_matter, reference_y)
    lines = []
    for sid, dm, score in zip(ids, dry_matter, scores):
        lines.append(
            f"{sid:<16} {_purity_label(score):<7} {score:>8.2f}%  Dry Matter: {dm:.4f}"
        )
    return lines


def load_training_dataset(csv_path):
    """
    Read:
        ID | Dry Matter | spectral columns...
    """
    df = pd.read_csv(csv_path)

    if df.shape[1] < 3:
        raise ValueError(
            "Training CSV must contain at least 3 columns: "
            "Sample ID, Dry Matter, and spectral bands."
        )

    id_col = df.columns[0]
    target_col = df.columns[1]
    spectral_cols = list(df.columns[2:])

    y = _numeric_array(df[target_col], f"Target column '{target_col}'")
    X = df[spectral_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("Training spectral data contains missing or non-numeric values.")

    if len(df) < 4:
        raise ValueError("At least 4 training samples are required.")

    if np.std(y) == 0:
        raise ValueError("The Dry Matter target has no variation.")

    sample_ids = df[id_col].astype(str).tolist()
    wavelengths = [_header_as_float(c) for c in spectral_cols]

    return {
        "df": df,
        "ids": sample_ids,
        "X": X,
        "y": y,
        "spectral_cols": spectral_cols,
        "wavelengths": wavelengths,
        "target_name": str(target_col),
        "id_name": str(id_col),
    }


def load_unknown_dataset(csv_path, training_spectral_cols):
    """
    Read:
        ID | spectral columns...

    The unknown file must contain exactly the same spectral variables as the
    training data. Matching is first attempted by column names, then by
    numeric wavelength values.
    """
    df = pd.read_csv(csv_path)

    if df.shape[1] < 2:
        raise ValueError(
            "Unknown CSV must contain at least 2 columns: "
            "Sample ID and spectral bands."
        )

    id_col = df.columns[0]
    available = list(df.columns[1:])

    if len(available) != len(training_spectral_cols):
        raise ValueError(
            f"Spectral-band count mismatch. Training has "
            f"{len(training_spectral_cols)} bands, but the unknown file has "
            f"{len(available)} bands."
        )

    # First try exact normalised header matching.
    train_keys = [_normalise_header(c) for c in training_spectral_cols]
    unknown_keys = [_normalise_header(c) for c in available]

    if train_keys == unknown_keys:
        ordered_cols = available
    elif set(train_keys) == set(unknown_keys) and len(set(unknown_keys)) == len(unknown_keys):
        lookup = {k: c for k, c in zip(unknown_keys, available)}
        ordered_cols = [lookup[k] for k in train_keys]
    else:
        # If all headers are numeric, compare wavelength values.
        train_w = [_header_as_float(c) for c in training_spectral_cols]
        unk_w = [_header_as_float(c) for c in available]

        if all(v is not None for v in train_w) and all(v is not None for v in unk_w):
            if np.allclose(train_w, unk_w, rtol=0, atol=1e-7):
                ordered_cols = available
            else:
                # Same number of numeric wavelengths but possibly different
                # formatting/order: match nearest exact numeric value.
                remaining = list(range(len(unk_w)))
                order_idx = []
                for tw in train_w:
                    candidates = [(abs(unk_w[j] - tw), j) for j in remaining]
                    distance, j = min(candidates)
                    if distance > 1e-5:
                        raise ValueError(
                            "Unknown spectral wavelengths do not match the training CSV."
                        )
                    order_idx.append(j)
                    remaining.remove(j)
                ordered_cols = [available[j] for j in order_idx]
        else:
            # Last safe fallback: same number and position.
            # This supports files where the spectral header names were changed
            # but the band order is known to be identical.
            ordered_cols = available

    X = df[ordered_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Unknown spectral data contains missing or non-numeric values.")

    return {
        "df": df,
        "ids": df[id_col].astype(str).tolist(),
        "X": X,
        "spectral_cols": ordered_cols,
        "id_name": str(id_col),
    }


# ============================================================
# Regression models
# ============================================================

class SVRModel:
    name = "SVR"

    def __init__(self):
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.model = SVR(kernel="rbf", C=10.0, epsilon=0.05, gamma="scale")

    def fit(self, X, y):
        Xs = self.x_scaler.fit_transform(X)
        ys = self.y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        self.model.fit(Xs, ys)

    def predict(self, X):
        pred_scaled = self.model.predict(self.x_scaler.transform(X))
        return self.y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()


class PLSRegressionModel:
    name = "PLS"

    def __init__(self, n_components=None):
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.model = None
        self.n_components = n_components

    def fit(self, X, y):
        Xs = self.x_scaler.fit_transform(X)
        ys = self.y_scaler.fit_transform(y.reshape(-1, 1))

        max_comp = min(Xs.shape[0] - 1, Xs.shape[1])
        if max_comp < 1:
            raise ValueError("Not enough samples/features for PLS Regression.")

        # Conservative default for hyperspectral data.
        if self.n_components is None:
            n_comp = min(10, max_comp)
        else:
            n_comp = min(int(self.n_components), max_comp)

        self.model = PLSRegression(n_components=n_comp, scale=False)
        self.model.fit(Xs, ys)

    def predict(self, X):
        pred_scaled = self.model.predict(self.x_scaler.transform(X)).ravel()
        return self.y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()


class CNNRegressionModel:
    name = "1D-CNN"

    def __init__(self, epochs=150, batch_size=16, learning_rate=1e-3, progress_callback=None):
        if not TENSORFLOW_OK:
            raise RuntimeError(
                "TensorFlow is not installed.\n\n"
                "Install the official TensorFlow package with:\n"
                "python -m pip install tensorflow\n\n"
                "Then restart the GUI."
            )
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.progress_callback = progress_callback
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.model = None

    def _build_model(self, input_len):
        model = keras.Sequential([
            layers.Input(shape=(input_len, 1)),
            layers.Conv1D(32, kernel_size=7, padding="same"),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(64, kernel_size=5, padding="same"),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(128, kernel_size=3, padding="same"),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.GlobalAveragePooling1D(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.20),
            layers.Dense(1),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse",
        )
        return model

    def fit(self, X, y, stop_event=None):
        Xs = self.x_scaler.fit_transform(X).astype(np.float32)
        ys = self.y_scaler.fit_transform(y.reshape(-1, 1)).ravel().astype(np.float32)
        Xs = Xs[..., np.newaxis]

        # Fix every random source so each training run is reproducible.
        random.seed(SEED)
        np.random.seed(SEED)
        keras.utils.set_random_seed(SEED)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass

        self.model = self._build_model(X.shape[1])

        class ProgressCallback(keras.callbacks.Callback):
            def __init__(self, outer, stop_event):
                super().__init__()
                self.outer = outer
                self.stop_event = stop_event

            def on_epoch_end(self, epoch, logs=None):
                if self.stop_event is not None and self.stop_event.is_set():
                    self.model.stop_training = True
                    return
                if self.outer.progress_callback is not None:
                    self.outer.progress_callback((epoch + 1) / self.outer.epochs)

        callback = ProgressCallback(self, stop_event)
        self.model.fit(
            Xs,
            ys,
            epochs=self.epochs,
            batch_size=min(self.batch_size, len(Xs)),
            shuffle=True,
            verbose=0,
            callbacks=[callback],
        )

        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Training stopped by user.")

    def predict(self, X):
        Xs = self.x_scaler.transform(X).astype(np.float32)[..., np.newaxis]
        pred_scaled = self.model.predict(Xs, verbose=0).ravel()
        return self.y_scaler.inverse_transform(
            pred_scaled.reshape(-1, 1)
        ).ravel()


# ============================================================
# GUI
# ============================================================

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")


class HyperspectralRegressionGUI:
    def __init__(self, app):
        self.app = app
        self.app.title("Hyperspectral Regression")
        self.app.attributes("-fullscreen", True)
        self.app.bind("<Escape>", self.exit_fullscreen)

        self.training = None
        self.unknown = None
        self.model = None
        self.predictions = None
        self.metrics = None
        self.stop_event = threading.Event()
        self.busy = False
        self._after_ids = set()
        self._closing = False
        self._operation_token = 0

        self.app.protocol("WM_DELETE_WINDOW", self.close_app)
        self._build_ui()
        self._update_status("Status: Select a model and import a training file.", "gray")
        self._update_buttons()

    def exit_fullscreen(self, _event=None):
        self.app.attributes("-fullscreen", False)

    def _build_ui(self):
        # Main title — intentionally simple, like the supplied GUI.
        ctk.CTkLabel(
            self.app,
            text="Hyperspectral Regression GUI",
            font=ctk.CTkFont(size=32, weight="bold"),
        ).pack(pady=(45, 8))

        self.status_label = ctk.CTkLabel(
            self.app,
            text="",
            font=ctk.CTkFont(size=18),
            text_color="gray",
        )
        self.status_label.pack(pady=(0, 25))

        # Left controls: use place so the control panel stays simple and
        # does not interfere with the grid used by the right side.
        self.left_panel = ctk.CTkFrame(self.app, width=270, height=600)
        self.left_panel.place(x=25, y=135, relheight=0.78)

        ctk.CTkLabel(
            self.left_panel,
            text="Select Model",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", pady=(0, 5))

        model_values = ["SVR", "PLS", "1D-CNN"]
        self.model_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=model_values,
            width=220,
            height=40,
            command=self.on_model_change,
        )
        self.model_menu.set("SVR")
        self.model_menu.pack(anchor="w", pady=(0, 18))

        self.train_button = ctk.CTkButton(
            self.left_panel,
            text="Import Training File",
            width=220,
            height=40,
            command=self.import_training,
        )
        self.train_button.pack(anchor="w", pady=6)

        self.start_button = ctk.CTkButton(
            self.left_panel,
            text="Train Model",
            width=220,
            height=40,
            command=self.start_training,
        )
        self.start_button.pack(anchor="w", pady=6)
        
        self.unknown_button = ctk.CTkButton(
            self.left_panel,
            text="Import Unknown File",
            width=220,
            height=40,
            command=self.import_unknown,
        )
        self.unknown_button.pack(anchor="w", pady=6)

        self.predict_button = ctk.CTkButton(
            self.left_panel,
            text="Predict Unknown Dataset",
            width=220,
            height=40,
            command=self.predict_unknown,
        )
        self.predict_button.pack(anchor="w", pady=6)

        self.save_button = ctk.CTkButton(
            self.left_panel,
            text="Save Predictions",
            width=220,
            height=40,
            command=self.save_predictions,
        )
        self.save_button.pack(anchor="w", pady=6)

        self.stop_button = ctk.CTkButton(
            self.left_panel,
            text="Stop",
            width=220,
            height=40,
            fg_color="#b3261e",
            hover_color="#8f1d18",
            command=self.stop_operation,
        )
        self.stop_button.pack(anchor="w", pady=6)

        self.restart_button = ctk.CTkButton(
            self.left_panel,
            text="Reset",
            width=220,
            height=40,
            fg_color="#7a5c00",
            hover_color="#5f4700",
            command=self.restart_app,
        )
        self.restart_button.pack(anchor="w", pady=6)

        self.exit_button = ctk.CTkButton(
            self.left_panel,
            text="Exit",
            width=220,
            height=40,
            fg_color="#555555",
            hover_color="#333333",
            command=self.close_app,
        )
        self.exit_button.pack(anchor="w", pady=(18, 6))

        # Right area: large spectrum plot on top, Results and Activity below.
        self.right_panel = ctk.CTkFrame(self.app)
        self.right_panel.place(relx=0.305, rely=0.16, relwidth=0.675, relheight=0.78)

        self.info_label = ctk.CTkLabel(
            self.right_panel,
            text="Training: not loaded\nUnknown: not loaded",
            justify="left",
            anchor="w",
            font=ctk.CTkFont(size=15),
        )
        self.info_label.grid(row=0, column=0, columnspan=2, sticky="ew", padx=18, pady=(12, 6))

        self.progress = ctk.CTkProgressBar(self.right_panel, height=12)
        self.progress.set(0)
        self.progress.grid(row=1, column=0, columnspan=2, sticky="ew", padx=18, pady=(2, 8))

        self.plot_frame = ctk.CTkFrame(self.right_panel)
        self.plot_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=12, pady=(4, 10))

        if MPL_OK:
            self.fig, self.ax = plt.subplots(figsize=(10.5, 4.0))
            self.ax.set_title("Import a CSV to display the spectrum")
            self.ax.set_xlabel("Wavelength / Spectral Band")
            self.ax.set_ylabel("Spectral response")

            # Matplotlib navigation toolbar: Home, Back/Forward, Pan, Zoom,
            # Configure Subplots, and Save.  The user can also use the mouse
            # wheel below to zoom directly around the cursor.
            self.toolbar_frame = ctk.CTkFrame(self.plot_frame, height=34, fg_color="transparent")
            self.toolbar_frame.pack(fill="x", side="top", padx=4, pady=(2, 0))

            self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
            self.toolbar = NavigationToolbar2Tk(
                self.canvas, self.toolbar_frame, pack_toolbar=False
            )
            self.toolbar.update()
            self.toolbar.pack(side="left", padx=2, pady=1)

            self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=2, pady=(0, 2))

            # Interactive hover readout.  Moving over the graph shows the
            # wavelength/band and the mean-spectrum response at the nearest
            # spectral position.
            self.hover_annotation = self.ax.annotate(
                "",
                xy=(0, 0),
                xytext=(12, 12),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="gray"),
            )
            self.hover_annotation.set_visible(False)
            self.hover_vline = self.ax.axvline(0, visible=False, linewidth=0.8, linestyle="--", alpha=0.55)
            self.hover_hline = self.ax.axhline(0, visible=False, linewidth=0.8, linestyle=":", alpha=0.45)
            self._plot_x = None
            self._plot_train_mean = None
            self._plot_unknown_mean = None

            self.canvas.mpl_connect("motion_notify_event", self._on_plot_hover)
            self.canvas.mpl_connect("figure_leave_event", self._on_plot_leave)
            self.canvas.mpl_connect("scroll_event", self._on_plot_scroll)
        else:
            ctk.CTkLabel(
                self.plot_frame,
                text="Plot unavailable\n(Matplotlib not installed)",
            ).pack(expand=True)

        self.result_label = ctk.CTkLabel(
            self.right_panel, text="Results", font=ctk.CTkFont(size=18, weight="bold")
        )
        self.result_label.grid(row=3, column=0, sticky="w", padx=(18, 8), pady=(2, 4))

        self.log_label = ctk.CTkLabel(
            self.right_panel, text="Activity", font=ctk.CTkFont(size=18, weight="bold")
        )
        self.log_label.grid(row=3, column=1, sticky="w", padx=(8, 18), pady=(2, 4))

        self.result_box = ctk.CTkTextbox(self.right_panel, height=220, wrap="word", font=ctk.CTkFont(size=13))
        self.result_box.grid(row=4, column=0, sticky="nsew", padx=(18, 8), pady=(0, 12))

        self.log_box = ctk.CTkTextbox(self.right_panel, height=220, wrap="word", font=ctk.CTkFont(size=13))
        self.log_box.grid(row=4, column=1, sticky="nsew", padx=(8, 18), pady=(0, 12))

        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_columnconfigure(1, weight=1)
        self.right_panel.grid_rowconfigure(2, weight=3)
        self.right_panel.grid_rowconfigure(4, weight=3)

    # -----------------------------
    # GUI helpers
    # -----------------------------

    def _update_status(self, text, color="gray"):
        self.status_label.configure(text=text, text_color=color)

    def _log(self, text):
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")

    def _set_result(self, text):
        self.result_box.delete("1.0", "end")
        self.result_box.insert("end", text)

    def _append_result(self, text):
        """Add a result section without deleting results already shown."""
        current = self.result_box.get("1.0", "end").strip()
        if current:
            self.result_box.insert("end", "\n\n" + "=" * 78 + "\n\n")
        self.result_box.insert("end", text)
        self.result_box.see("end")

    def _update_info(self):
        train_text = "Training: not loaded"
        if self.training is not None:
            train_text = (
                f"Training: {os.path.basename(self.training['path'])}\n"
                f"Samples: {len(self.training['y'])}    "
                f"Bands: {self.training['X'].shape[1]}\n"
                f"Target: {self.training['target_name']}"
            )

        unknown_text = "Unknown: not loaded"
        if self.unknown is not None:
            unknown_text = (
                f"Unknown: {os.path.basename(self.unknown['path'])}\n"
                f"Samples: {len(self.unknown['ids'])}    "
                f"Bands: {self.unknown['X'].shape[1]}"
            )

        self.info_label.configure(text=train_text + "\n\n" + unknown_text)

    def _update_buttons(self):
        state = "disabled" if self.busy else "normal"
        self.train_button.configure(state=state)
        self.unknown_button.configure(
            state=("normal" if (not self.busy and self.model is not None) else "disabled")
        )
        self.start_button.configure(
            state=("normal" if (not self.busy and self.training is not None) else "disabled")
        )
        self.predict_button.configure(
            state=("normal" if (not self.busy and self.model is not None and self.unknown is not None) else "disabled")
        )
        self.save_button.configure(
            state=("normal" if (not self.busy and self.predictions is not None) else "disabled")
        )
        self.stop_button.configure(state=("normal" if self.busy else "disabled"))
        self.restart_button.configure(state=("disabled" if self._closing else "normal"))
        self.model_menu.configure(state=state)

    def on_model_change(self, choice):
        self.model = None
        self.predictions = None
        self._set_result("")
        self._update_status(f"Status: {choice} selected.", "blue")
        self._log(f"Model selected: {choice}")
        self._update_buttons()

    def _safe_after(self, delay, callback):
        """Schedule a Tk callback and cancel it safely when the GUI closes."""
        if self._closing:
            return None
        holder = {"id": None}
        def wrapped():
            aid = holder["id"]
            self._after_ids.discard(aid)
            if self._closing:
                return
            try:
                callback()
            except Exception:
                pass
        aid = self.app.after(delay, wrapped)
        holder["id"] = aid
        self._after_ids.add(aid)
        return aid

    def close_app(self):
        self._closing = True
        self.stop_event.set()
        for aid in list(self._after_ids):
            try:
                self.app.after_cancel(aid)
            except Exception:
                pass
        self._after_ids.clear()
        try:
            self.app.destroy()
        except Exception:
            pass

    def _run_thread(self, target):
        self.busy = True
        self._operation_token += 1
        token = self._operation_token
        operation_event = threading.Event()
        self.stop_event = operation_event
        self.progress.set(0)
        self._update_buttons()
        threading.Thread(target=target, args=(token, operation_event), daemon=True).start()

    def _safe_worker_after(self, token, delay, callback):
        """Schedule a worker callback only if that operation is still current."""
        def guarded_callback():
            if self._closing or token != self._operation_token:
                return
            callback()
        return self._safe_after(delay, guarded_callback)

    def _finish_thread(self, token):
        if self._closing or token != self._operation_token:
            return
        self.busy = False
        self._update_buttons()

    def restart_app(self):
        """Reset the current session so another dataset can be processed."""
        if self._closing:
            return

        # Invalidate all callbacks belonging to the previous training/prediction
        # operation before clearing the application state.
        self._operation_token += 1
        self.stop_event.set()
        for aid in list(self._after_ids):
            try:
                self.app.after_cancel(aid)
            except Exception:
                pass
        self._after_ids.clear()

        self.busy = False
        self.training = None
        self.unknown = None
        self.model = None
        self.predictions = None
        self.metrics = None
        self.stop_event = threading.Event()
        self.model_menu.set("SVR")

        # Clear the displayed spectrum and return the graph to its initial state.
        if MPL_OK and hasattr(self, "ax"):
            self.ax.clear()
            self.ax.set_title("Import a CSV to display the spectrum")
            self.ax.set_xlabel("Wavelength / Spectral Band")
            self.ax.set_ylabel("Spectral response")
            self.ax.grid(False)
            self._plot_x = None
            self._plot_train_mean = None
            self._plot_unknown_mean = None
            if hasattr(self, "hover_annotation"):
                self.hover_annotation.set_visible(False)
            if hasattr(self, "hover_vline"):
                self.hover_vline.set_visible(False)
            if hasattr(self, "hover_hline"):
                self.hover_hline.set_visible(False)
            self.canvas.draw_idle()

        self.progress.set(0)
        self._update_info()
        self._set_result("")
        self.log_box.delete("1.0", "end")
        self._update_status("Status: Restarted. Select a model and import a training file.", "gray")
        self._update_buttons()

    # -----------------------------
    # File import
    # -----------------------------

    def import_training(self):
        if self.busy:
            return

        path = filedialog.askopenfilename(
            title="Select Training CSV",
            filetypes=(("CSV Files", "*.csv"), ("All Files", "*.*")),
        )
        if not path:
            return

        try:
            data = load_training_dataset(path)
            data["path"] = path
            self.training = data
            self.model = None
            self.predictions = None

            self._update_info()
            self._refresh_spectrum_plot()
            self._set_result(
                f"Training file loaded successfully.\n\n"
                f"Samples: {len(data['y'])}\n"
                f"Spectral bands: {data['X'].shape[1]}\n"
                f"Target: {data['target_name']}\n"
                f"Target range: {data['y'].min():.4f} to {data['y'].max():.4f}"
            )
            self._update_status("Status: Training file loaded. Click Train Model.", "blue")
            self._log(f"Training file loaded: {path}")
            self._update_buttons()
        except Exception as exc:
            messagebox.showerror("Training File Error", str(exc))
            self._log(f"ERROR: {exc}")

    def import_unknown(self):
        if self.busy:
            return

        if self.training is None:
            messagebox.showwarning(
                "Training File Required",
                "Import the training CSV first so the unknown spectral columns can be checked.",
            )
            return

        path = filedialog.askopenfilename(
            title="Select Unknown CSV",
            filetypes=(("CSV Files", "*.csv"), ("All Files", "*.*")),
        )
        if not path:
            return

        try:
            data = load_unknown_dataset(path, self.training["spectral_cols"])
            data["path"] = path
            self.unknown = data
            self.predictions = None

            self._update_info()
            self._refresh_spectrum_plot()
            # Preserve the current Results panel when an unknown dataset is loaded.
            # Loading a file should not erase the training metrics and training-sample
            # relative-purity results; they are cleared only by Reset. The successful
            # import details are recorded in the Activity panel instead.
            self._update_status("Status: Unknown file loaded. Click Predict Unknown Dataset.", "blue")
            self._log(f"Unknown file loaded: {path}")
            self._update_buttons()
        except Exception as exc:
            messagebox.showerror("Unknown File Error", str(exc))
            self._log(f"ERROR: {exc}")

    def _refresh_spectrum_plot(self):
        """Redraw the graph with every dataset currently loaded.

        Known/training spectra are shown as light solid curves with a bold
        mean spectrum. Unknown spectra are kept on the same axes and shown
        as small dots, with their mean as a dashed curve. This means loading
        the unknown file never removes the already displayed training data.
        """
        if not MPL_OK:
            return

        if self.training is None and self.unknown is None:
            self.ax.clear()
            self.ax.set_title("Import a CSV to display the spectrum")
            self.ax.set_xlabel("Wavelength / Spectral Band")
            self.ax.set_ylabel("Spectral response")
            self._plot_x = None
            self._plot_train_mean = None
            self._plot_unknown_mean = None
            self.canvas.draw_idle()
            return

        # Use the training wavelengths whenever available because the unknown
        # file is validated against the training spectral columns.
        source = self.training if self.training is not None else self.unknown
        wavelengths = source.get("wavelengths") if source is not None else None
        if wavelengths is None or not all(v is not None for v in wavelengths):
            cols = source.get("spectral_cols", []) if source is not None else []
            numeric_w = [_header_as_float(c) for c in cols]
            if numeric_w and all(v is not None for v in numeric_w):
                wavelengths = numeric_w

        if wavelengths is not None and all(v is not None for v in wavelengths):
            x_axis = np.asarray(wavelengths, dtype=float)
            x_label = "Wavelength"
        else:
            n_bands = source["X"].shape[1]
            x_axis = np.arange(1, n_bands + 1, dtype=float)
            x_label = "Spectral Band"

        self.ax.clear()
        self._plot_x = x_axis
        self._plot_train_mean = None
        self._plot_unknown_mean = None

        # Training / known spectra: solid, light curves.
        if self.training is not None:
            X_train = self.training["X"]
            for row in X_train[:min(X_train.shape[0], 100)]:
                self.ax.plot(x_axis, row, linewidth=0.6, alpha=0.18, linestyle="-")
            train_mean = X_train.mean(axis=0)
            self._plot_train_mean = np.asarray(train_mean, dtype=float)
            self.ax.plot(
                x_axis,
                train_mean,
                linewidth=2.4,
                linestyle="-",
                label="Known / Training mean",
            )

        # Unknown spectra: dots so they are visually distinct and remain
        # visible on the same graph after import.
        if self.unknown is not None:
            X_unknown = self.unknown["X"]
            for row in X_unknown[:min(X_unknown.shape[0], 100)]:
                self.ax.plot(
                    x_axis,
                    row,
                    linestyle="None",
                    marker=".",
                    markersize=2.2,
                    alpha=0.30,
                )
            unknown_mean = X_unknown.mean(axis=0)
            self._plot_unknown_mean = np.asarray(unknown_mean, dtype=float)
            self.ax.plot(
                x_axis,
                unknown_mean,
                linewidth=2.0,
                linestyle="--",
                label="Unknown mean",
            )

        if self.training is not None and self.unknown is not None:
            title = "Known + Unknown Spectra"
        elif self.training is not None:
            title = f"Known / Training Spectra — {os.path.basename(self.training['path'])}"
        else:
            title = f"Unknown Spectra — {os.path.basename(self.unknown['path'])}"

        self.ax.set_title(title)
        self.ax.set_xlabel(x_label)
        self.ax.set_ylabel("Spectral response")
        self.ax.grid(True, alpha=0.20)
        self.ax.legend(loc="best")

        # Recreate hover objects after ax.clear().
        self.hover_annotation = self.ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="gray"),
        )
        self.hover_annotation.set_visible(False)
        self.hover_vline = self.ax.axvline(
            0, visible=False, linewidth=0.8, linestyle="--", alpha=0.55
        )
        self.hover_hline = self.ax.axhline(
            0, visible=False, linewidth=0.8, linestyle=":", alpha=0.45
        )

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _on_plot_hover(self, event):
        """Show a lightweight coordinate readout while hovering over the plot."""
        if not MPL_OK or self._plot_x is None or event.inaxes is not self.ax:
            self._on_plot_leave(event)
            return

        try:
            x = float(event.xdata)
            idx = int(np.abs(self._plot_x - x).argmin())
            nearest_x = float(self._plot_x[idx])
            nearest_y = float(self._plot_mean[idx])

            x_label = "Wavelength" if self._plot_x.size and self._plot_x[0] != 1 else "Band"
            known_y = None
            unknown_y = None
            if self._plot_train_mean is not None:
                known_y = float(self._plot_train_mean[idx])
            if self._plot_unknown_mean is not None:
                unknown_y = float(self._plot_unknown_mean[idx])

            if known_y is not None and unknown_y is not None:
                display_y = known_y
                text_value = (
                    f"{x_label}: {nearest_x:.4f}\n"
                    f"Known mean: {known_y:.4f}\n"
                    f"Unknown mean: {unknown_y:.4f}"
                )
            elif known_y is not None:
                display_y = known_y
                text_value = f"{x_label}: {nearest_x:.4f}\nKnown mean: {known_y:.4f}"
            else:
                display_y = unknown_y
                text_value = f"{x_label}: {nearest_x:.4f}\nUnknown mean: {unknown_y:.4f}"

            self.hover_annotation.xy = (nearest_x, display_y)
            self.hover_annotation.set_text(text_value)
            self.hover_annotation.set_visible(True)
            self.hover_vline.set_xdata([nearest_x, nearest_x])
            self.hover_hline.set_ydata([display_y, display_y])
            self.hover_vline.set_visible(True)
            self.hover_hline.set_visible(True)
            self.canvas.draw_idle()
        except Exception:
            self._on_plot_leave(event)

    def _on_plot_leave(self, _event=None):
        if not MPL_OK or not hasattr(self, "hover_annotation"):
            return
        changed = False
        if self.hover_annotation.get_visible():
            self.hover_annotation.set_visible(False)
            changed = True
        if hasattr(self, "hover_vline") and self.hover_vline.get_visible():
            self.hover_vline.set_visible(False)
            changed = True
        if hasattr(self, "hover_hline") and self.hover_hline.get_visible():
            self.hover_hline.set_visible(False)
            changed = True
        if changed:
            self.canvas.draw_idle()

    def _on_plot_scroll(self, event):
        """Zoom the plot around the mouse pointer using the wheel."""
        if not MPL_OK or event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return

        try:
            base_scale = 1.25
            scale = 1 / base_scale if event.button == "up" else base_scale

            x_left, x_right = self.ax.get_xlim()
            y_bottom, y_top = self.ax.get_ylim()
            x = float(event.xdata)
            y = float(event.ydata)

            new_left = x - (x - x_left) * scale
            new_right = x + (x_right - x) * scale
            new_bottom = y - (y - y_bottom) * scale
            new_top = y + (y_top - y) * scale

            self.ax.set_xlim(new_left, new_right)
            self.ax.set_ylim(new_bottom, new_top)
            self.canvas.draw_idle()
        except Exception:
            pass

    # -----------------------------
    # Training
    # -----------------------------

    def start_training(self):
        if self.busy:
            return

        if self.training is None:
            messagebox.showwarning("Training Required", "Import a training CSV first.")
            return

        if not SKLEARN_OK:
            messagebox.showerror(
                "Missing scikit-learn",
                "scikit-learn is required.\n\n" + SKLEARN_ERROR,
            )
            return

        self._run_thread(self._train_worker)

    def _train_worker(self, token, operation_event):
        try:
            if token != self._operation_token:
                return
            X = self.training["X"]
            y = self.training["y"]
            choice = self.model_menu.get()
            if len(y) < 6:
                raise ValueError("At least 6 samples are required.")

            self._safe_worker_after(token, 0, lambda: self._update_status("Status: Training and evaluating...", "blue"))
            self._safe_worker_after(token, 0, lambda: self._log(f"Training {choice}..."))

            # Holdout is ONLY for reporting metrics.
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

            def make_model():
                if choice == "SVR":
                    return SVRModel()
                if choice == "PLS":
                    return PLSRegressionModel()
                if choice == "1D-CNN":
                    if not TENSORFLOW_OK:
                        raise RuntimeError("TensorFlow is not installed.\n\nInstall the official package with:\npython -m pip install tensorflow\n\nThen restart the GUI.\n\nTensorFlow import error: " + TENSORFLOW_ERROR)
                    return CNNRegressionModel(
                        epochs=150, batch_size=16, learning_rate=1e-3,
                        progress_callback=lambda p: self._safe_worker_after(token, 0, lambda value=p: self.progress.set(value))
                    )
                raise ValueError(f"Unknown model: {choice}")

            eval_model = make_model()
            if choice == "1D-CNN":
                eval_model.fit(X_train, y_train, operation_event)
            else:
                eval_model.fit(X_train, y_train)
            if operation_event.is_set():
                raise InterruptedError("Training stopped by user.")

            pred_test = eval_model.predict(X_test)
            mae = float(mean_absolute_error(y_test, pred_test))
            rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
            r2 = float(r2_score(y_test, pred_test))

            # FINAL MODEL: fit on 100% of the supplied training dataset.
            self._safe_worker_after(token, 0, lambda: self.progress.set(0.0))
            self._safe_worker_after(token, 0, lambda: self._update_status("Status: Fitting final model on ALL samples...", "blue"))
            self._safe_worker_after(token, 0, lambda: self._log(f"Refitting {choice} on all {len(y)} samples..."))
            final_model = make_model()
            if choice == "1D-CNN":
                final_model.fit(X, y, operation_event)
            else:
                final_model.fit(X, y)
            if operation_event.is_set():
                raise InterruptedError("Training stopped by user.")

            self.model = final_model
            self.metrics = {"MAE": mae, "RMSE": rmse, "R2": r2, "TrainingSamples": len(y)}

            # Show a continuous, non-percentile, Dry-Matter-range-based
            # purity indicator for every known sample after training.
            train_fit = final_model.predict(X)
            train_scores = _relative_purity_scores(train_fit, y)
            train_lines = _format_classification_rows(self.training["ids"], train_fit, y)

            result = (
                f"Model: {choice}\n\n"
                f"Final training samples: {len(y)}\n"
                f"Spectral bands: {X.shape[1]}\n\n"
                f"Holdout test samples: {len(y_test)}\n"
                f"MAE:  {mae:.4f}\n"
                f"RMSE: {rmse:.4f}\n"
                f"R²:   {r2:.4f}\n\n"
                f"FINAL MODEL FITTED ON ALL {len(y)} TRAINING SAMPLES.\n"
                f"Dry Matter is used directly as the continuous target.\n\n"
                f"TRAINING SAMPLE RESULTS\n"
                f"{'Sample ID':<16} {'Status':<7} {'Purity':>9}  {'Dry Matter':>12}\n"
                f"{'-' * 55}\n"
                + "\n".join(
                    f"{sid:<16} {_purity_label(score):<7} {score:>8.2f}%  {dm:>12.4f}"
                    for sid, score, dm in zip(self.training["ids"], train_scores, train_fit)
                )
                + "\n\nNote: Relative Purity is a continuous 0-100 index derived from the training Dry Matter range; it is not a measured purity label."
            )
            self._safe_worker_after(token, 0, lambda: self._set_result(result))
            self._safe_worker_after(token, 0, lambda: self._update_status(f"Status: {choice} training complete on all {len(y)} samples.", "green"))
            self._safe_worker_after(token, 0, lambda: self._log(f"Training completed: final model fitted on all {len(y)} samples."))
            self._safe_worker_after(token, 0, self._update_buttons)

        except InterruptedError as exc:
            self._safe_worker_after(token, 0, lambda: self._update_status("Status: Training stopped.", "orange"))
            self._safe_worker_after(token, 0, lambda: self._log(str(exc)))
        except Exception as exc:
            err = str(exc)
            detail = traceback.format_exc()
            self._safe_worker_after(token, 0, lambda: messagebox.showerror("Training Error", err))
            self._safe_worker_after(token, 0, lambda: self._log("ERROR: " + err))
            self._safe_worker_after(token, 0, lambda: self._log(detail))
        finally:
            self._safe_worker_after(token, 0, lambda: self._finish_thread(token))

    # -----------------------------
    # Prediction
    # -----------------------------

    def predict_unknown(self):
        if self.busy:
            return

        if self.model is None:
            messagebox.showwarning("Train Model First", "Train a regression model first.")
            return

        if self.unknown is None:
            messagebox.showwarning("Unknown File Required", "Import an unknown CSV first.")
            return

        self._run_thread(self._predict_worker)

    def _predict_worker(self, token, operation_event):
        try:
            if token != self._operation_token:
                return
            model = self.model
            unknown = self.unknown
            if model is None or unknown is None:
                return
            self._safe_worker_after(token, 0, lambda: self._update_status("Status: Predicting Dry Matter...", "blue"))
            pred = model.predict(unknown["X"])
            if operation_event.is_set() or token != self._operation_token:
                return
            self.predictions = np.asarray(pred, dtype=float)
            scores = _relative_purity_scores(self.predictions, self.training["y"])
            lines = [
                f"Model: {model.name}",
                f"Training samples used: {len(self.training['y'])}",
                f"Unknown samples: {len(pred)}",
                "",
                "Unknown Sample       Status   Relative Purity   Predicted Dry Matter",
                "-" * 78,
            ]
            for sid, value, score in zip(unknown["ids"], pred, scores):
                lines.append(
                    f"{sid:<20} {_purity_label(score):<8} {score:>8.2f}%          {value:.4f}"
                )
            lines.extend([
                "",
                "Note: Relative Purity is a continuous 0-100 index derived from the",
                "training Dry Matter range; it is not a measured purity label."
            ])
            # Keep the training metrics and training-sample results visible;
            # append unknown-sample predictions rather than replacing them.
            self._safe_worker_after(token, 0, lambda: self._append_result("\n".join(lines)))
            self._safe_worker_after(token, 0, lambda: self._update_status("Status: Dry Matter prediction complete.", "green"))
            self._safe_worker_after(token, 0, lambda: self._log(f"Prediction completed successfully for {len(pred)} unknown samples."))
            self._safe_worker_after(token, 0, self._update_buttons)
        except Exception as exc:
            err = str(exc)
            self._safe_worker_after(token, 0, lambda: messagebox.showerror("Prediction Error", err))
            self._safe_worker_after(token, 0, lambda: self._log("ERROR: " + err))
        finally:
            self._safe_worker_after(token, 0, lambda: self._finish_thread(token))

    # -----------------------------
    # Save / Stop
    # -----------------------------

    def save_predictions(self):
        if self.predictions is None or self.unknown is None:
            return

        path = filedialog.asksaveasfilename(
            title="Save Dry Matter Predictions",
            defaultextension=".csv",
            filetypes=(("CSV Files", "*.csv"), ("All Files", "*.*")),
        )
        if not path:
            return

        try:
            purity_scores = _relative_purity_scores(self.predictions, self.training["y"])
            out = pd.DataFrame({
                self.unknown["id_name"]: self.unknown["ids"],
                "Predicted Dry Matter": self.predictions,
                "Relative Purity (%)": purity_scores,
                "Status": [_purity_label(v) for v in purity_scores],
            })
            out.to_csv(path, index=False)

            self._update_status("Status: Predictions saved.", "green")
            self._log(f"Predictions saved: {path}")
            messagebox.showinfo("Saved", f"Predictions saved successfully:\n{path}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))
            self._log(f"ERROR: {exc}")

    def stop_operation(self):
        if self.busy:
            self.stop_event.set()
            self._update_status("Status: Stopping...", "orange")


def main():
    app = ctk.CTk()
    HyperspectralRegressionGUI(app)
    app.mainloop()


if __name__ == "__main__":
    main()
