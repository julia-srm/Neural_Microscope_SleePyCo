import numpy as np
import mne
from pathlib import Path


def compute_bipolar_reference_mne(
    c3_path, tp10_path, key_c3="x", key_tp10="x",
    anode_label="C3", cathode_label="TP10",
):
    """
    Lädt C3- und TP10-Daten, baut daraus ein MNE EpochsArray mit 2 Kanälen
    und berechnet via mne.set_bipolar_reference die Ableitung C3-TP10.

    Erwartet x mit Shape (n_epochs, n_samples) -> ein Kanal pro Datei.
    """
    data_c3 = np.load(c3_path)
    data_tp10 = np.load(tp10_path)

    sig_c3 = data_c3[key_c3] if key_c3 in data_c3 else data_c3[data_c3.files[0]]
    sig_tp10 = data_tp10[key_tp10] if key_tp10 in data_tp10 else data_tp10[data_tp10.files[0]]

    if sig_c3.shape != sig_tp10.shape:
        raise ValueError(
            f"Shape-Mismatch bei {Path(c3_path).name}: C3={sig_c3.shape} vs TP10={sig_tp10.shape}"
        )

    fs = int(np.asarray(data_c3["fs"]).item())

    # (n_epochs, n_samples) je Kanal -> (n_epochs, 2, n_samples) für EpochsArray
    data = np.stack([sig_c3, sig_tp10], axis=1)

    info = mne.create_info(
        ch_names=[anode_label, cathode_label], sfreq=fs, ch_types="eeg"
    )
    epochs = mne.EpochsArray(data, info, verbose=False)

    epochs_bip = mne.set_bipolar_reference(
        epochs,
        anode=anode_label,
        cathode=cathode_label,
        ch_name=f"{anode_label}-{cathode_label}",
        drop_refs=True,
        verbose=False,
    )

    deriv = epochs_bip.get_data()[:, 0, :]  # zurück zu (n_epochs, n_samples)
    return deriv


def process_all_subjects(
    base_dir="/home/julia/Desktop/repositories/datasets/ANPHY/ANPHY_harmonized/npz",
    c3_subdir="C3",
    tp10_subdir="TP10",
    out_subdir="C3-TP10",
):
    base_dir = Path(base_dir)
    c3_dir = base_dir / c3_subdir
    tp10_dir = base_dir / tp10_subdir
    out_dir = base_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    c3_files = sorted(c3_dir.glob("*.npz"))
    print(f"{len(c3_files)} Dateien im C3-Ordner gefunden.")

    for c3_file in c3_files:
        tp10_file = tp10_dir / c3_file.name

        if not tp10_file.exists():
            print(f"✗ Kein passendes TP10-File für {c3_file.name}, überspringe.")
            continue

        try:
            deriv = compute_bipolar_reference_mne(c3_file, tp10_file)*1000000

            # Alle Keys/Metadaten aus der C3-Datei 1:1 übernehmen (fs, ch_label,
            # ch_label_orig, file_duration, epoch_duration, n_epochs, y, unit, ...)
            data_c3 = np.load(c3_file)
            out_dict = {key: data_c3[key] for key in data_c3.files}
            out_dict["ch_label"] = "C3-TP10"
            out_dict["ch_label_orig"] = "C3-TP10 (mne bipolar)"

            # Nur x wird durch die bipolare Ableitung ersetzt
            out_dict["x"] = deriv

            out_path = out_dir / c3_file.name
            np.savez(out_path, **out_dict)
            print(f"✓ {c3_file.stem}: shape={deriv.shape}")
        except (KeyError, ValueError) as e:
            print(f"✗ {c3_file.name}: {e}")


if __name__ == "__main__":
    process_all_subjects()