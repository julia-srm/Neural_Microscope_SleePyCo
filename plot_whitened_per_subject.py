"""Plot whitened_psd_by_stage.png separately for every .npz recording in a folder.

Uses load_file/plot_whitened_psd from band_analysis.py; each recording is its own "group",
so the figure shows that subject's stage-mean PSD, aperiodic fit and whitened spectrum.
Usage: python plot_whitened_per_subject.py dset/all --out band_out/whitened_per_subject
       [--range 0.3 45]   (default: band_analysis.WHITENING_RANGE)
"""
import argparse, glob, os, re
import band_analysis as ba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="dset/all")
    ap.add_argument("--out", default="band_out/whitened_per_subject")
    ap.add_argument("--range", nargs=2, type=float, default=None, metavar=("FMIN", "FMAX"))
    a = ap.parse_args()
    if a.range:
        ba.WHITENING_RANGE = tuple(a.range)
    os.makedirs(a.out, exist_ok=True)

    for path in sorted(glob.glob(os.path.join(a.folder, "*.npz"))):
        name = re.sub(r"^[0-9a-f]{8}-\d+_", "", os.path.basename(path))[:-4]
        name = re.sub(r"( - fixed)? copy$", "", name)
        try:
            _, f, P, y = ba.load_file(path)
            psd = {(name, sn): [P[y == s].mean(0)] for s, sn in ba.STAGES.items() if (y == s).any()}
            stages = [sn for sn in ba.STAGES.values() if (name, sn) in psd]
            out = os.path.join(a.out, f"{name}_whitened_psd_by_stage.png")
            ba.plot_whitened_psd(f, psd, [name], stages, {name: ba.PALETTE[0]}, out)
            print(f"{name}: {len(y)} epochs, stages {stages} -> {out}")
        except Exception as e:
            print(f"{name}: FAILED ({e})")


if __name__ == "__main__":
    main()
