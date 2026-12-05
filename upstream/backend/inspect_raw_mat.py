import zipfile
from pathlib import Path
import scipy.io
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "data" / "DataHLBicL51Ions.zip"

with zipfile.ZipFile(ZIP_PATH, "r") as z:

    mats = [x for x in z.namelist() if x.lower().endswith(".mat")]

    print(f"\nFOUND {len(mats)} MAT FILES\n")

    for name in mats[:5]:

        print("=" * 90)
        print(name)

        # Read while ZIP is still open
        raw = z.read(name)

        tmp = ROOT / "results" / "_inspect.mat"
        tmp.write_bytes(raw)

        try:
            d = scipy.io.loadmat(
                tmp,
                squeeze_me=False,
                struct_as_record=False
            )

            print("\nVARIABLES:")

            for key, value in d.items():

                if key.startswith("__"):
                    continue

                print(
                    f"\n  {key}"
                    f"\n    type  = {type(value)}"
                    f"\n    shape = {getattr(value, 'shape', None)}"
                    f"\n    dtype = {getattr(value, 'dtype', None)}"
                )

                # MATLAB structs
                if hasattr(value, "dtype") and value.dtype.names:
                    print(
                        f"    FIELDS = {value.dtype.names}"
                    )

                # Object arrays
                if isinstance(value, np.ndarray):
                    if value.dtype == object:
                        print("    OBJECT ARRAY")

                        flat = value.flatten()

                        for i, item in enumerate(flat[:3]):
                            print(
                                f"      [{i}] "
                                f"type={type(item)} "
                                f"shape={getattr(item, 'shape', None)}"
                            )

        except Exception as e:
            print("\nERROR READING FILE:")
            print(e)

        print()

tmp.unlink(missing_ok=True)

print("\nDONE.")
