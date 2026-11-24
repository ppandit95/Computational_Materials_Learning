import h5py


def save_snapshot(filename, z, x_initial, x_final, parameters):
    """Save a Cahn-Hilliard simulation snapshot."""

    if not (z.shape == x_initial.shape == x_final.shape):
        raise ValueError("The input arrays are incompatible")

    with h5py.File(filename, "w") as f:

        mesh = f.create_group("mesh")
        mesh.create_dataset("z", data=z)

        fields = f.create_group("fields")
        fields.create_dataset("x_initial", data=x_initial)
        fields.create_dataset("x_final", data=x_final)

        for key, value in parameters.items():
            f.attrs[key] = value


def load_snapshot(filename):
    """Read coordinates, composition fields and metadata."""

    with h5py.File(filename, "r") as f:

        z = f["mesh/z"][:]

        x_initial = f["fields/x_initial"][:]
        x_final = f["fields/x_final"][:]

        parameters = dict(f.attrs)

    return z, x_initial, x_final, parameters
