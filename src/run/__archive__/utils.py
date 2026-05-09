import os, sys

def get_pickle(pkl_path):
    """ 
    Accept a path string. 
    Return list of one files if the path lead to a file.
    Return a list of pickled file if the path lead to a folder.
    Raise Exception if the path does not exist.
    """
    pkl_path = os.fspath(pkl_path)
    abs_path = os.path.abspath(pkl_path)

    if os.path.isfile(abs_path):
        if not abs_path.endswith(".pkl"):
            raise ValueError(f"Path is a file but not a .pkl file: {abs_path}")
        return [abs_path]

    if os.path.isdir(abs_path):
        pickle_paths = sorted([
            os.path.join(abs_path, filename)
            for filename in os.listdir(abs_path)
            if filename.endswith(".pkl") and os.path.isfile(os.path.join(abs_path, filename))
        ])

        # Accept either "<name>" or "<name>/pickle_jar" directory layouts.
        if not pickle_paths:
            nested = os.path.join(abs_path, "pickle_jar")
            if os.path.isdir(nested):
                pickle_paths = sorted([
                    os.path.join(nested, filename)
                    for filename in os.listdir(nested)
                    if filename.endswith(".pkl") and os.path.isfile(os.path.join(nested, filename))
                ])

        if not pickle_paths:
            raise FileNotFoundError(f"No .pkl files found in directory: {abs_path}")
        return pickle_paths

    raise FileNotFoundError(f"Path does not exist: {abs_path}")
