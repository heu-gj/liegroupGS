"""Rebuild visual matches in a disposable directory and test edge isolation."""
from pathlib import Path
import contextlib
import io
import tempfile
from unittest.mock import patch
import numpy as np
from . import matches
from .paths import R,W,write


def main():
    with tempfile.TemporaryDirectory(dir=W) as td:
        with patch.multiple(matches,W=Path(td),R=Path(td)),contextlib.redirect_stdout(io.StringIO()):
            matches.main()
        old=np.load(W/'matches.npz')
        new=np.load(Path(td)/'matches.npz')
        for key in old.files:
            np.testing.assert_array_equal(old[key],new[key])
        edge=old['m'][:,0]*210+old['m'][:,1]
        held=old['held']
        assert not set(edge[held])&set(edge[~held])
        assert len(edge)>50000
        write(R/'matches_test.json',{'identical_arrays':old.files,'disjoint_edges':True,'rows':len(edge)})
        print('match replay OK',len(edge))


if __name__=='__main__':
    main()
