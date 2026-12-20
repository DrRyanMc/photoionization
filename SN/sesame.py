"""
Optional reader/interpolator for LANL SESAME EOS data (ascii2 format), used only as a cross-check
for the solver's default LTE EOS (SN.eos, Saha equilibrium). SESAME data are licensed to the user
personally and are never bundled with this repo: set the environment variable SESAME_PATH to the
path of a local .ascii2 file to enable it (see sesame_path()). Without SESAME_PATH, everything in
this module that needs the file is skipped/unavailable; the solver itself does not depend on it.
"""
import os

import numpy as np


def sesame_path():
    """Path from env var SESAME_PATH if set and the file exists, else None (data are never bundled)."""
    path = os.environ.get("SESAME_PATH")
    if path and os.path.isfile(path):
        return path
    return None


def read_table(path, material, table):
    """Stream `path` (a SESAME ascii2 file) line by line and return the Number_of_Words floats of
    the numeric table with the given material and table id, without loading the whole file into memory.
    Raises KeyError if no such (material, table) header is found."""
    with open(path, "r") as f:
        f.readline()  # "Version X.Y" line
        while True:
            header = f.readline()
            if not header:
                break
            parts = header.split()
            if len(parts) != 7:
                continue
            _flag, mat, tab, nwords, _d1, _d2, _ver = (int(p) for p in parts)
            is_comment = 100 <= tab <= 199 or 10100 <= tab <= 10199
            if mat == material and tab == table and not is_comment:
                words = []
                while len(words) < nwords:
                    words.extend(float(x) for x in f.readline().split())
                return np.array(words[:nwords])
            # skip this table's data without parsing it as floats
            if is_comment:
                chars = 0
                while chars < nwords:
                    line = f.readline()
                    if not line:
                        break
                    chars += len(line.rstrip("\n\r"))
            else:
                count = 0
                while count < nwords:
                    count += len(f.readline().split())
    raise KeyError((material, table))


class MeanIonizationTable:
    """Bilinear interpolant for a SESAME table 601 (Mean Ion Charge, Ziman conductivity model).

    Per SESAME_2025.pdf (LA-UR-25-26258 structure table, "Table 502-506, 601-605"), words are:
    NR, NT, log10(density [g/cm^3]) (NR values), log10(temperature [eV]) (NT values), then
    log10(Zbar) with the density index varying fastest (NT rows of NR values each).

    Attributes (native table grid/units):
        log_rho: log10(density [g/cm^3]), shape (nr,)
        log_T_eV: log10(temperature [eV]), shape (nt,)
        zbar: Zbar = 10**log10(Zbar), shape (nt, nr)
    """

    def __init__(self, log_rho, log_T_eV, log_zbar):
        self.log_rho = log_rho
        self.log_T_eV = log_T_eV
        self.zbar = 10.0**log_zbar
        self._log_zbar = log_zbar

    def __call__(self, rho_gcc, T_keV):
        """Bilinearly interpolate Zbar(rho [g/cm^3], T [keV]), clipped to the table's grid range."""
        log_rho = np.clip(np.log10(rho_gcc), self.log_rho[0], self.log_rho[-1])
        log_T = np.clip(np.log10(np.asarray(T_keV)*1.0e3), self.log_T_eV[0], self.log_T_eV[-1])
        i = np.clip(np.searchsorted(self.log_rho, log_rho) - 1, 0, self.log_rho.size - 2)
        j = np.clip(np.searchsorted(self.log_T_eV, log_T) - 1, 0, self.log_T_eV.size - 2)
        wr = (log_rho - self.log_rho[i])/(self.log_rho[i + 1] - self.log_rho[i])
        wt = (log_T - self.log_T_eV[j])/(self.log_T_eV[j + 1] - self.log_T_eV[j])
        z00, z01 = self._log_zbar[j, i], self._log_zbar[j, i + 1]
        z10, z11 = self._log_zbar[j + 1, i], self._log_zbar[j + 1, i + 1]
        log_z = (1 - wr)*(1 - wt)*z00 + wr*(1 - wt)*z01 + (1 - wr)*wt*z10 + wr*wt*z11
        return 10.0**log_z


def mean_ionization(path, material=25004):
    """Read table 601 for `material` (default 25004: nitrogen, G. Rinker 1987) and return a
    MeanIonizationTable callable as zbar(rho_gcc, T_keV)."""
    data = read_table(path, material, 601)
    nr, nt = int(round(data[0])), int(round(data[1]))
    log_rho = data[2:2 + nr]
    log_T_eV = data[2 + nr:2 + nr + nt]
    log_zbar = data[2 + nr + nt:2 + nr + nt + nr*nt].reshape(nt, nr)
    return MeanIonizationTable(log_rho, log_T_eV, log_zbar)
