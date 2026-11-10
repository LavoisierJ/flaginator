"""
Applies the ADF cut to the events selected by the flaginator.
"""

import grand.dataio.data_handling as dh
import grand.analysis.fitting as fit
import grand.analysis.signals.extraction as ext
import grand.analysis.constants as cons
import grand.analysis.geom as geom
from grand import Geodetic

from flaginator import basics
import flaginator.basics.save_figs as sf

import numpy as np
import awkward as ak


year = "2026"
month = "03"
adf_cut = 25

flagged_events = ak.from_json(f"/sps/grand/jlavoisier/output/data_treatment/{year}/{month}/Flagged_events_month.json")

passed_adf_cut = (flagged_events["chi2_adf"] < adf_cut)
CRC_events = flagged_events[passed_adf_cut]

ak.to_json(CRC_events, f"/sps/grand/jlavoisier/output/data_treatment/{year}/{month}/CRC_events_month.json")