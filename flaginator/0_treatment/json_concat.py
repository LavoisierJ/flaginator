"""
This code gathers all json files created by flaginator.py, concatenates them and saves the result in a single json file 
situated in the root directory for each month.
"""

from glob import glob
import awkward as ak


year = "2026"
month = "07"


flagged_events_file_list = sorted(glob(f"/sps/grand/jlavoisier/output/data_treatment/{year}/{month}/*/Flagged_events.json"))

flagged_events_conc = ak.Array([])

for i in range (len(flagged_events_file_list)):
    print(f"Reading {flagged_events_file_list[i].split('/')[-2]}...")
    with open(flagged_events_file_list[i], "rb") as f:
        try:
            flagged_events = ak.from_json(f)
        except:
            print(f"Error reading {flagged_events_file_list[i].split('/')[-2]}...")
            continue
    flagged_events_conc = ak.concatenate([flagged_events_conc, flagged_events])

output_path = f"/sps/grand/jlavoisier/output/data_treatment/{year}/{month}/Flagged_events_month.json"
ak.to_json(flagged_events_conc, output_path)