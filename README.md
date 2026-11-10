# flaginator
Quick flagging of events with extraction of primary infos in json format.

json formats:
{
        "fname": str, name of the file
        "run_id": int, number of run
        "event_id": int, number of event
        "du_id": int, index of du
        "theta": float, zenith angle reconstructed with PWF in rad
        "phi": float, azimuth angle reconstructed with PWF in rad
        "x": float, x coordinate of the reconstructed with SWF in m
        "y": float, y coordinate of the reconstructed with SWF in m
        "z": float, z coordinate of the reconstructed with SWF in m
        "chi2_swf": float, chi2 of the SWF fit
        "chi2_adf": float, chi2 of the ADF fit
        "polar": list of float, polarization at each antenna
        "ref_sec": int, reference time in seconds
        "ref_ns": int, reference time in nanoseconds
        "trig_time_sec": list of float, trigger time in seconds for each antenna
        "trig_time_ns": list of float, trigger time in nanoseconds for each antenna
        "trace_X": list of list of int, X trace for each antenna
        "trace_Y": list of list of int, Y trace for each antenna
        "trace_Z": list of list of int, Z trace for each antenna
    }

Main function : flaginator/0_treatment/flaginator.py