# works on branch dev_marion of grand

import grand.dataio.data_handling as dh
import grand.analysis.fitting as fit
import grand.analysis.signals.extraction as ext

import numpy as np
import awkward as ak
import os
import sys
import warnings
from scipy.signal import hilbert
from scipy.optimize import differential_evolution


import sqlite3
import argparse

from grand import ECEF, Geodetic, GRANDCS, LTP



# ---------------------- Constants ----------------------

c_light = 299792458.0 # in m/s, the speed of light in vacuum
c_air = c_light/1.0003 # in m/s, the speed of light in air at sea level
coord_DAQ = Geodetic(latitude=40.99434, longitude=93.94177, height=1262)
coord_origin = coord_DAQ
sigma_time_antennas = 5 # in ns, timing error of antennas
magnetic_field = np.array([26579.3, +34.0, - 50127.7])/np.linalg.norm(np.array([26579.3, +34.0, - 50127.7]))

antenna_path = '/pbs/home/j/jlavoisier/flaginator/flaginator/basics/list_antennas_GP80_xyz_origin_0_rtk.txt'

nb_points_trace = 512
# ---------------------- Cuts conditions ------------------

# Zenith
zenith_apply = True
theta_min = 60 * np.pi / 180 # minimal zenith angle in radiants
theta_max = 88 * np.pi / 180 # maximal zenith angle in radiants

# Cluster
cluster_apply = True
cluster_time_window = 5 # the time window taken for the clustering in seconds
cluster_space_window = 5 * np.pi / 180 # the angle window taken for the clustering in radiants

# Polarization
polarization_apply = True
pol_cut = 0.25 # maximal value of the scalar product between B_geo and the

# Delay plots SWF
chi2_SWF_apply = True
chi2_max_cut = 1e3 # maximal value of chi2 for the SWF reconstruction

# chi2 ADF
chi2_ADF_apply = True
chi2_ADF_max_cut = 1e3 # maximal value of chi2 for the ADF reconstruction

# ---------------------- Polarization ------------------

def polarization(list_trace,
                 magnetic_field
                 ) :
    """
    Entries:
        trace : shape (3, 1024) trace of the antenna in voltage
        magnetic_field : shape (3,) magnetic field vector at the location of the antenna
    Output:
        polarization of one triggered antenna
    """

    # for v in range(3):
    #     list_trace[v] = list_trace[v] - np.mean(list_trace[v][nb_points_trace//2:]) # remove the mean of the last half of the trace to remove the noise

    voltage_norm = np.sqrt((list_trace[0])**2 + (list_trace[1])**2 + (list_trace[2])**2)

    volt_pulse = np.argwhere(voltage_norm > 3*np.mean(voltage_norm[nb_points_trace//2:]))
    voltpulse = np.full(nb_points_trace, False)
    if len(volt_pulse) != 0 :
        voltpulse[np.int32(volt_pulse[0][0]):np.int32(volt_pulse[-1][0])] = True
    
    V_vect = np.zeros(3)
    # print(np.sum(pulse))
    if np.sum(voltpulse) > 1 :
        for k in range(3) :
            V_vect[k] = np.max(list_trace[k][voltpulse]) - np.min(list_trace[k][voltpulse])
            e_vect = V_vect / np.sqrt(np.sum(V_vect**2)) # Unitary vector in the direction of V
            scalar_product = np.dot(magnetic_field, e_vect)
    else :
        scalar_product = 2

    return(scalar_product)


# ------------------------ Coordinates conversion -----------------------

def get_DU_coord(lat, long, alt, obstime, origin=coord_origin):
    # From GPS to Cartisian coordinates
    geod = Geodetic(latitude=lat, longitude=long, height=alt)
    gcs = GRANDCS(geod, obstime=obstime, location=origin)
    return gcs

# -------------------------------------------------------------

def causal_antennas(file_root,
                    entry_index,
                    list_antennas_xyz) :
    file_root.tadc.get_entry(entry_index)
    file_root.trawvoltage.get_entry(entry_index)

    time_seconds = np.array(file_root.tadc.du_seconds)
    time_nanoseconds = np.array(file_root.tadc.du_nanoseconds)

    du_id_events = file_root.tadc.du_id
    du_id_events_index = np.array([[i, du_id_events[i]] for i in range(len(du_id_events))])

    # Check for empty antennas, if there is, delete them from the time arrays and the du_id_events array
    if 0 in time_seconds :
        index_empty = np.where(time_seconds == 0)[0]
        time_seconds = np.delete(time_seconds, index_empty)
        time_nanoseconds = np.delete(time_nanoseconds, index_empty)
        du_id_events = np.delete(du_id_events, index_empty)
        du_id_events_index = np.delete(du_id_events_index, index_empty, axis=0)

    du_trigg, idx, dupp_du = np.unique(du_id_events, 
                                  return_index=True, 
                                  return_counts=True
                                  )
    du_trigg, dupp_du = du_trigg[np.argsort(idx)], dupp_du[np.argsort(idx)]

    if np.sum(dupp_du) == len(du_trigg) :
        return np.arange(len(du_trigg))
    du_id_dupp_trigg = du_trigg[dupp_du != 1]
    du_id_once_trigg = du_trigg[dupp_du == 1]

    # Time reference is the minimum time in the event
    time_seconds0 = time_seconds - np.min(time_seconds)
    time_nanoseconds0 = time_nanoseconds - time_nanoseconds[np.argmin(time_seconds)]
    time_trigger0 = time_seconds0 + time_nanoseconds0 / 1e9

    # Create an array to store the indices of causal antennas
    causal_du_indices = np.array([], dtype=int)

    # Appending to causal_du_indices the indices of antennas triggered only once
    for k in range(len(du_id_once_trigg)) :
        antenna_index = np.where(du_id_events == du_id_once_trigg[k])[0][0]
        causal_du_indices =  np.append(causal_du_indices, antenna_index)

    # Time stamps of antennas triggered only once
    time_stamp_du_once = time_trigger0[[np.where(du_id_events == du_id_once_trigg[j])[0][0] for j in range(len(du_id_once_trigg))]]

    # Loop over all DUs triggered multiple times
    for du_id in du_id_dupp_trigg :
        list_index = du_id_events_index[du_id_events_index[:,1] == du_id]
        list_times_i = time_trigger0[list_index[:,0]]
        time_diff_sum = np.zeros(len(list_times_i))
        mask_pair_antennas_causal = np.full(len(list_times_i), True, dtype=bool) # check if antennas are causal with each other (if they are not, they will be removed from the list of causal antennas)
        position_du_i = list_antennas_xyz[list_antennas_xyz[:,0] == du_id, 1:4][0]
        
        # Loop over all times this DU was triggered
        for i in range(len(list_times_i)) :
            # Loop over all DUs triggered once
            for j in range(len(time_stamp_du_once)) :
                position_du_j = list_antennas_xyz[list_antennas_xyz[:,0] == du_id_once_trigg[j], 1:4][0]
                dist_i_j = np.linalg.norm(position_du_i - position_du_j)
                # The causal antenna should minimize the sum of |t_i - t_j| - d_ij/c
                time_diff_j = np.abs(time_stamp_du_once[j] - list_times_i[i]) - (dist_i_j / c_air)
                mask_pair_antennas_causal[i] &= (time_diff_j < 0) # if time_diff_j is positive, the two antennas cannot be causal with each other
                time_diff_sum[i] += time_diff_j
                
        if not np.any(mask_pair_antennas_causal) : # if no antenna is causal with any of the antennas triggered once, we cannot determine which one is the causal antenna, so we skip this DU
            continue
        
        antenna_index_min = list_index[mask_pair_antennas_causal][np.argmin(time_diff_sum[mask_pair_antennas_causal]),0]
        causal_du_indices = np.append(causal_du_indices, antenna_index_min)
    
    return causal_du_indices

# ---------------------- Time of triggering in the trace -----------------------

def trigger_time_in_trace(list_trace
                          ):
    """
    Entry:
        list_trace : shape (3, 1024) trace of the antenna in adc
    Output:
        peaktime : time of the peak in the trace (in ns)
    """
    t = np.arange(0, nb_points_trace*2, 2)
    Emodulus = np.sqrt(list_trace[0]**2+list_trace[1]**2+list_trace[2]**2)
    hilbert_amp = np.abs(hilbert(Emodulus))
    peaktime = t[np.int32(np.argmax(hilbert_amp))]

    return(peaktime)

# ------------------------------ Treatment ---------------------------------

def treat_one_event(fname,
                    root_file_CD,
                    index,
                    list_antennas_xyz,
                    write_path
                    ) :
    """
    Entries :
        root_file_CD : the root file being studied
        index : root index of the event studied
    Output :
        True if the event is to be flagged
        False otherwise
        along with info of event
    """
    nb_events = root_file_CD.tadc.get_entries()

    root_file_CD.trawvoltage.get_entry(index)
    root_file_CD.tadc.get_entry(index)
    
    list_ant_indices = causal_antennas(root_file_CD, 
                                        index,
                                        list_antennas_xyz
                                        )
    n_ant = len(list_ant_indices)

    if n_ant < 5 :
        raise ValueError("Not enough antennas in the event")
    
    
    print("\n------------------ Event ", index, "/", nb_events-1, " ------------------")
    print("Number of antennas in the event: ", n_ant, root_file_CD.tadc.du_id)
    list_traces = np.zeros((n_ant, 3, nb_points_trace), dtype=np.int64)

    # list_antenna_positions = np.zeros((n_ant, 3), dtype=np.float32)
    list_antenna_pos_cartesian = np.zeros((n_ant, 3), dtype=np.float32)
    list_trigger_time_seconds = np.zeros(n_ant)
    list_trigger_time_nanoseconds = np.zeros(n_ant)
    list_du_id = np.zeros(n_ant)

    # Store the traces and the time of trigger of each antenna to use them later
    for i in range(n_ant) :
        # Trace storage in voltage
        try :
            for j in range(3) :
                list_traces[i][j] = root_file_CD.trawvoltage.trace_ch[int(list_ant_indices[i])][int(j+1)]
        except IndexError:
            print(f"Error occurred while accessing trace for antenna {i}")

        du_id = root_file_CD.tadc.du_id[int(list_ant_indices[i])]
        list_du_id = np.append(list_du_id, du_id)
            
        # Position of each antenna
        list_antenna_pos_cartesian[i] = list_antennas_xyz[list_antennas_xyz[:,0] == du_id][0,1:4]

        # list_antenna_positions[i][0] = root_file_CD.trawvoltage.gps_lat[int(list_ant_indices[i])]
        # list_antenna_positions[i][1] = root_file_CD.trawvoltage.gps_long[int(list_ant_indices[i])]
        # list_antenna_positions[i][2] = root_file_CD.trawvoltage.gps_alt[int(list_ant_indices[i])]

        # Time of triggering of antennas
        # For more precision, add the timing of highest amplitude
        peaktime = trigger_time_in_trace(list_traces[i])

        list_trigger_time_nanoseconds[i] = root_file_CD.tadc.du_nanoseconds[int(list_ant_indices[i])] + peaktime
        list_trigger_time_seconds[i] = root_file_CD.tadc.du_seconds[int(list_ant_indices[i])]

    argmin_time_trigger = np.argmin(list_trigger_time_seconds)
    ref_sec = np.min(list_trigger_time_seconds)
    ref_ns = list_trigger_time_nanoseconds[argmin_time_trigger]
    list_trigger_time_seconds = list_trigger_time_seconds - ref_sec
    list_trigger_time_nanoseconds = list_trigger_time_nanoseconds - ref_ns

    list_trigger_time = list_trigger_time_seconds + list_trigger_time_nanoseconds / 1e9
    # ---------------------------------------------------------
    # Beginning parameters measurement

    theta, phi = fit.PWF_semianalytical(list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    # sigma=5
                                    )

    theta_swf_rad, phi_swf_rad, r_xmax, t_s = fit.recons_swf(theta, phi, 
                                                             list_trigger_time, 
                                                             list_antenna_pos_cartesian, 
                                                             sigma = 5e-9)
    Xsource = fit.compute_Xsource_cartesian_coords(theta_swf_rad, phi_swf_rad, r_xmax)


    chi2_swf_reduced = fit.SWF_loss(theta_swf_rad, 
                                    phi_swf_rad, 
                                    r_xmax, t_s, 
                                    list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    sigma=5e-9)/(len(list_trigger_time) - 4)

    
    ADC_traces_list = []
    for v in list_traces:
        ADC_traces_list.append(ext.convert_voltage_to_ADC(v, channels=[0,1,2])) #now only the 3 channels are stored
    ADC_traces = np.array(ADC_traces_list)

    list_peak_amps = np.array([ext.get_peak_amplitude(ADC_traces[i], channels=[0,1,2])
                          for i in range(len(list_trigger_time))])
    theta_adf, phi_adf, delta_omega, scaling_factor = fit.recons_ADF(theta, phi, 
                                                                     list_peak_amps, 
                                                                     list_antenna_pos_cartesian, 
                                                                     Xsource[0]
                                                                     )
    best_params = theta_adf, phi_adf, delta_omega, scaling_factor
    chi2_adf_reduced = fit.ADF_loss(best_params, 
                                    list_peak_amps, 
                                    list_antenna_pos_cartesian, 
                                    Xsource[0])/(len(list_trigger_time) - 4)
    

    polar_event = np.zeros(n_ant)

    for i in range(n_ant) :
        polar_event[i] = polarization(list_traces[i], magnetic_field)

    med_polar = np.median(polar_event[polar_event < 2])

    time_event = list_trigger_time[0]

    # -------------------------
    run_id = fname.split("/")[-1].split("_")[3]
    event = {
        "fname": fname,
        "run_id": run_id,
        "event_id": index,
        "du_id": np.int32(list_du_id),
        "theta": theta,
        "phi": phi,
        "x": Xsource[0][0],
        "y": Xsource[0][1],
        "z": Xsource[0][2],
        "chi2_swf": chi2_swf_reduced,
        "chi2_adf": chi2_adf_reduced,
        "polar": polar_event,
        "ref_sec": int(ref_sec),
        "ref_ns": int(ref_ns),
        "trig_time_sec": list_trigger_time_seconds,
        "trig_time_ns": list_trigger_time_nanoseconds,
        "trace_X": list_traces[:,0],
        "trace_Y": list_traces[:,1],
        "trace_Z": list_traces[:,2]
    }

    print('PWF reconstruction done.', theta*180/np.pi, phi*180/np.pi)
    print('SWF reconstruction done.', Xsource[0])
    print('Chi2 delay SWF calculated.', chi2_swf_reduced)
    print('Chi2 delay ADF calculated.', chi2_adf_reduced)
    # ak.to_json(ak.Array([event]), f"{write_path}/event_{index}.json")

    return(time_event, np.array([theta, phi]), chi2_swf_reduced, chi2_adf_reduced, med_polar, ak.Array([event]))




def flaginator_all_events(fname,
                            file_root, 
                            write_path,
                            verbose=False) :
    """
    Entries:
        fname: root file name for book keeping
        file_root: open root file to be analyzed
        write_path: path for writing 
    Output:
        Returns the flagged events and records the info of all events in a json file
        Flaggs the events that pass the 4 following cuts:
            - Zenith cut
            - Clustering algorithm
            - Polarization cut
            - Chi2 cut SWF
        see cut conditions at beginning of file
    """

    list_antennas_xyz = np.loadtxt(antenna_path, dtype=np.float32)

    med_polar = np.array([])
    chi2_SWF_list = np.array([])
    theta_list = np.array([])
    phi_list = np.array([])
    time_list = np.array([])

    indices_valid_events = np.array([])
    record_events = ak.Array([])

    nb_events = file_root.tadc.get_entries()


    for i in range(nb_events):
        try :
            time_event, (theta, phi), chi2_SWF, chi2_ADF, med_pol, json_event = treat_one_event(fname,
                                                                          file_root, 
                                                                          i, 
                                                                          list_antennas_xyz,
                                                                          write_path)
            indices_valid_events = np.append(indices_valid_events, i)
            time_list = np.append(time_list, time_event)
            theta_list = np.append(theta_list, theta)
            phi_list = np.append(phi_list, phi)
            chi2_SWF_list = np.append(chi2_SWF_list, chi2_SWF)
            chi2_ADF_list = np.append(chi2_ADF_list, chi2_ADF)
            med_polar = np.append(med_polar, med_pol)
            record_events = ak.concatenate([record_events, json_event])
        except Exception as e:
            warnings.warn(f"Event {i} could not be treated: {e}")
            continue


    # Difference with the previous version: we store all events in a json file, not only the flagged ones, to be able to check the cuts later
    ak.to_json(record_events, f"{write_path}/All_events.json")


    nb_coinc = len(indices_valid_events)

    # ---------------- Zenith cut -----------------------
    pass_zenith = ((theta_list >= theta_min) & (theta_list <= theta_max))

    # ---------------- Cluster cut -----------------------
    mask_cluster = np.full((3, nb_coinc), False)
    pass_cluster = np.zeros(nb_coinc, dtype=np.int32)

    for i in range(nb_coinc) :
        mask_cluster[0] = (np.abs(time_list - time_list[i]) <= cluster_time_window)
        mask_cluster[1] = (np.abs(phi_list - phi_list[i]) <= cluster_space_window)
        mask_cluster[2] = (np.abs(theta_list - theta_list[i]) <= cluster_space_window)
        
        mask_tot = np.all(mask_cluster, axis=0)

        if np.sum(mask_tot) < 2 :
            pass_cluster[i] = 1 # 0 -> in a cluster; 1 -> loner (which we want !)
    
    # ---------------- Polarization cut -----------------------
    pass_polarization = ((med_polar <= pol_cut))

    # ---------------- Chi2 cut SWF -----------------------
    pass_chi2_SWF = ((chi2_SWF_list <= chi2_max_cut))

    # ---------------- Chi2 cut ADF -----------------------
    pass_chi2_ADF = ((chi2_ADF_list <= chi2_ADF_max_cut))

    # -------------- Verbose --------------

    if verbose:
        print(f"Total number of events: {nb_coinc}")
        print(f"Events passing zenith cut: {indices_valid_events[pass_zenith]}")
        print(f"Events passing cluster cut: {indices_valid_events[np.bool(pass_cluster)]}")
        print(f"Events passing polarization cut: {indices_valid_events[pass_polarization]}")
        print(f"Events passing chi2 cut SWF: {indices_valid_events[pass_chi2_SWF]}")
        print(f"Events passing chi2 cut ADF: {indices_valid_events[pass_chi2_ADF]}")
    # -------------- Select the events passing all cuts ------------

    flagged_events = np.logical_and(pass_zenith, 
                                     np.logical_and(pass_cluster, 
                                                    np.logical_and(pass_polarization, np.logical_and(pass_chi2_SWF, 
                                                                                                     pass_chi2_ADF))
                                                    )
                                    )
    

    number_event_cut = np.zeros(7)
    number_event_cut[0] = nb_coinc
    number_event_cut[1] = np.sum(pass_zenith)
    number_event_cut[2] = np.sum(pass_cluster)
    number_event_cut[3] = np.sum(pass_polarization)
    number_event_cut[4] = np.sum(pass_chi2_SWF)
    number_event_cut[5] = np.sum(pass_chi2_ADF)
    number_event_cut[6] = np.sum(flagged_events)
    np.save(f'{write_path}/number_event_cut.npy', number_event_cut)

    return(record_events[flagged_events])


# ---------------------------------------------------------------------
# once you have a lots of events flagged, get all info of said events
def return_info_event(fname,
                      file_root, 
                      index) :
    """
    Entries:
        fname: name of the root file
        file_root: open root file to be analyzed
        index: index of the event in the root file
    Output:
        file name     -> string
        run_id        -> int
        event_id      -> int  
        [du_id]       -> [int]
        theta         -> float
        phi           -> float
        x             -> float
        y             -> float
        z             -> float
        chi2          -> float
        [polar]       -> [float]  par du
        ref_sec       -> int
        ref_ns        -> int
        [trig_time]   -> [int]    par du
        [[trace X]]   -> [[float]]  par du
        [[trace Y]]   -> [[float]]  par du
        [[trace Z]]   -> [[float]]  par du

        We write another funcion to return info of one selected event, rather than keeping the info got earlier (in treat_one_event)
        because we want to avoid storing too much data in memory at once, since we don't have that many event flagged in one root file.
    """

    run_id = fname.split("/")[-1].split("_")[3]

    file_root.tadc.get_entry(index)

    list_antennas_xyz = np.loadtxt(antenna_path, dtype=np.float32)

    index_du = causal_antennas(file_root, index, list_antennas_xyz)
    n_ant = len(index_du)
    du_id = np.array([])

    list_traces = np.zeros((n_ant, 3, nb_points_trace), dtype=np.int64)

    # list_antenna_positions = np.zeros((n_ant, 3), dtype=np.float32)
    list_antenna_pos_cartesian = np.zeros((n_ant, 3), dtype=np.float32)
    list_trigger_time_seconds = np.zeros(n_ant)
    list_trigger_time_nanoseconds = np.zeros(n_ant)

    # Store the traces and the time of trigger of each antenna to use them later
    for i in range(n_ant) :
        # Trace storage in voltage
        for j in range(3) :
            list_traces[i][j] = file_root.trawvoltage.trace_ch[int(index_du[i])][j+1]

        du_id = np.append(du_id, file_root.tadc.du_id[int(index_du[i])])
        # Position of each antenna
        list_antenna_pos_cartesian[i] = list_antennas_xyz[list_antennas_xyz[:,0] == du_id[int(index_du[i])], 1:4][0]

        # list_antenna_positions[i][0] = file_root.trawvoltage.gps_lat[index_du[i]]
        # list_antenna_positions[i][1] = file_root.trawvoltage.gps_long[index_du[i]]
        # list_antenna_positions[i][2] = file_root.trawvoltage.gps_alt[index_du[i]]

        # Time of triggering of antennas
        # For more precision, add the timing of highest amplitude
        peaktime = trigger_time_in_trace(list_traces[i])

        list_trigger_time_nanoseconds[i] = file_root.tadc.du_nanoseconds[int(index_du[i])] + peaktime
        list_trigger_time_seconds[i] = file_root.tadc.du_seconds[int(index_du[i])]

    argmin_time_trigger = np.argmin(list_trigger_time_seconds)
    ref_sec = np.min(list_trigger_time_seconds)
    ref_ns = list_trigger_time_nanoseconds[argmin_time_trigger]
    list_trigger_time_seconds_0 = list_trigger_time_seconds - ref_sec
    list_trigger_time_nanoseconds_0 = list_trigger_time_nanoseconds - ref_ns

    list_trigger_time = list_trigger_time_seconds_0 + list_trigger_time_nanoseconds_0 / 1e9
    theta, phi = fit.PWF_semianalytical(list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    # sigma=5
                                    )

    theta_swf_rad, phi_swf_rad, r_xmax, t_s = fit.recons_swf(theta, phi, 
                                                             list_trigger_time, 
                                                             list_antenna_pos_cartesian, 
                                                             sigma = 5e-9)
    Xsource = fit.compute_Xsource_cartesian_coords(theta_swf_rad, phi_swf_rad, r_xmax)
    SWF_coord = Xsource[0]

    chi2_swf_reduced = fit.SWF_loss(theta_swf_rad, 
                                    phi_swf_rad, 
                                    r_xmax, t_s, 
                                    list_antenna_pos_cartesian, 
                                    list_trigger_time, 
                                    sigma=5e-9)/(len(list_trigger_time) - 4)

    ADC_traces_list = []
    for v in list_traces:
        ADC_traces_list.append(ext.convert_voltage_to_ADC(v, channels=[0,1,2])) #now only the 3 channels are stored
    ADC_traces = np.array(ADC_traces_list)

    list_peak_amps = np.array([ext.get_peak_amplitude(ADC_traces[i], channels=[0,1,2])
                          for i in range(len(list_trigger_time))])
    theta_adf, phi_adf, delta_omega, scaling_factor = fit.recons_ADF(theta, phi, 
                                                                     list_peak_amps, 
                                                                     list_antenna_pos_cartesian, 
                                                                     Xsource[0]
                                                                     )
    best_params = theta_adf, phi_adf, delta_omega, scaling_factor
    chi2_adf_reduced = fit.ADF_loss(best_params, 
                                    list_peak_amps, 
                                    list_antenna_pos_cartesian, 
                                    Xsource[0])/(len(list_trigger_time) - 4)


    polar_event = np.zeros(n_ant)
    for i in range(n_ant) :
        polar_event[i] = polarization(list_traces[i], magnetic_field)
    

    return(fname,
           run_id[3:],
           index,
           np.int32(du_id),
           theta,
           phi,
           SWF_coord[0],
           SWF_coord[1],
           SWF_coord[2],
           chi2_swf_reduced,
           chi2_adf_reduced,
           polar_event,
           ref_sec,
           ref_ns,
           list_trigger_time_seconds_0.astype(np.int32),
           list_trigger_time_nanoseconds_0.astype(np.int32),
           list_traces[:,0,:].astype(np.int16),
           list_traces[:,1,:].astype(np.int16),
           list_traces[:,2,:].astype(np.int16)
           )



# if __name__ == "__main__" :
file = sys.argv[1]


fname = file.split('/')[-1]
date = fname.split('_')[1] + '_' + fname.split('_')[2]
year = date[0:4]
month = date[4:6]

write_path = f'/sps/grand/jlavoisier/output/data_treatment/{year}/{month}/{fname}'
os.makedirs(write_path, exist_ok=True)

file_root = dh.DataFile(file)

flagged_events = flaginator_all_events(file.split('/')[-1],
                                    file_root,
                                    write_path,
                                    verbose=True
                                    )

    
    
ak.to_json(flagged_events, f"{write_path}/Flagged_events.json")

