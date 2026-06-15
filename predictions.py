import sys
import os
import re
import json
import csv
import random
import argparse
import time
import datetime
 
import numpy as np
import matplotlib.pyplot as plt
import sund
from scipy.stats import chi2
from scipy.optimize import Bounds
from scipy.optimize import differential_evolution, dual_annealing
from scipy.stats import qmc
 
 
from json import JSONEncoder
class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)
 
 
# -- Model ---------------------------------------------------------------------
 
def load_and_process_data(data):
    with open(data, "r") as f:
        all_data = json.load(f)
    return all_data
 
def install_and_load_model():
    sund.install_model("model_v4_8.txt")
    model = sund.load_model("model_v4_8")
    return model
 
def create_activities(model, data):
    act = {}
    for group in data:
        act[group] = sund.Activity(time_unit=model.time_unit)
        if group == "Disease onset at age 50":
            act[group].add_output(type="constant", name="Healthy", f=1)
            act[group].add_output(type="constant", name="time_onset", t=30, f=30)
        elif group == "Disease onset at age 60": 
            act[group].add_output(type="constant", name="Healthy", f=1)
            act[group].add_output(type="constant", name="time_onset", t=40, f=40)
        elif group == "Disease onset at age 70":
            act[group].add_output(type="constant", name="Healthy", f=1)
            act[group].add_output(type="constant", name="time_onset", t=50, f=50)
    return act
 
def create_simulation_object(model, data, act):
    simulations = {}
    for group in data.keys():
        sim = sund.Simulation(
            models=model,
            activities=act[group],
            time_unit="y"
        )
        simulations[group] = sim
    return simulations
 
def simulate_steady_state(sim, params):
    """Run to steady state and return the resulting state values."""
    steady_state_params = params.copy()
    steady_state_index = sim.parameter_names.index("steady_state")
    steady_state_params[steady_state_index] = 0
 
    initial_values = [22, 4, 0, 0, 0, 0, 6.2]
    steady_state_time_vector = np.linspace(0, 100, 100)
 
    sim.simulate(
        time_vector=steady_state_time_vector,
        parameter_values=steady_state_params,
        state_values=initial_values
    )
    return sim
 
def compute_fixed_ics(simulations, optimize_parameters, constant_parameters):

    with open("best_params.json", "r") as fh:
        best_params = np.array(json.load(fh)["x"])
 
    best_param_dict = dict(zip(optimize_parameters, best_params))
    full_best = best_param_dict.copy()
    full_best.update(constant_parameters)
 
    fixed_ics = {}
    for k_exp, sim in simulations.items():
        full_best_array = np.array([full_best[name] for name in sim.parameter_names])
        full_best_array = parameter_swapping(sim, full_best_array, optimize_parameters, k_exp)
        sim.reset_states()
        simulate_steady_state(sim, full_best_array)
        fixed_ics[k_exp] = sim.state_values.copy()
 
    return fixed_ics
 
def model_simulation(sim, params, data, ic):
    time_points = np.arange(10, 90, 0.1)
    sim.simulate(
        time_vector=time_points,
        parameter_values=params,
        state_values=ic
    )
    return sim
 
 
# -- Plotting ------------------------------------------------------------------
 
def plot_data(data, state):
    """Plot experimental data points with error bars."""
    if state not in data:
        return

    x = np.array(data[state]["Age"])
    y = np.array(data[state]["Mean"])
    yerr = np.array(data[state]["SEM"])

    mask = x >= 25
    x, y, yerr = x[mask], y[mask], yerr[mask]

    plt.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o",               
        markersize=5,
        linestyle="None",       
        capsize=4,
        color="orange",
        ecolor="orange"
    )


def plot_simulation(sim, state):
    """Plot simulation line with visible markers."""
    idx = sim.feature_names.index(state)

    x = np.array(sim.time_vector)
    y = np.array(sim.feature_values[:, idx])

    mask = x >= 25
    x, y = x[mask], y[mask]

    plt.plot(
        x,
        y,
        linestyle="-",
        linewidth=2,            
        color="tab:blue"
    )

    plt.ylim(y.min() * 0.8, y.max() * 1.2)


def plot_uncertainty(UC_data, group, state):
    """Plot uncertainty band."""
    if group in UC_data and state in UC_data[group]:
        time_uc = np.array(UC_data[group][state]["Age"])
        y_max = np.array(UC_data[group][state]["Max"])
        y_min = np.array(UC_data[group][state]["Min"])

        mask = time_uc >= 25
        time_uc, y_max, y_min = (
            time_uc[mask],
            y_max[mask],
            y_min[mask],
        )

        plt.fill_between(
            time_uc,
            y_min,
            y_max,
            color="orange",
            alpha=0.3
        )


def plot_all(simulations,
             all_data,
             params,
             optimize_parameters,
             fixed_ics,
             uncertainty):

    output_dir = "plots_combined"
    os.makedirs(output_dir, exist_ok=True)

    # ---------------------------------------------------------
    # Load uncertainty data
    # ---------------------------------------------------------
    UC_data = None

    if uncertainty:
        with open("results/model_v4_8/UC/UC_PPL.json", "r") as f:
            UC_data = json.load(f)

    # ---------------------------------------------------------
    # Run all simulations first
    # ---------------------------------------------------------
    model_results = {}

    for group in simulations.keys():

        sim = simulations[group]
        data = all_data[group]

        sim.reset_states()

        params_group = parameter_swapping(
            sim,
            params,
            optimize_parameters,
            group
        )

        model_sim = model_simulation(
            sim,
            params_group,
            data,
            fixed_ics[group]
        )

        model_results[group] = model_sim

    # ---------------------------------------------------------
    # Get feature names from first simulation
    # ---------------------------------------------------------
    first_group = list(model_results.keys())[0]

    feature_names = model_results[first_group].feature_names
    feature_units = model_results[first_group].feature_units

    # ---------------------------------------------------------
    # Colors for groups
    # ---------------------------------------------------------
    colors = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red",
        "tab:purple",
    ]

    # ---------------------------------------------------------
    # Create one figure per state
    # ---------------------------------------------------------
    for state, unit in zip(feature_names, feature_units):

        plt.figure(figsize=(7, 5))

        global_ymin = []
        global_ymax = []
        all_times = []

        # -----------------------------------------------------
        # Plot all groups on same graph
        # -----------------------------------------------------
        for i, group in enumerate(simulations.keys()):

            color = colors[i % len(colors)]

            model_sim = model_results[group]
            data = all_data[group]

            # -------------------------------------------------
            # Simulation
            # -------------------------------------------------
            idx = model_sim.feature_names.index(state)

            x = np.array(model_sim.time_vector)
            y = np.array(model_sim.feature_values[:, idx])

            mask = x >= 25

            x_sim = x[mask]
            y_sim = y[mask]

            plt.plot(
                x_sim,
                y_sim,
                linewidth=2,
                color=color,
                label=group
            )

            global_ymin.append(np.min(y_sim))
            global_ymax.append(np.max(y_sim))

            # -------------------------------------------------
            # Experimental data
            # -------------------------------------------------
            if state in data:

                x_d = np.array(data[state]["Age"])
                y_d = np.array(data[state]["Mean"])
                yerr_d = np.array(data[state]["SEM"])

                mask_d = x_d >= 25

                x_d = x_d[mask_d]
                y_d = y_d[mask_d]
                yerr_d = yerr_d[mask_d]

                plt.errorbar(
                    x_d,
                    y_d,
                    yerr=yerr_d,
                    fmt="o",
                    markersize=5,
                    linestyle="None",
                    capsize=4,
                    color=color,
                    ecolor=color
                )

                all_times.extend(x_d)

            # -------------------------------------------------
            # Uncertainty band
            # -------------------------------------------------
            if (
                uncertainty
                and UC_data is not None
                and group in UC_data
                and state in UC_data[group]
            ):

                time_uc = np.array(
                    UC_data[group][state]["Age"]
                )

                y_max = np.array(
                    UC_data[group][state]["Max"]
                )

                y_min = np.array(
                    UC_data[group][state]["Min"]
                )

                mask_uc = time_uc >= 25

                time_uc = time_uc[mask_uc]
                y_max = y_max[mask_uc]
                y_min = y_min[mask_uc]

                plt.fill_between(
                    time_uc,
                    y_min,
                    y_max,
                    color=color,
                    alpha=0.2
                )

        # -----------------------------------------------------
        # Formatting
        # -----------------------------------------------------
        if all_times:
            plt.xlim(25, max(all_times) + 15)

        if global_ymin and global_ymax:
            plt.ylim(
                min(global_ymin) * 0.8,
                max(global_ymax) * 1.2
            )

        plt.title(state)
        plt.xlabel("Age (y)")
        plt.ylabel(unit)

        plt.legend()

        safe_state = (
            state
            .replace(" ", "_")
            .replace("/", "_")
        )

        filename = f"{safe_state}_all_groups.png"

        filepath = os.path.join(
            output_dir,
            filename
        )

        plt.savefig(
            filepath,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()
 
 
# -- Parameter processing ------------------------------------------------------
 
def process_parameters(model):
    parameter_names = model.parameter_names
 
    constant_parameters = {
        "V_SNc": 0.45,
        "V_csf": 150,
        "k_aging": 0.03,
        "Kd": 1,
        "steady_state": 1,
        "k_oligo_toxicity": 1
    }
 
    optimize_parameters = [
        p for p in parameter_names
        if p not in constant_parameters.keys()
    ]
 
    parameter_bounds = {}
    for p in model.parameter_names:
        if p == "K_toxicity":
            parameter_bounds[p] = (0.1, 100)
        else:
            parameter_bounds[p] = (1e-6, 1e6)
 
    return constant_parameters, optimize_parameters, parameter_bounds
 
def setup_initial_parameters(model, parameter_bounds):
    path = "best_params.json"
 
    use_saved = os.path.exists(path) and os.path.getsize(path) > 0
 
    if use_saved:
        with open(path, "r") as f:
            theta0_saved = np.array(json.load(f)["x"])
        if len(theta0_saved) == len(model.parameter_names):
            theta0 = theta0_saved
        else:
            use_saved = False
 
    if not use_saved:
        param_dict = dict(zip(model.parameter_names, model.parameter_values))
        theta0 = np.array([param_dict[p] for p in model.parameter_names])
 
    theta0_log = np.log(theta0)
 
    lb, ub = [], []
    for p in model.parameter_names:
        low, high = parameter_bounds[p]
        lb.append(np.log(low))
        ub.append(np.log(high))
 
    parameter_bounds_log = Bounds(lb, ub)
    pop_size = 20
    init = create_init_parameters(theta0_log, parameter_bounds_log, pop_size)
 
    return theta0_log, init, parameter_bounds_log
 
def create_init_parameters(theta0_log, bounds, pop_size):
    init = []
    samples_local = int(pop_size * 0.1)
    samples_global = int(pop_size * 0.9)
 
    while len(init) < samples_local:
        theta_guess = np.log(
            np.exp(theta0_log) * np.random.uniform(0.95, 1.05, len(theta0_log)))
        init.append(np.clip(theta_guess, bounds.lb, bounds.ub))
 
    sampler = qmc.LatinHypercube(d=len(theta0_log))
    sample = sampler.random(n=samples_global)
    sample_scaled = qmc.scale(sample, bounds.lb, bounds.ub)
    [init.append(s) for s in sample_scaled]
 
    return init
 
def optimization_parameters(sim, params, optimize_parameters, constant_parameters, data):
    full_params = {}
    for name, value in zip(optimize_parameters, params):
        full_params[name] = value
    full_params.update(constant_parameters)
    full_params_array = np.array([full_params[name] for name in sim.parameter_names])
    return full_params_array
 
def parameter_swapping(sim, params, optimize_parameters, group):
    full_params = params.copy()
 
    group_toxicity_map = {}
 
    if group in group_toxicity_map:
        toxicity_param_name = group_toxicity_map[group]
        optimize_idx = optimize_parameters.index(toxicity_param_name)
        toxicity_value = params[optimize_idx]
        model_idx = sim.parameter_names.index("k_oligo_toxicity")
        full_params[model_idx] = toxicity_value
 
    return full_params
 
# -- Main ----------------------------------------------------------------------
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
 
    all_data = load_and_process_data(args.data)
    model = install_and_load_model()
    act = create_activities(model, all_data)
    simulations = create_simulation_object(model, all_data, act)
 
    constant_parameters, optimize_parameters, parameter_bounds = process_parameters(model)
 
    theta0_log, init, parameter_bounds_log = setup_initial_parameters(model, parameter_bounds)
 
    # --- Compute fixed ICs from best-fit parameters ---------------------------
    fixed_ics = compute_fixed_ics(simulations, optimize_parameters, constant_parameters)
 
    with open("best_params.json", "r") as file:
        best_params = np.array(json.load(file)["x"])
 
    best_param_dict = dict(zip(optimize_parameters, best_params))
    full_params = best_param_dict.copy()
    full_params.update(constant_parameters)
    full_params_array = np.array([full_params[name] for name in model.parameter_names])
  
    plot_all(simulations, all_data, full_params_array, optimize_parameters, fixed_ics, uncertainty=False)
 
 
if __name__ == "__main__":
    main()
 

