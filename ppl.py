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
 
        if data[group]["Patient status"]["Healthy"]:
            act[group].add_output(type="constant", name="Healthy", f=0)
            act[group].add_output(type="constant", name="time_onset", f=0)
        else:
            act[group].add_output(type="constant", name="Healthy", f=1)
            act[group].add_output(type="constant", name="time_onset",
                                  t=data[group]["Dopamine Transporter Binding"]["Age"][0] - 20,
                                  f=data[group]["Dopamine Transporter Binding"]["Age"][0] - 20)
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

    with open("model-temp-evolution.json", "r") as fh:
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
    time_points = np.arange(10, data["Dopamine Transporter Binding"]["Age"][-1] + 20, 0.1)
    sim.simulate(
        time_vector=time_points,
        parameter_values=params,
        state_values=ic
    )
    return sim
 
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
 
    group_toxicity_map = {
        "PD Group 1": "k_oligo_toxicity_PPMI",
        "PD Group 2": "k_oligo_toxicity_Jakobson",
    }
 
    if group in group_toxicity_map:
        toxicity_param_name = group_toxicity_map[group]
        optimize_idx = optimize_parameters.index(toxicity_param_name)
        toxicity_value = params[optimize_idx]
        model_idx = sim.parameter_names.index("k_oligo_toxicity")
        full_params[model_idx] = toxicity_value
 
    return full_params
 
 
# -- Cost / Objective functions ------------------------------------------------
 
def objective_function(params, simulations, all_data, optimize_parameters, constant_parameters, fixed_ics):
    """
    Evaluate model fit using fixed ICs for all groups. Every candidate
    parameter set starts from the same baseline so that IC variance does
    not contribute to the cost landscape or the confidence region.
    """
    cost = 0
 
    for group in simulations.keys():
        sim = simulations[group]
        data = all_data[group]
        sim.reset_states()
 
        full_params_array = optimization_parameters(
            sim, params, optimize_parameters, constant_parameters, data)
 
        try:
            full_params_array = parameter_swapping(sim, full_params_array, optimize_parameters, group)
 
            # Use fixed IC — no steady-state recomputation per candidate
            ic = fixed_ics[group]
            model_sim = model_simulation(sim, full_params_array, data, ic)
 
            for state in ["CSF alpha-synuclein Monomers", "Dopamine Transporter Binding"]:
                if state in data:
                    feature_index = model_sim.feature_names.index(state)
                    model_values = model_sim.feature_values[:, feature_index]
                    model_time = model_sim.time_vector
 
                    data_time = np.array(data[state]["Age"])
                    data_mean = np.array(data[state]["Mean"])
                    sem = np.maximum(np.array(data[state]["SEM"]), 1e-8)
 
                    model_interp = np.interp(data_time, model_time, model_values)
                    residual = model_interp - data_mean
                    state_cost = np.sum((residual / sem) ** 2)
                    cost += state_cost
                else:
                    continue
 
            monomeric_index = model_sim.feature_names.index("alpha-synuclein Native Monomers")
            membrane_index = model_sim.feature_names.index("alpha-synuclein Membrane-bound Monomers")
 
            monomeric_start_value = model_sim.feature_values[0, monomeric_index]
            monomeric_end_value = model_sim.feature_values[-1, monomeric_index]
            membrane_value = model_sim.feature_values[0, membrane_index]
 
            monomeric_min = monomeric_start_value * 0.9
            monomeric_max = monomeric_start_value * 1.1
            membrane_min = membrane_value * 0.9
            membrane_max = membrane_value * 1.1
 
            concentration_max = 200
            concentration_min = 0.01
            penalty = 0
 
            for value in model_sim.feature_values[-1]:
                if not (concentration_min <= value <= concentration_max):
                    penalty += 1e6
 
            if not (monomeric_min <= monomeric_end_value <= monomeric_max):
                penalty += 1e6
            if not (membrane_min <= membrane_value <= membrane_max):
                penalty += 1e6
            if not (membrane_max < monomeric_min):
                penalty += 1e6
 
            cost += penalty
 
        except Exception as e:
            if "CVODE" not in str(e):
                raise
            else:
                cost += 1e20
 
    return cost
 
def objective_function_log(params_log, simulations, data, optimize_parameters, constant_parameters, fixed_ics):
    params = np.exp(params_log.copy())
    return objective_function(params, simulations, data, optimize_parameters, constant_parameters, fixed_ics)
 
def f_cost_PPL(p, sims, D, exp_to_optimize, obs_to_optimize, t_to_optimize,
               optimize_parameters, constant_parameters, fixed_ics):
    cost = objective_function(p, sims, D, optimize_parameters, constant_parameters, fixed_ics)
 
    if cost >= 1e20:
        return 1e20, cost
 
    try:
        sim = sims[exp_to_optimize]
        idx = sim.feature_names.index(obs_to_optimize)
        PPL_value = sim.feature_values[np.searchsorted(sim.time_vector, t_to_optimize), idx]
    except Exception as e:
        print(f"Error in {exp_to_optimize}: {e}")
        PPL_value = 1e20
 
    return PPL_value, cost
 
def f_cost_PPL_log(p_log, sims, data, exp_to_optimize, obs_to_optimize, t_to_optimize,
                   value_accepted, limit, direction, optimize_parameters, constant_parameters, fixed_ics):
    p = np.exp(p_log.copy())
    PPL_value, cost_agreement = f_cost_PPL(
        p, sims, data, exp_to_optimize, obs_to_optimize, t_to_optimize,
        optimize_parameters, constant_parameters, fixed_ics)
 
    value = direction * PPL_value
 
    if cost_agreement > limit:
        value += (np.abs(value) + np.abs(value_accepted)) * (1 + (cost_agreement - limit))
 
    return value
 
 
# -- PPL helpers ---------------------------------------------------------------
 
def load_best_PPL_parameters(folder, direction):
    best_params = None
    best_f = None
 
    if os.path.exists(folder):
        for fname in os.listdir(folder):
            if not fname.endswith(".json") or fname.startswith("temp-"):
                continue
            fpath = os.path.join(folder, fname)
            try:
                with open(fpath, "r") as fh:
                    res = json.load(fh)
                f_val = res["f"]
                params = res["x"]
 
                if best_f is None:
                    best_f = f_val
                    best_params = params
                else:
                    if direction == 1 and f_val < best_f:
                        best_f = f_val
                        best_params = params
                    elif direction == -1 and f_val > best_f:
                        best_f = f_val
                        best_params = params
            except Exception:
                continue
 
    if best_params is None:
        with open("best_params.json", "r") as fh:
            best_params = json.load(fh)["x"]
 
    return np.array(best_params)
 
def cleanup_temp_file(file_path):
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        print(f"Could not remove temp file {file_path}: {e}")
 
 
# -- PPL core ------------------------------------------------------------------
 
def optimize_PPL(input_args):
    (simulations, model, chi2_estimation, exp_to_optimize, obs_to_optimize,
     t_to_optimize, direction, optimize_parameters, constant_parameters,
     data, fixed_ics) = input_args
 
    folder = f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}"
    os.makedirs(folder, exist_ok=True)
    temp_file = f"{folder}/temp-{os.getpid()}.json"
 
    theta0 = load_best_PPL_parameters(folder, direction)
    theta0_log = np.log(theta0)
 
    lb = np.full(len(theta0_log), np.log(1e-6))
    ub = np.full(len(theta0_log), np.log(1e6))
    theta0_log = np.clip(theta0_log, lb, ub)
    parameter_bounds_log = Bounds(lb, ub)
 
    init = create_init_parameters(theta0_log, parameter_bounds_log, pop_size=6)
 
    value_accepted, _ = f_cost_PPL(
        theta0, simulations, data,
        exp_to_optimize, obs_to_optimize, t_to_optimize,
        optimize_parameters, constant_parameters, fixed_ics)
 
    best_PPL_value = f_cost_PPL_log(
        theta0_log, simulations, data,
        exp_to_optimize, obs_to_optimize, t_to_optimize,
        value_accepted, chi2_estimation, direction,
        optimize_parameters, constant_parameters, fixed_ics)
 
    args = (simulations, data, exp_to_optimize, obs_to_optimize, t_to_optimize,
            value_accepted, chi2_estimation, direction,
            optimize_parameters, constant_parameters, fixed_ics)
 
    def callback_PPL(x, convergence):
        nonlocal best_PPL_value
        PPL_value = f_cost_PPL_log(
            x, simulations, data,
            exp_to_optimize, obs_to_optimize, t_to_optimize,
            value_accepted, chi2_estimation, direction,
            optimize_parameters, constant_parameters, fixed_ics)
 
        if PPL_value < best_PPL_value:
            best_PPL_value = PPL_value
            try:
                with open(temp_file, "w") as fh:
                    json.dump({"f": PPL_value, "x": np.exp(x).tolist()}, fh, cls=NumpyArrayEncoder)
            except PermissionError:
                print(f"Permission denied: {temp_file}")
 
    res = differential_evolution(
        func=f_cost_PPL_log,
        args=args,
        bounds=parameter_bounds_log,
        x0=theta0_log,
        init=init,
        maxiter=10,
        callback=callback_PPL,
        disp=False
    )
 
    p_final = np.exp(res.x)
    optimized_PPL_value, _ = f_cost_PPL(
        p_final, simulations, data,
        exp_to_optimize, obs_to_optimize, t_to_optimize,
        optimize_parameters, constant_parameters, fixed_ics)
 
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    file_name = (f"{folder}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}"
                 f"_optPPL({optimized_PPL_value:.6e})_{timestamp}.json")
    with open(file_name, "w") as fh:
        json.dump({"f": optimized_PPL_value, "x": p_final.tolist()}, fh, cls=NumpyArrayEncoder)
 
    cleanup_temp_file(temp_file)
 
 
def setup_PPL(model, simulations, data, chi2_limit, optimize_parameters, constant_parameters, fixed_ics):
    os.makedirs(f"./results_PPL/{model.name}", exist_ok=True)
 
    PPL_combinations = {}
    iter_idx = 0
    for k_exp, d in data.items():
        for k_obs, obs in d.items():
            if not isinstance(obs, dict) or "Age" not in obs:
                continue
            for t in obs["Age"]:
                PPL_combinations[iter_idx] = {"k_exp": k_exp, "k_obs": k_obs, "Age": t}
                iter_idx += 1
 
    with open("best_params.json", "r") as fh:
        best_theta0 = json.load(fh)["x"]
 
    for k_exp, d in data.items():
        for k_obs, obs in d.items():
            if not isinstance(obs, dict) or "Age" not in obs:
                continue
            for t in obs["Age"]:
                folder = f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}"
                if not os.path.exists(folder):
                    os.makedirs(folder, exist_ok=True)
 
                    PPL_obj, cost = f_cost_PPL(
                        best_theta0, simulations, data,
                        k_exp, k_obs, t,
                        optimize_parameters, constant_parameters, fixed_ics)
 
                    if cost > chi2_limit:
                        print(f"cost > limit: skipping {k_exp}-{k_obs}-{t}")
                        continue
 
                    try:
                        file_path = f"{folder}/{k_exp}_{k_obs}_{t}_initial({PPL_obj:.6e}).json"
                        with open(file_path, "w") as fh:
                            json.dump({"f": PPL_obj, "x": best_theta0}, fh, cls=NumpyArrayEncoder)
                    except PermissionError:
                        print(f"Permission denied: {file_path}")
 
    return PPL_combinations
 
 
def profile_has_exited(folder, chi2_limit):
    for fname in os.listdir(folder):
        if not fname.endswith(".json") or fname.startswith("temp-"):
            continue
        try:
            with open(os.path.join(folder, fname), "r") as fh:
                res = json.load(fh)
            if res.get("f", 0) > chi2_limit:
                return True
        except Exception:
            continue
    return False
 
 
def run_PPL_analysis(model, simulations, all_data, chi2_estimation,
                     optimize_parameters, constant_parameters, fixed_ics):
    N_STEPS = 2
 
    PPL_combinations = setup_PPL(
        model, simulations, all_data, chi2_estimation,
        optimize_parameters, constant_parameters, fixed_ics)
 
    print(f"PPL combinations: {len(PPL_combinations)}")
 
    np.random.seed(int(time.time()) + os.getpid())
 
    PPL_items = list(PPL_combinations.items())
    total_profiles = len(PPL_items) * 2
    completed = 0
 
    for _, PPL_opt in PPL_items:
        for direction in [-1, 1]:
            folder = (f"./results_PPL/{model.name}/"
                      f"{PPL_opt['k_exp']}_{PPL_opt['k_obs']}_{PPL_opt['Age']}")
 
            for step in range(N_STEPS):
                args_PPL = (
                    simulations,
                    model,
                    chi2_estimation,
                    PPL_opt["k_exp"],
                    PPL_opt["k_obs"],
                    PPL_opt["Age"],
                    direction,
                    optimize_parameters,
                    constant_parameters,
                    all_data,
                    fixed_ics,
                )
 
                optimize_PPL(args_PPL)
 
                print(f"\033[94mProfile {completed+1}/{total_profiles} | "
                      f"step {step+1}/{N_STEPS} | "
                      f"{PPL_opt['k_exp']} - {PPL_opt['k_obs']} - {PPL_opt['Age']} | "
                      f"dir={'max' if direction==-1 else 'min'}\033[0m")
 
                if profile_has_exited(folder, chi2_estimation):
                    print(f"\033[92mProfile exited confidence region at step {step+1} — moving on\033[0m")
                    break
 
            completed += 1
 
    collect_PPL_uncertainty(model, simulations, all_data, optimize_parameters, constant_parameters, fixed_ics)
 
 
def collect_PPL_uncertainty(model, sims, data, optimize_parameters, constant_parameters, fixed_ics):
    UC_data = {}
 
    for k_exp, d in data.items():
        UC_data[k_exp] = {}
 
        t_max = max([
            max(obs["Age"])
            for obs in d.values()
            if isinstance(obs, dict) and "Age" in obs
        ])
 
        for k_obs, obs in d.items():
            if not isinstance(obs, dict) or "Age" not in obs:
                continue
            uc_time = np.linspace(10, t_max + 20, 500)
            UC_data[k_exp][k_obs] = {
                "Age": uc_time,
                "Max": np.full(len(uc_time), -np.inf),
                "Min": np.full(len(uc_time), np.inf)
            }
 
    files = []
    for root, _, filenames in os.walk(f"./results_PPL/{model.name}"):
        for f in filenames:
            if f.endswith(".json"):
                files.append(os.path.join(root, f))
 
    print(f"Found {len(files)} parameter sets for uncertainty collection")
 
    for file in files:
        with open(file, "r") as fh:
            res = json.load(fh)
 
        params = np.array(res["x"])
 
        best_param_dict = dict(zip(optimize_parameters, params))
        full_params = best_param_dict.copy()
        full_params.update(constant_parameters)
 
        for k_exp, d in data.items():
            sim = sims[k_exp]
 
            t_max = max([
                max(obs["Age"])
                for obs in d.values()
                if isinstance(obs, dict) and "Age" in obs
            ])
 
            full_params_array = np.array([full_params[name] for name in sim.parameter_names])
            full_params_array = parameter_swapping(sim, full_params_array, optimize_parameters, k_exp)
 
            sim_time = np.arange(10, t_max + 20, 0.1)
            sim.simulate(
                time_vector=sim_time,
                parameter_values=full_params_array,
                state_values=fixed_ics[k_exp]
            )
 
            for k_obs, obs in d.items():
                if not isinstance(obs, dict) or "Age" not in obs:
                    continue
 
                uc_time = UC_data[k_exp][k_obs]["Age"]
 
                idx = sim.feature_names.index(k_obs)
                y_raw = sim.feature_values[:, idx]
                y_sim = np.interp(uc_time, sim.time_vector, y_raw)
 
                UC_data[k_exp][k_obs]["Max"] = np.maximum(UC_data[k_exp][k_obs]["Max"], y_sim)
                UC_data[k_exp][k_obs]["Min"] = np.minimum(UC_data[k_exp][k_obs]["Min"], y_sim)
 
    os.makedirs(f"results/{model.name}/UC", exist_ok=True)
    with open(f"results/{model.name}/UC/UC_PPL.json", "w") as fh:
        json.dump(UC_data, fh, cls=NumpyArrayEncoder)
 
    print("Uncertainty calculation done")

def collect_all_uncertainty(
    model,
    sims,
    data,
    optimize_parameters,
    constant_parameters,
    fixed_ics
    ):
    UC_data = {}

    # Initialize uncertainty containers for ALL states/features
    for k_exp, sim in sims.items():

        t_max = max([
            max(obs["Age"])
            for obs in data[k_exp].values()
            if isinstance(obs, dict) and "Age" in obs
        ])

        uc_time = np.linspace(10, t_max + 20, 500)

        UC_data[k_exp] = {}

        for feature in sim.feature_names:
            UC_data[k_exp][feature] = {
                "Age": uc_time,
                "Max": np.full(len(uc_time), -np.inf),
                "Min": np.full(len(uc_time), np.inf)
            }

    # Collect parameter files
    files = []
    for root, _, filenames in os.walk(f"./results_PPL/{model.name}"):
        for f in filenames:
            if f.endswith(".json"):
                files.append(os.path.join(root, f))

    print(f"Found {len(files)} parameter sets for uncertainty collection")

    # Simulate all accepted parameter sets
    for file in files:

        with open(file, "r") as fh:
            res = json.load(fh)

        params = np.array(res["x"])

        best_param_dict = dict(zip(optimize_parameters, params))

        full_params = best_param_dict.copy()
        full_params.update(constant_parameters)

        for k_exp, sim in sims.items():

            t_max = max([
                max(obs["Age"])
                for obs in data[k_exp].values()
                if isinstance(obs, dict) and "Age" in obs
            ])

            full_params_array = np.array([
                full_params[name]
                for name in sim.parameter_names
            ])

            full_params_array = parameter_swapping(
                sim,
                full_params_array,
                optimize_parameters,
                k_exp
            )

            sim_time = np.arange(10, t_max + 20, 0.1)

            sim.simulate(
                time_vector=sim_time,
                parameter_values=full_params_array,
                state_values=fixed_ics[k_exp]
            )

            # Collect uncertainty for ALL features
            for idx, feature in enumerate(sim.feature_names):

                y_raw = sim.feature_values[:, idx]

                uc_time = UC_data[k_exp][feature]["Age"]

                y_sim = np.interp(
                    uc_time,
                    sim.time_vector,
                    y_raw
                )

                UC_data[k_exp][feature]["Max"] = np.maximum(
                    UC_data[k_exp][feature]["Max"],
                    y_sim
                )

                UC_data[k_exp][feature]["Min"] = np.minimum(
                    UC_data[k_exp][feature]["Min"],
                    y_sim
                )

    os.makedirs(f"results/{model.name}/UC", exist_ok=True)

    with open(f"results/{model.name}/UC/UC_all.json", "w") as fh:
        json.dump(UC_data, fh, cls=NumpyArrayEncoder)

    print("Uncertainty calculation done")
 
 
# -- Chi2 calculations ---------------------------------------------------------
 
def calculate_chi2_limit(all_data):
    dgf = 0
    for group in all_data:
        for observable in all_data[group]:
            if "SEM" in all_data[group][observable]:
                dgf += np.count_nonzero(np.isfinite(all_data[group][observable]["SEM"]))
    return chi2.ppf(0.95, dgf)
 
 
# -- Callback functions --------------------------------------------------------
 
def callback(x, file_name):
    with open(f"./{file_name}.json", "w") as file:
        out = {"x": x}
        json.dump(out, file, cls=NumpyArrayEncoder)
 
def callback_log(x, file_name="model-temp"):
    callback(np.exp(x), file_name=file_name)
 
def callback_evolution_log(x, convergence):
    callback_log(x, file_name="model-temp-evolution")
 
 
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
 
    # --- Main optimisation using fixed ICs ------------------------------------
    theta0_log, init, parameter_bounds_log = setup_initial_parameters(model, parameter_bounds)
    args_obj_func = (simulations, all_data, optimize_parameters, constant_parameters, fixed_ics)
 
    chi2_limit = calculate_chi2_limit(all_data)
 
    with open("best_params.json", "r") as file:
        best_params = np.array(json.load(file)["x"])
 
    best_param_dict = dict(zip(optimize_parameters, best_params))
    full_params = best_param_dict.copy()
    full_params.update(constant_parameters)
    full_params_array = np.array([full_params[name] for name in model.parameter_names])
 
    best_cost = objective_function(
        best_params, simulations, all_data,
        optimize_parameters, constant_parameters, fixed_ics)
 
    print(f"Best cost: {best_cost}")
    print(f"Chi-square limit: {chi2_limit}")
 
    ppl_chi2_limit = best_cost
 
    run_PPL_analysis(model, simulations, all_data, ppl_chi2_limit, optimize_parameters, constant_parameters, fixed_ics)
    
    collect_all_uncertainty(model, simulations, all_data, optimize_parameters, constant_parameters, fixed_ics)
 
 
if __name__ == "__main__":
    main()
 

