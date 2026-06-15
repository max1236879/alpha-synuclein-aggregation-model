#Imports
import sys
import os
import re
import json
import csv
import random
import argparse
import time

import numpy as np
import matplotlib.pyplot as plt
import sund
from scipy.stats import chi2
from scipy.optimize import Bounds
from scipy.optimize import differential_evolution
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
		act[group] = sund.Activity(time_unit = model.time_unit)

		if data[group]["Patient status"]["Healthy"]:
			act[group].add_output(type = "constant", name = "Healthy", f=0)
			act[group].add_output(type = "constant", name = "time_onset", f=0)
		else:
			act[group].add_output(type = "constant", name = "Healthy", f=1)
			act[group].add_output(type = "constant", name = "time_onset", t = data[group]["Dopamine Transporter Binding"]["Age"][0]-20, f = data[group]["Dopamine Transporter Binding"]["Age"][0]-20)
	return act

def create_simulation_object(model, data, act):
	simulations = {}

	for group in data.keys():

		sim = sund.Simulation(
	    	models=model,
			activities = act[group],
        	time_unit="y"
    	)	

		simulations[group] = sim

	return simulations

def simulate_steady_state(sim, params):
	

	#Steady state parameter setup
	steady_state_params = params.copy()
	steady_state_index = sim.parameter_names.index("steady_state")
	steady_state_params[steady_state_index] = 0

	initial_values = [22, 4, 0, 0, 0, 0, 5.9]
	steady_state_time_vector = np.linspace(0, 100, 1000)

	sim.simulate(
		time_vector = steady_state_time_vector,
		parameter_values = steady_state_params,
		state_values = initial_values  
	)

	return sim

def model_simulation(sim, params, data, group, optimize_parameters):

	time_points = np.arange(20, data["Dopamine Transporter Binding"]["Age"][-1]+20, 0.1)

	params = parameter_swapping(sim, params, optimize_parameters, group)

	simulate_steady_state(sim, params)
	ic = sim.state_values

	sim.simulate(
        time_vector=time_points,
		parameter_values = params,
		state_values = ic
    )

	return sim

# -- Parameter processing --------------------------------------------------------
def process_parameters(model):

	parameter_names = model.parameter_names

	constant_parameters  = {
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
	path = "model-temp-evolution.json"

	use_saved = (
		os.path.exists(path)
		and os.path.getsize(path) > 0
	)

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

	lb = []
	ub = []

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
	samples_local = int(pop_size*0.1)
	samples_global = int(pop_size*0.9)

	#Local start guesses
	while len(init) < samples_local:
		theta_guess = np.log(
            np.exp(theta0_log) * np.random.uniform(0.95, 1.05, len(theta0_log)))
        
		init.append(np.clip(theta_guess, bounds.lb, bounds.ub))

	#Global start guesses
	sampler = qmc.LatinHypercube(d=len(theta0_log))
	sample = sampler.random(n=samples_global)
	sample_scaled = qmc.scale(sample, bounds.lb, bounds.ub)

	[init.append(sample) for sample in sample_scaled]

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

# -- Cost/Objective functions -----------------------------------------------------

def objective_function(params, simulations, all_data, optimize_parameters, constant_parameters):

	cost = 0

	for group in simulations.keys():

		sim = simulations[group]
		data = all_data[group]

		sim.reset_states()

		full_params_array = optimization_parameters(
			sim, params, optimize_parameters, constant_parameters, data
		)
		try:

			model_sim = model_simulation(sim, full_params_array, data, group, optimize_parameters)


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

			monomeric_min, monomeric_max = monomeric_start_value * 0.9, monomeric_start_value * 1.1
			membrane_min, membrane_max = membrane_value * 0.9, membrane_value * 1.1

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
				state_cost = 1e20
				cost += state_cost
	return cost


def objective_function_log(params_log, simulations, data, optimize_parameters, constant_parameters):
	params = np.exp(params_log.copy())
	return objective_function(params, simulations, data, optimize_parameters, constant_parameters)

# -- Chi2 calculations -------------------------------------------------------

def calculate_chi2_limit(all_data):
	dgf=0
	for group in all_data:
		for observable in all_data[group]:
			if "SEM" in all_data[group][observable]:
				dgf += np.count_nonzero(np.isfinite(all_data[group][observable]["SEM"]))
	chi2_limit = chi2.ppf(0.95, dgf)

	return chi2_limit

# --Callback Functions --------------------------------------------------------

def callback(x, file_name):
    with open(f"./{file_name}.json",'w') as file:
        out = {"x": x}
        json.dump(out,file, cls=NumpyArrayEncoder)


def callback_log(x, file_name = "model-temp"):
	callback(np.exp(x), file_name=file_name)


def callback_evolution_log(x, convergence):
	callback_log(x, file_name="model-temp-evolution")


def main():

	parser = argparse.ArgumentParser()
	parser.add_argument("--data", required = True)
	args = parser.parse_args()
	

	all_data = load_and_process_data(args.data) #Loads the provided data in the parser and saves it
	model = install_and_load_model()
	act = create_activities(model, all_data)
	simulations = create_simulation_object(model, all_data, act)

	constant_parameters, optimize_parameters, parameter_bounds = process_parameters(model)  #Setting up which parameters are constant and which should be optimized
	theta0_log, init, parameter_bounds_log = setup_initial_parameters(model, parameter_bounds)
	args_obj_func = (simulations, all_data, optimize_parameters, constant_parameters)

	chi2_limit = calculate_chi2_limit(all_data)

	res = differential_evolution(func = objective_function_log,
							  bounds = parameter_bounds_log,
							  args = args_obj_func,
							  maxiter = 1000,
							  x0 = theta0_log,
							  tol = 1e-8,
							  callback = callback_evolution_log,
							  init = init,
							  disp = True)

	best_params = np.exp(res.x)


	best_param_dict = dict(zip(optimize_parameters, best_params))
	full_params = best_param_dict.copy()
	full_params.update(constant_parameters)

	full_params_array = np.array([full_params[name] for name in model.parameter_names])



	best_cost = objective_function(
    	best_params,
    	simulations,
    	all_data,
    	optimize_parameters,
    	constant_parameters
		)
	
	print(f"Best cost: {best_cost}")
	print(f"Chi-square limit: {chi2_limit}")




if __name__ == "__main__":
	main()