# Model Simulation

## Requirements

Required packages:
numpy matplotlib scipy sund

- model_v4_8.txt is the final iteration of the aggregation-model
- The current data file used for model training is final_data.json
- Data file used for predictions is predictions_time.json

---

## How to run
To run model optimization:
- uv run model_optimization.py --data final_data.json

To use the results of the latest optimization, replace the values inside best_params.json, with the latest results from model-temp-evolution.json.

To run uncertainty collection:
- uv run ppl.py --data final_data.json
Inside the ppl.py, one can change the PPL settings by changing N_STEPS, pop_size, and maxiter.

To plot the results:
- uv run plotting.py --data final_data.json
The plots can be found inside ./plots, with the default being without uncertanity bands. To plot with the uncertainty change uncertainty to True within the call plot_all().

To run model predictions:
- uv run predictions.py --data predictions_time.json
Prediction results can be found inside plots_combined

---

## Output

model_optimization.py
- best parameters are printed along with the chi2_limit
- A file "model-temp-evolution.json" is saved with parameters

ppl.py
- Uncertainty is collected and stored within .\results_PPL

plotting.py
- Plots of the model are stored within .\plots

predictions.py
- Plots of the predictions are stored within .\plots_combined

---

## Notes

- The steady state simulation disables oligomer toxicity (k_oligo_toxicity = 0), DAT decline due to aging (k_aging = 0) and age related decrease in the CSF (elim_age = 0)
- Uncertanity collection uses fixed initial conditions
- If more parkinsons groups are added, these will need to be added to the parameter_swapping() function to allow for inter-study variablity, and also be added to model_v4_8.txt
