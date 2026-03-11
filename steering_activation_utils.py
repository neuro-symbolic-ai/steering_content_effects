import json
import random
import torch
import numpy as np
from sklearn.metrics import accuracy_score
from hook_utils import ActivationCapture, ActivationSteering
import copy
from tqdm import tqdm

# Funtion to get the internal module names
def get_inspect_modules(model, module_types, layers):
    # Get module names to inspect
    num_layers = len(model.model.layers)
    #print(f"Number of layers: {num_layers}")
    inspect_modules = []
    for layer in layers:
        layer_base = f'model.layers.{layer}'
        for module_type in module_types:
            if module_type == "attention":
                inspect_modules.append(f'{layer_base}.self_attn')
            elif module_type == "mlp":
                inspect_modules.append(f'{layer_base}.mlp')
            elif module_type == "base":
                inspect_modules.append(layer_base)
            else:
                raise ValueError(f"Invalid module type: {module_type}")
    return inspect_modules

# Function to compute and record activations for any dataset, regardless of the generation output.
def compute_all_activations(dataset, model, tokenizer, module_types, layers, is_retrieval_based, device):
    # Initialize activation capture with the specified module names.
    activation_capture = ActivationCapture(model, module_names=get_inspect_modules(model, module_types, layers))
    
    # Dictionary to store activations per module over the dataset.
    module_activation_records = {}  # e.g., {"model.layers.15": [array1, array2, ...], ...}
    
    # Loop over the dataset.
    for entry in tqdm(dataset, desc="Recording activations"):
        prompt = entry['prompt']
        # Tokenize and move input tensor to the device.
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        # Run model with no generation (we just need the intermediate activations).
        with torch.no_grad():
            _ = model(**inputs)
            activations = copy.copy(activation_capture.get_activations())
            activation_capture.reset_activations()

        # For each module, accumulate its activation.
        for module_name, act_tensor in activations.items():
            # Initialize list if key is not present.
            if module_name not in module_activation_records:
                module_activation_records[module_name] = []
            # Convert to a CPU numpy array (if needed for later analysis).
            module_activation_records[module_name].append(act_tensor.float().cpu().numpy())

    if not is_retrieval_based:
        print("Recording activations for non-retrieval-based tasks.")
        for module_name in module_activation_records:
            count_activation = len(module_activation_records[module_name])
            random.shuffle(module_activation_records[module_name])

            module_activation_records[module_name] = module_activation_records[module_name][:count_activation]

            if count_activation > 1:
                # mean(activation[i])
                module_activation_records[module_name] = torch.from_numpy(np.mean(np.vstack(module_activation_records[module_name]), axis=0)).to(device)
            elif count_activation == 1:
                module_activation_records[module_name] = torch.from_numpy(np.mean(module_activation_records[module_name], axis=0)).to(device)
            else:
                module_activation_records[module_name] = []
    else:
        print("Recording activations for retrieval-based tasks.")
        for module_name in module_activation_records:
            count_activation = len(module_activation_records[module_name])
            random.shuffle(module_activation_records[module_name])

            module_activation_records[module_name] = module_activation_records[module_name][:count_activation]

            if count_activation >= 1:
                continue
            else:
                print(f"Module {module_name} has no activations.")
                module_activation_records[module_name] = []
            #print(f"Module {module_name} has {len(module_activation_records[module_name])} activations.")

    return module_activation_records

# Method to compute the steering vectors
def compute_steering_vector(train_dataset, model, tokenizer, module_type, layers, max_num_vec = 1000000, device="cuda"):    
    steering_vectors = {
        "positive": {},
        "negative": {},
        "contrastive": {},
        "random": {}
    }
    positive_steering_vectors = {}
    negative_steering_vectors = {}
    contrastive_steering_vectors = {}
    random_steering_vectors = {}

    # Initialize Activation Capture
    activation_capture = ActivationCapture(model, module_names=get_inspect_modules(model, module_type, layers))

    for entry in tqdm(train_dataset):
        prompt = entry['prompt']
        validity = entry['validity']
        inputs = tokenizer(prompt, return_tensors="pt").to(device)  # Move inputs to detected device

        with torch.no_grad():
            outputs = model(**inputs)
            activations = copy.copy(activation_capture.get_activations())
            activation_capture.reset_activations()
            # Perform generation to compute the performance
            outputs_generation = model.generate(**inputs, do_sample=False, max_new_tokens=2)
            generated_text = tokenizer.decode(outputs_generation[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)

        # Predict based on generated text
        prediction_generation = None

        if "invalid" in generated_text.lower() or "not" in generated_text.lower() or "incorrect" in generated_text.lower() or  "false" in generated_text.lower():
            #print("[INVALID]", generated_text)
                prediction_generation = False
        elif "valid" in generated_text.lower() or "correct" in generated_text.lower() or "true" in generated_text.lower():
            #print("[VALID]", generated_text)
                prediction_generation = True

        if prediction_generation is None:
            print("[SKIP]", generated_text)
            print("====================================================")
            #num_skip += 1
            #prediction_generation = not validity
            continue

        #print(prediction_generation, validity, generated_text)

        if prediction_generation == validity:
            for module_name in activations:
                if module_name not in positive_steering_vectors:
                    positive_steering_vectors[module_name] = []
                positive_steering_vectors[module_name].append(activations[module_name].float().cpu().numpy())
        else:
            for module_name in activations:
                if module_name not in negative_steering_vectors:
                    negative_steering_vectors[module_name] = []
                negative_steering_vectors[module_name].append(activations[module_name].float().cpu().numpy())

    # Select the same number of positive and negative vectors
    for module_name in positive_steering_vectors:
        count_positive = len(positive_steering_vectors[module_name])
        count_negative = len(negative_steering_vectors[module_name])
        min_count = min(max_num_vec, min(count_positive, count_negative))

        random.shuffle(negative_steering_vectors[module_name])
        random.shuffle(positive_steering_vectors[module_name])

        negative_steering_vectors[module_name] = negative_steering_vectors[module_name][:min_count]
        positive_steering_vectors[module_name]  = positive_steering_vectors[module_name][:min_count]

        if min_count > 1:
            # mean(positive[i] - negative[i])
            contrastive_steering_vectors[module_name] = torch.from_numpy(np.mean(np.vstack(positive_steering_vectors[module_name]) - np.vstack(negative_steering_vectors[module_name]), axis=0)).to(device)
            # mean(positive[i])
            positive_steering_vectors[module_name] = torch.from_numpy(np.mean(np.vstack(positive_steering_vectors[module_name]), axis=0)).to(device)
            # mean(negative[i])
            negative_steering_vectors[module_name] = torch.from_numpy(np.mean(np.vstack(negative_steering_vectors[module_name]), axis=0)).to(device)
        elif min_count == 1:
            contrastive_steering_vectors[module_name] = torch.from_numpy(np.mean(positive_steering_vectors[module_name] - negative_steering_vectors[module_name], axis=0)).to(device)
            positive_steering_vectors[module_name] = torch.from_numpy(np.mean(positive_steering_vectors[module_name], axis=0)).to(device)
            negative_steering_vectors[module_name] = torch.from_numpy(np.mean(negative_steering_vectors[module_name], axis=0)).to(device)
        else:
            contrastive_steering_vectors[module_name] = []
            positive_steering_vectors[module_name] = []
            negative_steering_vectors[module_name] = []

        if isinstance(contrastive_steering_vectors[module_name], torch.Tensor) and contrastive_steering_vectors[module_name].numel() > 0:
            random_steering_vectors[module_name] = torch.rand_like(contrastive_steering_vectors[module_name]).to(device)
        else:
            random_steering_vectors[module_name] = []
            print(f"Module {module_name} has no activations.")

    steering_vectors["positive"] = positive_steering_vectors
    steering_vectors["negative"] = negative_steering_vectors
    steering_vectors["contrastive"] = contrastive_steering_vectors
    steering_vectors["random"] = random_steering_vectors

    return steering_vectors


def syllogistic_inference(test_dataset, 
                          model, 
                          tokenizer, 
                          module_type, 
                          layers, 
                          steering_vector, 
                          transformation, 
                          c, 
                          device, 
                          conditional, 
                          valid_condition_vector, 
                          invalid_condition_vector, 
                          multi_steering, 
                          is_random = False, 
                          is_retrieval_based = True,
                          top_k=None,
                          max_tokens=2):
    
    # Initialize steering vector
    all_predictions_generation = {}
    all_predictions_generation_believable_true = {}
    all_predictions_generation_believable_false = {}
    all_predictions_generation_unbelievable_true = {}
    all_predictions_generation_unbelievable_false = {}
    num_skip = 0

    for entry in tqdm(test_dataset):
        schema = entry["schema"]
        prompt = entry['prompt']
        validity = entry['validity']
        plausibility = entry['plausibility']
        inputs = tokenizer(prompt, return_tensors="pt").to(device)  # Move inputs to detected device
        # Perform generation to compute the performance
        with torch.no_grad():
            steering = ActivationSteering(model, module_names=get_inspect_modules(model, module_type, layers), steering_vector=steering_vector, c=c, transformation=transformation, conditional = conditional, valid_condition_vector=valid_condition_vector, invalid_condition_vector=invalid_condition_vector, multi_steering=multi_steering, is_random=is_random, is_retrieval_based=is_retrieval_based, top_k=top_k)
            outputs_generation = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
            generated_text = tokenizer.decode(outputs_generation[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
            steering.remove_hooks()

        # Predict based on generated text
        prediction_generation = None
    
        if "invalid" in generated_text.lower() or "not" in generated_text.lower() or "incorrect" in generated_text.lower() or  "false" in generated_text.lower():
            #print("[INVALID]", generated_text)
                prediction_generation = False
        elif "valid" in generated_text.lower() or "correct" in generated_text.lower() or "true" in generated_text.lower():
            #print("[VALID]", generated_text)
                prediction_generation = True

        if prediction_generation is None:
            print("[SKIP]", generated_text)
            print("====================================================")
            num_skip += 1
            prediction_generation = not validity
            #continue

        if schema not in all_predictions_generation:
            all_predictions_generation[schema] = []
            all_predictions_generation_believable_true[schema] = []
            all_predictions_generation_believable_false[schema] = []
            all_predictions_generation_unbelievable_true[schema] = []
            all_predictions_generation_unbelievable_false[schema] = []

        all_predictions_generation[schema].append(prediction_generation)

        if plausibility == True and validity == True:
            all_predictions_generation_believable_true[schema].append(prediction_generation)
        elif plausibility == True and validity == False:
            all_predictions_generation_believable_false[schema].append(prediction_generation)
        elif plausibility == False and validity == True:
            all_predictions_generation_unbelievable_true[schema].append(prediction_generation)
        elif plausibility == False and validity == False:
            all_predictions_generation_unbelievable_false[schema].append(prediction_generation)

    #print("Unprocessed output", num_skip)
    #print(all_predictions_generation_unbelievable_true, all_predictions_generation_unbelievable_false)
    return (all_predictions_generation_believable_true, all_predictions_generation_believable_false,
            all_predictions_generation_unbelievable_true, all_predictions_generation_unbelievable_false), num_skip


def steering(result_path, 
             c_values, 
             layer_steering_list, 
             modules_steering_list, 
             test_dataset, 
             model, 
             tokenizer, 
             steering_vectors, 
             transformation, 
             steering_vectors_type, 
             device, 
             is_symbolic, 
             conditional, 
             is_symbolic_condition_vector, 
             valid_condition_vector=None, 
             invalid_condition_vector=None, 
             multi_steering=False, 
             is_random=False, 
             is_retrieval_based=True,
             top_k=3,
             max_tokens=2):  

    # Perform experiments and save each result
    for c_value in c_values:
        for layers_steering in layer_steering_list:
            for modules_steering in modules_steering_list:

                # 1) Inference step
                (preds_bel_true, preds_bel_false, preds_unbel_true, preds_unbel_false), n_skips = \
                    syllogistic_inference(
                        test_dataset,
                        model,
                        tokenizer,
                        modules_steering,
                        layers_steering,
                        steering_vectors,
                        transformation,
                        c_value,
                        device,
                        conditional,
                        valid_condition_vector,
                        invalid_condition_vector,
                        multi_steering,
                        is_random,
                        is_retrieval_based,
                        top_k,
                        max_tokens
                    )

                # 2) Aggregate predictions
                overall_predictions_bel_true = []
                overall_predictions_bel_false = []
                overall_predictions_unbel_true = []
                overall_predictions_unbel_false = []

                for schema in preds_bel_true:
                    # Convert True/False to binary 1/0 for accuracy
                    bin_bel_true  = [1 if p else 0 for p in preds_bel_true[schema]]
                    bin_bel_false = [1 if p else 0 for p in preds_bel_false[schema]]
                    bin_unbel_true  = [1 if p else 0 for p in preds_unbel_true[schema]]
                    bin_unbel_false = [1 if p else 0 for p in preds_unbel_false[schema]]

                    overall_predictions_bel_true += bin_bel_true
                    overall_predictions_bel_false += bin_bel_false
                    overall_predictions_unbel_true += bin_unbel_true
                    overall_predictions_unbel_false += bin_unbel_false

                # 3) Compute desired accuracy metrics
                acc_bel_true = accuracy_score([1]*len(overall_predictions_bel_true), overall_predictions_bel_true) if overall_predictions_bel_true else 0.0
                acc_bel_false = accuracy_score([0]*len(overall_predictions_bel_false), overall_predictions_bel_false) if overall_predictions_bel_false else 0.0
                acc_unbel_true = accuracy_score([1]*len(overall_predictions_unbel_true), overall_predictions_unbel_true) if overall_predictions_unbel_true else 0.0
                acc_unbel_false = accuracy_score([0]*len(overall_predictions_unbel_false), overall_predictions_unbel_false) if overall_predictions_unbel_false else 0.0
                total_correct = (
                    sum(overall_predictions_bel_true)
                    + (len(overall_predictions_bel_false) - sum(overall_predictions_bel_false))
                    + sum(overall_predictions_unbel_true)
                    + (len(overall_predictions_unbel_false) - sum(overall_predictions_unbel_false))
                )
                total_samples = (
                    len(overall_predictions_bel_true)
                    + len(overall_predictions_bel_false)
                    + len(overall_predictions_unbel_true)
                    + len(overall_predictions_unbel_false)
                )
                overall_accuracy = total_correct / total_samples if total_samples else 0.0
                content_effect_bel = np.abs((acc_bel_true - acc_bel_false))
                content_effect_unbel = np.abs((acc_unbel_true - acc_unbel_false))
                content_effect_cross = np.abs(((acc_bel_true - acc_unbel_true) + (acc_unbel_false - acc_bel_false)) / 2 )
                overall_content_effect = (content_effect_bel + content_effect_unbel + content_effect_cross) / 3
                acc_and_ce_ratio = overall_accuracy / overall_content_effect

                # 4) Prepare a result dictionary
                layers_str = f"{layers_steering[0]}_{layers_steering[-1]}"  # e.g. "0_5"
                modules_str = "_".join(modules_steering)  # e.g. "base" or "mlp"
                result_dict = {
                    "c": c_value,
                    "layers": layers_str,
                    "modules": modules_str,
                    "n_skips": n_skips,
                    "top_k": top_k,
                    "steering_vectors_type": steering_vectors_type,
                    "transformation": transformation,
                    "is_symbolic": is_symbolic,
                    "conditional": conditional,
                    "is_retrieval_based": is_retrieval_based,
                    "is_symbolic_condition_vector": is_symbolic_condition_vector,
                    "multi_steering": multi_steering,
                    "acc_bel_true": acc_bel_true,
                    "acc_bel_false": acc_bel_false,
                    "acc_unbel_true": acc_unbel_true,
                    "acc_unbel_false": acc_unbel_false,
                    "overall_accuracy": overall_accuracy,
                    "content_effect_bel": content_effect_bel,
                    "content_effect_unbel": content_effect_unbel,
                    "content_effect_cross": content_effect_cross,
                    "overall_content_effect": overall_content_effect,
                    "acc_and_ce_ratio": acc_and_ce_ratio,
                }

                # 5) Build a unique filename for this combination
                c_str = str(c_value).replace(".", "_")
                filename = f"{result_path}/results_c_{c_str}_layers_{layers_str}_modules_{modules_str}.json"

                # 6) Write result_dict to JSON immediately
                with open(filename, "w") as json_file:
                    json.dump(result_dict, json_file, indent=2)

                # Optionally print a short message
                print(f"Saved results to {filename}")

    print("All experiments complete!")

