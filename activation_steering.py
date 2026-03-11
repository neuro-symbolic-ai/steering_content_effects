import argparse
import json
import pickle
import random
import torch
import os
import numpy as np
from transformers import set_seed
from select_models import init_language_model
from dataset import SyllogisticReasoningDataset, split_train_test_dataset
from plot import plot_content_effects, plot_accuracy, plot_acc_over_ce
from steering_activation_utils import (
    compute_all_activations,
    compute_steering_vector,
    steering
)


# EXAMPLE USAGE:
# 1. non-conditional steering
# python activation_steering.py --feature steering --layers-scope third --model-name google/gemma-2-2b-it --train-size 10 --test-size 10 --seed 0

# 2. conditional steering
# python activation_steering.py --feature steering --conditional --layers-scope third --model-name google/gemma-2-2b-it --train-size 10 --test-size 10 --seed 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Activation Steering Experiments for Syllogistic Reasoning"
    )
    parser.add_argument(
        "--feature", choices=["steering", "plotting"], required=True,
        help="Choose 'steering' to run experiments or 'plotting' to visualize results"
    )
    parser.add_argument(
        "--conditional", action="store_true",
        help="Enable conditional steering based on validity"
    )
    parser.add_argument(
        "--symbolic", action="store_true",
        help="Use symbolic dataset (True) or non-symbolic (False)"
    )
    parser.add_argument(
        "--retrieval-based", action="store_true",
        help="Use retrieval-based conditional steering"
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of nearest neighbors to use for retrieval-based steering"
    )
    parser.add_argument(
        "--condition_vector_symbolic", action="store_true",
        help="Use symbolic dataset (True) or non-symbolic (False) for the condition vector"
    )
    parser.add_argument(
        "--multi-steering", action="store_true",
        help="Enable multi-steering (True) or single (False)"
    )
    parser.add_argument(
        "--random", action="store_true",
        help="If set, generate random steering vectors with the same shape as the model's activations"
    )
    parser.add_argument(
        "--layers-scope",
        choices=["first", "second", "third", "last", "first_half", "second_half"],
        help=(
        "Automatically select a subset of the model layers:\n"
            "  first       → 1st quarter,\n"
            "  second      → 2nd quarter,\n"
            "  third       → 3rd quarter,\n"
            "  last        → 4th quarter,\n"
            "  first_half  → first 50 percent of layers,\n"
            "  second_half → last 50 percent of layers"
        )
    )
    parser.add_argument(
        "--layers", nargs='+', type=int,
        help="Manually specify layer indices to capture/steer (overrides --layers-scope)"
    )
    parser.add_argument(
        "--modules", choices=["base", "mlp"], nargs='+', default=["base"],
        help="Choose module types to steer (default: base)"
    )
    parser.add_argument(
        "--c-values", nargs='+',
        help="List of c values for steering strength. Can be specific float values, or 'positive'/'negative' to use default ranges to that direction. Default: [-3.0, -2.7, -2.4, -2.1, -1.8, -1.5, -1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="google/gemma-2-2b-it",
        help="Pretrained model identifier. Target models are "
            "'meta-llama/Llama-3.2-1B-Instruct', "
            "'meta-llama/Llama-3.2-3B-Instruct', "
            "'meta-llama/Llama-3.1-8B-Instruct', "
            "'google/gemma-2-2b-it', "
            "'google/gemma-2-9b-it', "
            "'Qwen/Qwen2.5-1.5B-Instruct', "
            "'Qwen/Qwen2.5-3B-Instruct', "
            "'Qwen/Qwen2.5-7B-Instruct'"
    )
    parser.add_argument(
        "--train-size", type=int, default=10,
        help="Number of training examples per split"
    )
    parser.add_argument(
        "--test-size", type=int, default=10,
        help="Number of test examples per split"
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for reproducibility"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    # Handle c-values argument
    default_c_values = [round(i * 0.3, 1) for i in range(-10, 11)]
    if args.c_values is None:
        args.c_values = default_c_values
    elif "positive" in args.c_values:
        args.c_values = [round(i * 0.3, 1) for i in range(0, 11)]
    elif "negative" in args.c_values:
        args.c_values = [round(i * 0.3, 1) for i in range(-10, 1)]
    else:
        # Convert to float if specific values were provided
        args.c_values = [float(cv) for cv in args.c_values]

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("Using GPU:", torch.cuda.get_device_name(0))
    elif torch.backends.mps.is_available():
        print("Using MPS  for macOS.")
        device = torch.device("mps")
    else:
        print("Using CPU.")

    # Seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    set_seed(args.seed)

    # Flags
    is_conditional = args.conditional
    is_symbolic_condition_vector = args.condition_vector_symbolic
    symbolic_train = args.symbolic
    multi_steering = args.multi_steering
    is_symbolic_str = "symbolic" if symbolic_train else "non_symbolic"
    is_conditional_str = "conditional" if is_conditional else "non_conditional"
    if args.retrieval_based:
        is_conditional_str = "retrieval_based_conditional"
    is_multi_steering_str = "multi" if multi_steering else "single"
    is_symbolic_condition_vector_str = "condition_vector_symbolic" if is_symbolic_condition_vector else "condition_vector_non_symbolic"
    is_random_str = "random" if args.random else "not_random"
    top_k = args.top_k
    # Only positive values
    if is_conditional and args.c_values == default_c_values:
        args.c_values = [round(i * 0.3, 1) for i in range(0, 11)]

    print(f"Running {args.feature} with {is_symbolic_str} and {is_conditional_str} and {is_multi_steering_str} and {is_random_str} steering.")
    print(f"Model: {args.model_name}")
    print(f"Train size: {args.train_size}, Test size: {args.test_size}, for each syllgostic schema")
    print(f"Seed: {args.seed}")
    print(f"c-values: {args.c_values}")
    print(f"Modules: {args.modules}")
    print(f"Layers: {args.layers if args.layers else args.layers_scope}")


    # token = os.getenv("HF_TOKEN")
    token = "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"
    model, tokenizer = init_language_model(
        args.model_name,
        token=token,
        disable_ssl=False,
        device=device
    )
    model.to(device)
    model.eval()
    print("Model loaded.")

    # Determine layers to capture
    total_layers = model.config.num_hidden_layers
    print(f"Model loaded with {total_layers} layers.")

    if args.layers:
        layers_capture = args.layers
        print("Using manually specified layers:", layers_capture)
    elif args.layers_scope:
        if args.layers_scope in {"first", "second", "third", "last"}:
            # existing quarter-based logic
            quarter = total_layers // 4
            if args.layers_scope == "first":
                layers_capture = list(range(0, quarter))
            elif args.layers_scope == "second":
                layers_capture = list(range(quarter, 2 * quarter))
            elif args.layers_scope == "third":
                layers_capture = list(range(2 * quarter, 3 * quarter))
            else:  # "last"
                layers_capture = list(range(3 * quarter, total_layers))
            print(f"Using {args.layers_scope} quarter of layers:", layers_capture)

        elif args.layers_scope == "first_half":
            # first 50% of layers
            half = total_layers // 2
            layers_capture = list(range(0, half))
            print(f"Using first half of layers (0 to {half-1}):", layers_capture)

        elif args.layers_scope == "second_half":
            # last 50% of layers
            half = total_layers // 2
            layers_capture = list(range(half, total_layers))
            print(f"Using second half of layers ({half} to {total_layers-1}):", layers_capture)

        else:
            raise ValueError(f"Invalid --layers-scope value: {args.layers_scope}")

    # layer_capture str as first layer name and the last layer name
    layer_capture_str = f"{layers_capture[0]}_{layers_capture[-1]}"
    
    # Load datasets
    splits = ["binary_bel_val", "binary_unbel_val", "binary_bel_inv", "binary_unbel_inv"]
    raw = {}
    for split in splits:
        path = f'dataset/syllogistic_reasoning_{split}.json'
        with open(path) as f:
            raw[split] = json.load(f)

    # Create train/test splits
    train_raw, test_raw, val_raw, inv_raw = [], [], [], []
    for split_name, data in raw.items():
        tr, te = split_train_test_dataset(data, args.train_size, args.test_size, None, args.seed)
        train_raw.extend(tr)
        test_raw.extend(te)
        if split_name == "binary_bel_val":
            val_raw.extend(te)
        elif split_name == "binary_unbel_val":
            val_raw.extend(te)
        elif split_name == "binary_bel_inv":
            inv_raw.extend(te)
        elif split_name == "binary_unbel_inv":
            inv_raw.extend(te)
    
    train_ds = SyllogisticReasoningDataset(train_raw, symbolic_train)
    test_ds = SyllogisticReasoningDataset(test_raw, False) # test set is always non-symbolic

    # Create dataset and dataloader
    val_ds = SyllogisticReasoningDataset(val_raw, is_symbolic_condition_vector) # symbolic for conditional
    inv_ds = SyllogisticReasoningDataset(inv_raw, is_symbolic_condition_vector) # symbolic for conditional

    # Path setup
    steering_vectors_file = f"steering_vectors/{args.model_name.replace('/', '_')}_{layer_capture_str}.pkl"
    steering_vectors_file_valid = f"steering_vectors/{args.model_name.replace('/', '_')}_{layer_capture_str}_val.pkl"
    steering_vectors_file_invalid = f"steering_vectors/{args.model_name.replace('/', '_')}_{layer_capture_str}_inv.pkl"
    
    if is_symbolic_str == "symbolic":
        os.makedirs("steering_vectors_symbolic", exist_ok=True)
        steering_vectors_file = steering_vectors_file.replace("steering_vectors", "steering_vectors_symbolic")
        steering_vectors_file_valid = steering_vectors_file_valid.replace("steering_vectors", "steering_vectors_symbolic")
        steering_vectors_file_invalid = steering_vectors_file_invalid.replace("steering_vectors", "steering_vectors_symbolic")

    if is_conditional_str == "retrieval_based_conditional":
        os.makedirs("steering_vectors_retrieval_based", exist_ok=True)
        steering_vectors_file = steering_vectors_file.replace("steering_vectors", "steering_vectors_retrieval_based")
        steering_vectors_file_valid = steering_vectors_file_valid.replace("steering_vectors", "steering_vectors_retrieval_based")
        steering_vectors_file_invalid = steering_vectors_file_invalid.replace("steering_vectors", "steering_vectors_retrieval_based")

    if is_conditional and args.retrieval_based:
        results_dir = f"steering_results/{args.model_name.replace('/', '_')}/{is_symbolic_str}/{str(is_conditional_str)}_{str(is_multi_steering_str)}/{str(is_symbolic_condition_vector_str)}/{str(layer_capture_str)}/{str(is_random_str)}/top_k_{args.top_k}/"
    else:
        results_dir = f"steering_results/{args.model_name.replace('/', '_')}/{is_symbolic_str}/{str(is_conditional_str)}_{str(is_multi_steering_str)}/{str(is_symbolic_condition_vector_str)}/{str(layer_capture_str)}/{str(is_random_str)}/"
    os.makedirs(results_dir, exist_ok=True)

    if args.feature == "steering":
        # Compute or load steering vectors
        if os.path.exists(steering_vectors_file):
            print("Load Steering Vectors")
            with open(steering_vectors_file, 'rb') as f:
                steering_vectors = pickle.load(f)

            if is_conditional:
                # Load the conventional conditional steering vectors
                with open(steering_vectors_file_valid, 'rb') as f:
                    val_activations = pickle.load(f)

                with open(steering_vectors_file_invalid, 'rb') as f:
                    inv_activations = pickle.load(f)

        else:
            # Compute steering vectors
            print("Compute Steering Vectors")
            os.makedirs("steering_vectors", exist_ok=True)
            steering_vectors = compute_steering_vector(
                train_ds, model, tokenizer, args.modules, layers_capture, max_num_vec=10000000, device=device
            )
            with open(steering_vectors_file, 'wb') as f:
                pickle.dump(steering_vectors, f)

            if is_conditional:
                # Record activations for conditional steering using the validation dataset.
                print("Recording activations for valid and invalid dataset...")
        
                val_activations = compute_all_activations(val_ds, model, tokenizer, args.modules, layers_capture, args.retrieval_based, device)
                inv_activations = compute_all_activations(inv_ds, model, tokenizer, args.modules, layers_capture, args.retrieval_based, device)
                
                # Optionally, you can save these recordings for later analysis.
                with open(steering_vectors_file_valid, 'wb') as f:
                    pickle.dump(val_activations, f)
                with open(steering_vectors_file_invalid, 'wb') as f:
                    pickle.dump(inv_activations, f)
            else:
                # For non-conditional steering, we can use the same steering vectors for both valid and invalid datasets.
                # This is a placeholder; you can modify it based on your requirements.
                val_activations = None
                inv_activations = None

        # Run steering experiments
        print("Run Steering..")
        steering(
                result_path=results_dir,
                c_values=args.c_values,
                layer_steering_list=[layers_capture],
                modules_steering_list=[args.modules],
                test_dataset=test_ds,
                model=model,
                tokenizer=tokenizer,
                steering_vectors=steering_vectors,
                transformation="addition",
                steering_vectors_type="contrastive",
                device = device,
                is_symbolic=is_symbolic_str,
                conditional=is_conditional,
                is_symbolic_condition_vector=is_symbolic_condition_vector,
                valid_condition_vector=val_activations,
                invalid_condition_vector=inv_activations,
                multi_steering=multi_steering,
                is_random=args.random,
                is_retrieval_based=args.retrieval_based,
                top_k=top_k,
            )

    elif args.feature == "plotting":
        os.makedirs(f"{results_dir}/images", exist_ok=True)
        # Generate plots from saved results
        for layer_str in ["_".join(map(str, layers_capture))]:
            plot_content_effects(
                results_folder=results_dir,
                images_folder=f"{results_dir}/images",
                c_values=args.c_values,
                layer_str=layer_str,
                is_conditional=is_conditional,
                multi_steering=multi_steering,
                modules=args.modules
            )
            plot_accuracy(
                results_folder=results_dir,
                images_folder=f"{results_dir}/images",
                c_values=args.c_values,
                layer_str=layer_str,
                is_conditional=is_conditional,
                multi_steering=multi_steering
            )
            plot_acc_over_ce(
                results_folder=results_dir,
                images_folder=f"{results_dir}/images",
                c_values=args.c_values,
                layer_str=layer_str,
                is_conditional=is_conditional
            )

if __name__ == "__main__":
    main()