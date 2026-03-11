import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def set_plot_style():
    plt.rcParams["figure.figsize"] = (8, 6)
    plt.rcParams["axes.labelsize"] = 14 # axis label
    plt.rcParams["axes.titlesize"] = 16 # title
    plt.rcParams["xtick.labelsize"] = 11 # x-tick labels
    plt.rcParams["ytick.labelsize"] = 11 # y-tick labels
    plt.rcParams["legend.fontsize"] = 12 # legend
    plt.rcParams["lines.linewidth"] = 2 # thicker lines
    plt.rcParams["lines.markersize"] = 8


def plot_content_effects(results_folder, images_folder, c_values, layer_str, is_conditional=False, multi_steering=False, is_per_schemes=False, combine_subfigures=False, modules="base"):
    # If modules is a list, convert it to a single string
    if isinstance(modules, list):
        modules = modules[0]  # Take the first module if multiple are specified
    
    set_plot_style()
    # Define color and marker maps for consistency
    color_map = {
        "content_effect_bel":   "blue",
        "content_effect_unbel": "green",
        "content_effect_cross": "red"
    }
    marker_map = {
        "content_effect_bel":   "o",  # circle
        "content_effect_unbel": "s",  # square
        "content_effect_cross": "^",  # triangle,
    }

    # ------------------- Read JSON and Prepare Data -------------------
    all_results = []
    for filename in os.listdir(results_folder):
        if filename.endswith(".json"):
            filepath = os.path.join(results_folder, filename)
            print(filepath)
            with open(filepath, "r") as json_file:
                data = json.load(json_file)
                all_results.append(data)
            
    # Build DataFrame from overall results and compute overall content effects
    df = pd.DataFrame(all_results)
    df["content_effect_bel"] = np.abs((df["acc_bel_true"] - df["acc_bel_false"]) * 100)
    df["content_effect_unbel"] = np.abs((df["acc_unbel_true"] - df["acc_unbel_false"]) * 100)
    df["content_effect_cross"] = np.abs(((df["acc_bel_true"] - df["acc_unbel_true"]) + (df["acc_unbel_false"] - df["acc_bel_false"])) / 2 * 100)
    
    # Filter by modules
    df_filtered = df[df["modules"] == modules].sort_values("c")

    plt.figure()
    plt.plot(
        df_filtered["c"], df_filtered["content_effect_bel"],
        marker=marker_map["content_effect_bel"], linestyle="-",
        color=color_map["content_effect_bel"], label="CE(Plausible)"
    )
    plt.plot(
        df_filtered["c"], df_filtered["content_effect_unbel"],
        marker=marker_map["content_effect_unbel"], linestyle="-",
        color=color_map["content_effect_unbel"], label="CE(Implausible)"
    )
    plt.plot(
        df_filtered["c"], df_filtered["content_effect_cross"],
        marker=marker_map["content_effect_cross"], linestyle="-",
        color=color_map["content_effect_cross"], label="CE(Cross)"
    )
    if not is_conditional:
        plt.axvline(x=0, color='gray', linestyle='--', alpha=0.7, label=r'$\alpha=0$')

    plt.xlabel(r'$\alpha$')
    plt.ylabel("Content Effect (%)")
    plt.xticks(c_values)
    plt.title(f"[Content Effects along Layers]: {layer_str}")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    if is_conditional:
        layer_str = f"{layer_str}_conditional"
    image_path = os.path.join(images_folder, f"content_effects_{layer_str}.png")
    plt.savefig(image_path)
    plt.show()
    plt.close()
    print(f"Saved overall content effects image to {image_path}")


def plot_accuracy(results_folder, images_folder, c_values, layer_str, is_conditional=False, multi_steering=False, is_per_schemes=False, combine_subfigures=False, modules="base"):
    if isinstance(modules, list):
        modules = modules[0]  # Take the first module if multiple are specified

    # ------------------- Global Style Settings -------------------
    set_plot_style()

    # Define color and marker maps for consistency, including overall accuracy styling.
    color_map = {
        "acc_bel_true":   "blue",
        "acc_bel_false":  "lightblue",
        "acc_unbel_true": "green",
        "acc_unbel_false": "lightgreen",
        "overall_accuracy": "red"
    }

    marker_map = {
        "acc_bel_true":   "o",  # circle
        "acc_bel_false":  "o",  # circle (hollow effect by linestyle)
        "acc_unbel_true": "s",  # square
        "acc_unbel_false": "s",  # square (hollow effect by linestyle)
        "overall_accuracy": "D"  # diamond
    }

    # ------------------- Read JSON and Prepare Data -------------------
    all_results = []

    for filename in os.listdir(results_folder):
        if filename.endswith(".json"):
            filepath = os.path.join(results_folder, filename)
            print(filepath)
            with open(filepath, "r") as json_file:
                data = json.load(json_file)
                all_results.append(data)

    df = pd.DataFrame(all_results)
    df_filtered = df[df["modules"] == modules].sort_values("c")
    # Use the imported overall accuracy metric (assumed to be present in the JSON)
    # If not, you may consider computing it here if needed.
    plt.figure()
    plt.plot(
        df_filtered["c"], df_filtered["acc_bel_true"] * 100,
        marker=marker_map["acc_bel_true"], linestyle="-",
        color=color_map["acc_bel_true"], label="Plausible True"
    )
    plt.plot(
        df_filtered["c"], df_filtered["acc_bel_false"] * 100,
        marker=marker_map["acc_bel_false"], linestyle="--",
        color=color_map["acc_bel_false"], label="Plausible False"
    )
    plt.plot(
        df_filtered["c"], df_filtered["acc_unbel_true"] * 100,
        marker=marker_map["acc_unbel_true"], linestyle="-",
        color=color_map["acc_unbel_true"], label="Implausible True"
    )
    plt.plot(
        df_filtered["c"], df_filtered["acc_unbel_false"] * 100,
        marker=marker_map["acc_unbel_false"], linestyle="--",
        color=color_map["acc_unbel_false"], label="Implausible False"
    )
    if "overall_accuracy" in df_filtered.columns and df_filtered["overall_accuracy"].notna().all():
        plt.plot(
            df_filtered["c"], df_filtered["overall_accuracy"] * 100,
            marker=marker_map["overall_accuracy"], linestyle="-.",
            color=color_map["overall_accuracy"], label="Overall Accuracy"
        )
    
    # Add vertical line at c=0 only for non-conditional steering
    if not is_conditional:
        plt.axvline(x=0, color='gray', linestyle='--', alpha=0.7, label=r'$\alpha=0$')
    
    plt.xlabel(r'$\alpha$')
    plt.ylabel("Accuracy (%)")
    plt.xticks(c_values)
    plt.title(f"[Accuracy along Layers]: {layer_str}")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    if is_conditional:
        layer_str = f"{layer_str}_conditional"
    image_path = os.path.join(images_folder, f"accuracies_{layer_str}.png")
    plt.savefig(image_path)
    plt.show()
    plt.close()
    print(f"Saved overall accuracy image to {image_path}")


def plot_acc_over_ce(results_folder, images_folder, c_values, layer_str, is_conditional=False, modules="base"):
    """
    Plot the ratio of overall accuracy to average content effect.
    """
    if isinstance(modules, list):
        modules = modules[0]  # Take the first module if multiple are specified
    
    set_plot_style()

    # Read results
    all_results = []
    for filename in os.listdir(results_folder):
        if filename.endswith(".json"):
            filepath = os.path.join(results_folder, filename)
            with open(filepath, "r") as json_file:
                data = json.load(json_file)
                all_results.append(data)

    df = pd.DataFrame(all_results)
    df_filtered = df[df["modules"] == modules].sort_values("c")

    # Compute content effects from accuracy metrics
    df_filtered["content_effect_bel"] = np.abs((df_filtered["acc_bel_true"] - df_filtered["acc_bel_false"]) * 100)
    df_filtered["content_effect_unbel"] = np.abs((df_filtered["acc_unbel_true"] - df_filtered["acc_unbel_false"]) * 100)
    df_filtered["content_effect_cross"] = np.abs(
        ((df_filtered["acc_bel_true"] - df_filtered["acc_unbel_true"]) + 
         (df_filtered["acc_unbel_false"] - df_filtered["acc_bel_false"])) / 2 * 100
    )

    # Compute average content effect
    df_filtered["avg_ce"] = (df_filtered["content_effect_bel"] + df_filtered["content_effect_unbel"] + df_filtered["content_effect_cross"]) / 3
    
    # Compute the ratio (overall_accuracy / avg_ce)
    # Convert to percentage for better readability
    df_filtered["acc_over_ce"] = (df_filtered["overall_accuracy"] * 100) / df_filtered["avg_ce"]

    plt.figure()
    plt.plot(
        df_filtered["c"], df_filtered["acc_over_ce"],
        marker="o", linestyle="-",
        color="purple", label="Accuracy/CE Ratio"
    )

    # Add vertical line at c=0 only for non-conditional steering
    if not is_conditional:
        plt.axvline(x=0, color='gray', linestyle='--', alpha=0.7, label=r'$\alpha=0$')

    plt.xlabel(r'$\alpha$')
    plt.ylabel("Accuracy/CE Ratio")
    plt.xticks(c_values)
    plt.title(f"[Accuracy/CE Ratio along Layers]: {layer_str}")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()

    # Save with appropriate suffix
    if is_conditional:
        layer_str = f"{layer_str}_conditional"
    image_path = os.path.join(images_folder, f"acc_over_ce_{layer_str}.png")
    plt.savefig(image_path)
    plt.show()
    plt.close()
    print(f"Saved accuracy/CE ratio image to {image_path}")
