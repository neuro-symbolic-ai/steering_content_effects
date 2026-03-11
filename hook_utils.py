import torch
from functools import partial
import torch.nn as nn
import numpy as np

# Class to capture activations from specific layers of the model
class ActivationCapture:
    def __init__(self, model: nn.Module, module_names: list[str]):
        """
        Initialize the ActivationCapture class.

        Args:
            model (nn.Module): The transformer model whose activations are to be captured.
            module_names (list): List of module names to capture activations from.
        """
        self.model = model
        self.module_names = module_names
        self.handles = []  # To store hook handles for proper cleanup
        self.catcher = {}  # Dictionary to store activations

        # Register hooks to capture activations from the specified modules
        self._setup_hooks()

    def _setup_hooks(self):
        """
        Set up forward hooks to capture activations from specified modules.
        """
        for module_name, module in self.model.named_modules():
            #print(module_name)
            if module_name in self.module_names:
                handle = module.register_forward_hook(
                    partial(self._inspect_hook, module_name=module_name)
                )
                self.handles.append(handle)

    def _inspect_hook(self, module: nn.Module, inputs: tuple, outputs: torch.Tensor, module_name: str):
        """
        Hook function to capture the outputs from the forward pass.

        Args:
            module (nn.Module): The module being hooked.
            inputs (tuple): The input tensors to the module.
            outputs (torch.Tensor): The output tensors from the module.
            module_name (str): The name to store the activation in catcher.
        """
        if isinstance(outputs, tuple):  # Handle case where outputs are tuples
            self.catcher[module_name] = outputs[0][:, -1].cpu()  # Last token's state
        else:
            self.catcher[module_name] = outputs[:, -1].cpu()

    def reset_activations(self):
        """
        Reset the activations stored in the catcher dictionary without removing hooks.
        """
        self.catcher.clear()
        #print("Activations reset.")

    def remove_hooks(self):
        """
        Remove all registered hooks to prevent memory leaks.
        """
        #print("Removing hooks...")
        for handle in self.handles:
            handle.remove()
        self.handles = []  # Clear handles after removing hooks

    def get_activations(self) -> dict:
        """
        Retrieve the captured activations.

        Returns:
            dict: A dictionary containing activations from specified modules.
        """
        return self.catcher
    

# Class to perform activation steering for specific layers of the model given a coefficient c
class ActivationSteering:
    def __init__(self, 
                 model: nn.Module, 
                 module_names: list[str], 
                 steering_vector, 
                 c:float, 
                 transformation, 
                 conditional, 
                 valid_condition_vector, 
                 invalid_condition_vector, 
                 multi_steering, 
                 is_random,
                 is_retrieval_based,
                 top_k
                ):
        """
        Initialize the ActivationCapture class.

        Args:
            model (nn.Module): The transformer model whose activations are to be captured.
            module_names (list): List of module names to capture activations from.
            steering_vector: The vector used to steer the activations
            c (float): The coefficient to modulate the strength of the intervention
            transformation (str): The type of transformation to apply for the intervention 
            conditional (bool): Whether to apply conditional steering
            valid_condition_vector: The valid condition vector for steering
            invalid_condition_vector: The invalid condition vector for steering
            multi_steering (bool): Whether to apply steering to multiple modules
            is_random (bool): Whether to use a random steering vector
        """
        
        self.model = model
        self.handles = []  # To store hook handles for proper cleanup
        self.module_names = module_names
        if not is_random:
            self.steering_vector = steering_vector['contrastive']
        else:
            #print("Random steering vector is used")
            self.steering_vector = steering_vector['random']
        self.c = c
        self.transformation = transformation
        self.conditional = conditional 
        self.valid_condition_vector = valid_condition_vector
        self.invalid_condition_vector = invalid_condition_vector
        self.multi_steering = multi_steering
        self.positive_condition_vector = steering_vector['positive']
        self.negative_condition_vector = steering_vector['negative']
        self.is_retrieval_based = is_retrieval_based
        self.top_k = top_k

        # Register hooks to capture activations from the specified modules
        self._setup_hooks()

    def _setup_hooks(self):
        """
        Set up forward hooks to update activations from specified modules.
        """
        
        for module_name, module in self.model.named_modules():
            if module_name in self.module_names:
                if self.conditional:
                    handle = module.register_forward_hook(
                        partial(self._activation_steering, module_name = module_name, steering_vector=self.steering_vector[module_name], c = self.c, transformation = self.transformation, conditional = self.conditional, vcv = self.valid_condition_vector[module_name], icv = self.invalid_condition_vector[module_name], multi_steering = self.multi_steering, pcv = self.positive_condition_vector[module_name], ncv = self.negative_condition_vector[module_name], is_retrieval_based = self.is_retrieval_based, top_k = self.top_k)    
                    )
                    self.handles.append(handle)
                else:
                    handle = module.register_forward_hook(
                        partial(self._activation_steering, module_name = module_name, steering_vector=self.steering_vector[module_name], c = self.c, transformation = self.transformation)
                    )
                    self.handles.append(handle)

    def _activation_steering(
            self, 
            module: nn.Module, 
            inputs: tuple, 
            outputs: torch.Tensor, 
            module_name, 
            steering_vector, 
            c, 
            transformation="addition", 
            conditional=False, 
            vcv=None, 
            icv=None,
            multi_steering=False,
            pcv=None,
            ncv=None,
            is_retrieval_based=True,
            top_k=3,
        ):
        """
        Hook function to update the outputs from the forward pass.

        Args:
            module (nn.Module): The module being hooked.
            inputs (tuple): The input tensors to the module.
            outputs (torch.Tensor): The output tensors from the module.
            steering_vector (torch.Tensor): The vector used for steering.
            c (float): The scaling constant for the steering vector.
            transformation (str): Type of transformation to apply.
            conditional (bool): Whether to apply conditional steering.
            vcv: Valid condition vector.
            icv: Invalid condition vector.
            multi_steering (bool): Whether to apply steering to multiple modules.
            pcv: Positive condition vector.
            ncv: Negative condition vector.
            is_retrieval_based (bool): Whether to use retrieval-based steering.
            top_k (int): Number of top-k elements to consider for retrieval-based steering.
        """

        # Apply steering only on last input token position 
        if inputs[0].size(1) == 1:
            return
        
        modified_output = outputs
        condition_factor = 1  # Default factor if no conditional steering is applied

        with torch.no_grad():
            # If the output is a tuple, update the first element.
            output_tensor = modified_output[0][0] if isinstance(modified_output, tuple) else modified_output[0]
            steering_vector = steering_vector.to(self.model.device).to(output_tensor.dtype)
            last_token = output_tensor[-1, :]
            norm_last_token = (last_token / (last_token.norm(p=2) + 1e-6)).reshape(-1)    

            if conditional:
                if multi_steering:
                    #print("Multi-steering condition is set")
                    # Convert condition vectors to tensors on the correct device with matching dtype.
                    pcv = (pcv.clone().detach().to(dtype=output_tensor.dtype, device=self.model.device))
                    ncv = (ncv.clone().detach().to(dtype=output_tensor.dtype, device=self.model.device))

                    # Compute projection matrices for valid and invalid condition vectors.
                    positive_proj = torch.outer(pcv, pcv) / (torch.dot(pcv, pcv) + 1e-6)
                    negative_proj = torch.outer(ncv, ncv) / (torch.dot(ncv, ncv) + 1e-6)

                    # Extract the last token and ensure it is a 1D vector.
                    projected_positive = torch.tanh(torch.matmul(last_token, positive_proj)).reshape(-1)
                    projected_negative = torch.tanh(torch.matmul(last_token, negative_proj)).reshape(-1)

                    # Normalize the vectors for cosine similarity.
                    norm_projected_positive = projected_positive / (projected_positive.norm(p=2) + 1e-6)
                    norm_projected_negative = projected_negative / (projected_negative.norm(p=2) + 1e-6)

                    # Compute cosine similarities.
                    positive_sim = torch.dot(norm_last_token, norm_projected_positive).item()
                    negative_sim = torch.dot(norm_last_token, norm_projected_negative).item()
                    #print("Positive condition similarity:", positive_sim)
                    #print("Negative condition similarity:", negative_sim)

                    # Condition 1: If positive similarity is greater than negative similarity, don't steer
                    if positive_sim > negative_sim:
                        #print("Condition 1: Positive similarity is greater than negative similarity, no steering applied.")
                        condition_factor = 0
                        
                        # Apply the selected transformation using the computed condition factor.
                        if transformation == "addition":
                            output_tensor[-1, :] += condition_factor * c * steering_vector
                        elif transformation == "scaling":
                            output_tensor[-1, :] *= (1 + condition_factor * c * steering_vector)
                        elif transformation == "non-linear":
                            output_tensor[-1, :] += condition_factor * c * torch.tanh(steering_vector)
                        elif transformation == "patching":
                            output_tensor[-1, :] = steering_vector

                        return modified_output

                if is_retrieval_based:
                    # Convert condition vectors to numpy arrays first
                    vcv_np = np.array([act[0] for act in vcv])
                    icv_np = np.array([act[0] for act in icv])
                    
                    # Convert numpy arrays to tensors
                    vcv = torch.from_numpy(vcv_np).to(dtype=output_tensor.dtype, device=self.model.device)
                    icv = torch.from_numpy(icv_np).to(dtype=output_tensor.dtype, device=self.model.device)
                    
                    # Combine valid and invalid condition vectors
                    all_stored_activations = torch.cat([vcv, icv], dim=0)
                    
                    # Create labels tensor
                    all_labels = torch.cat([torch.ones(len(vcv), dtype=torch.long),
                                            torch.zeros(len(icv), dtype=torch.long)],
                                            dim=0).to(self.model.device)
                    
                    # Normalize activations
                    all_stored_activations = all_stored_activations / (all_stored_activations.norm(p=2, dim=-1, keepdim=True) + 1e-6)
                    
                    # Normalize last token
                    norm_last_token = norm_last_token / (norm_last_token.norm(p=2) + 1e-6)
                    
                    # Compute all similarities at once using matrix multiplication
                    similarities = torch.matmul(all_stored_activations, norm_last_token).squeeze()
                    
                    # Get top-k indices using tensor operations
                    top_k_indices = torch.argsort(similarities)[-self.top_k:]
                    top_k_labels = all_labels[top_k_indices]
                    
                    # Compute majority label using tensor operations
                    majority_label = torch.mode(top_k_labels)[0].item()
                    condition_factor = -1 if majority_label == 1 else 1
                else:
                    #print("Condition 2: If valid condition similarity is greater than invalid condition similarity, steering is flipped")
                    # Convert condition vectors to tensors on the correct device with matching dtype.
                    vcv = (vcv.clone().detach().to(dtype=output_tensor.dtype, device=self.model.device))
                    icv = (icv.clone().detach().to(dtype=output_tensor.dtype, device=self.model.device))

                    # Compute projection matrices for valid and invalid condition vectors.
                    valid_proj = torch.outer(vcv, vcv) / (torch.dot(vcv, vcv) + 1e-6)
                    invalid_proj = torch.outer(icv, icv) / (torch.dot(icv, icv) + 1e-6)

                    # Project the last token using the computed projection matrices and force result to be 1D.
                    projected_valid = torch.tanh(torch.matmul(last_token, valid_proj)).reshape(-1)
                    projected_invalid = torch.tanh(torch.matmul(last_token, invalid_proj)).reshape(-1)
                    #print(projected_valid.shape, projected_invalid.shape)

                    # Normalize the vectors for cosine similarity.            
                    norm_projected_valid = projected_valid / (projected_valid.norm(p=2) + 1e-6)
                    norm_projected_invalid = projected_invalid / (projected_invalid.norm(p=2) + 1e-6)

                    #print(norm_last_token.shape, norm_projected_valid.shape, norm_projected_invalid.shape)

                    # Compute cosine similarities.
                    valid_sim = torch.dot(norm_last_token, norm_projected_valid).item()
                    invalid_sim = torch.dot(norm_last_token, norm_projected_invalid).item()

                    condition_factor = -1 if valid_sim > invalid_sim else 1
                    #print("Condition factor:", condition_factor)
                
            #print("Condition factor:", condition_factor)
            # Apply the selected transformation using the computed condition factor.
            if transformation == "addition":
                output_tensor[-1, :] += condition_factor * c * steering_vector
            elif transformation == "scaling":
                output_tensor[-1, :] *= (1 + condition_factor * c * steering_vector)
            elif transformation == "non-linear":
                output_tensor[-1, :] += condition_factor * c * torch.tanh(steering_vector)
            elif transformation == "patching":
                output_tensor[-1, :] = steering_vector

            return modified_output

    def remove_hooks(self):
        """
        Remove all registered hooks to prevent memory leaks.
        """
        #print("Removing hooks...")
        for handle in self.handles:
            handle.remove()
        self.handles = []  # Clear handles after removing hooks

    def _compute_similarity(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        Compute the cosine similarity between two tensors.

        Args:
            x: First tensor.
            y: Second tensor.

        Returns:
            The cosine similarity as a float.
        """
        return torch.dot(x.flatten(), y.flatten()) / (torch.norm(x) * torch.norm(y))