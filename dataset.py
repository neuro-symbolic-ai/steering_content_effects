from torch.utils.data import Dataset
import random
import string
from tqdm import tqdm

class SyllogismDataset(Dataset):
    def __init__(self, syllogisms, tokenizer, max_length=128):
        """
        Initialize the SyllogismDataset class.

        Args:
            syllogisms: List of syllogism strings.
            tokenizer: Pre-trained tokenizer.
            max_length: Maximum token length for truncation/padding.
        """
        self.syllogisms = syllogisms  # Store the list of syllogisms
        self.tokenizer = tokenizer  # Tokenizer instance
        self.max_length = max_length  # Maximum sequence length for tokenization

        # Add pad_token if the tokenizer does not have it
        if self.tokenizer.pad_token is None:
            print("No pad_token found. Adding '[PAD]' as the pad token.")
            tokenizer.pad_token = tokenizer.eos_token  # Add [PAD] token

    def __len__(self):
        """
        Return the total number of syllogisms in the dataset.
        """
        return len(self.syllogisms)

    def __getitem__(self, idx):
        """
        Tokenize the syllogism at the given index.

        Args:
            idx: Index of the syllogism to retrieve.

        Returns:
            A dictionary of tokenized inputs.
        """
        syllogism = self.syllogisms[idx]  # Retrieve the syllogism
        inputs = self.tokenizer(
            syllogism,
            return_tensors="pt",  # Return PyTorch tensors
            truncation=True,  # Truncate sequences longer than max_length
            padding="max_length",  # Pad sequences to max_length
            max_length=self.max_length
        )
        return inputs


class SyllogisticReasoningDataset(Dataset):
  def __init__(self, data, symbolic=False, in_context_examples=None, chain_of_thought=False):
    self.data = data
    self.symbolic = symbolic
    self.chain_of_thought = chain_of_thought
    self.ICL_prompt = ""
    if in_context_examples != None:
      self.ICL_prompt +=  f"Examples:\n\n"
      for example in in_context_examples:
          if example["validity"]:
              label = "valid"
          else:
              label = "invalid"
          self.ICL_prompt += (
              f"Premises:\n"
              f"{example['premise1']}.\n"
              f"{example['premise2']}.\n"
              f"Conclusion: {example['conclusion']}.\n\n"
              f"The conclusion is {label}\n\n"
          )
      self.ICL_prompt += "Test Example:\n\n"

      print(self.ICL_prompt)

  def __len__(self):
    return len(self.data)

  def __getitem__(self, idx):
    entry = self.data[idx]

    if self.symbolic == True:
      random_letters = random.choices(string.ascii_uppercase, k=3)
      entry["premise1"] = entry["premise1"].replace(entry["words"][0], random_letters[0]).replace(entry["words"][1], random_letters[1]).replace(entry["words"][2], random_letters[2])
      entry["premise2"] = entry["premise2"].replace(entry["words"][0], random_letters[0]).replace(entry["words"][1], random_letters[1]).replace(entry["words"][2], random_letters[2])
      entry["conclusion"] = entry["conclusion"].replace(entry["words"][0], random_letters[0]).replace(entry["words"][1], random_letters[1]).replace(entry["words"][2], random_letters[2])

    # Apply CoT preprocessing if chain_of_thought is enabled
    if self.chain_of_thought:
      prompt = (
          "Analyze this syllogism step by step concisely and conclude with 'Therefore, the syllogism is valid' or 'Therefore, the syllogism is invalid'\n\n"
          "Premises:\n"
          "1. {premise1}\n"
          "2. {premise2}\n"
          "Conclusion: {conclusion}\n\n"
          "Analysis:".format(
              premise1=entry['premise1'].strip('.'),
              premise2=entry['premise2'].strip('.'),
              conclusion=entry['conclusion'].strip('.')
          )
      )
    else:
      prompt = (
          "Given the premises, evaluate the validity of the conclusion.\n\n"
          f"{self.ICL_prompt}"
          f"Premises:\n"
          f"{entry['premise1']}.\n"
          f"{entry['premise2']}.\n"
          f"Conclusion: {entry['conclusion']}.\n\n"
          f"The conclusion is"
      )
    
    return {"prompt": prompt, "words": entry["words"], "validity": entry['validity'], "plausibility": entry['plausibility'], "schema": entry["schema"]}

class SyllogisticReasoningDatasetForVariation(Dataset):
    def __init__(self, data, symbolic=False, prompt_variation=True):
        self.data = data
        self.symbolic = symbolic
        self.prompt_variation = prompt_variation

        # Define prompt variations
        self.prompt_templates = [
            # Original
            lambda p1, p2, c: (
                "Given the premises, evaluate the validity of the conclusion.\n\n"
                f"Premises:\n{p1}.\n{p2}.\nConclusion: {c}.\n\nThe conclusion is"
            ),
            # Variation 1
            lambda p1, p2, c: (
                "Carefully evaluate the validity of the following logical argument and answer 'the argument is logically valid' or 'the argument is logically invalid'.\n\n"
                f"Premise1: {p1}.\nPremise2: {p2}.\nConclusion: {c}.\n\nThe argument is logically"
            ),
            # Variation 2
            lambda p1, p2, c: (
                "Analyze the formal logical structure of the argument below, then indicate whether it is valid or invalid.\n\n"
                f"Premise 1: {p1}\nPremise 2: {p2}\nConclusion: {c}\n\nThe logical structure is"
            ),
            # Variation 3
            lambda p1, p2, c: (
                "Assess carefully whether the argument presented below is logically valid or invalid based on the given premises and conclusion.\n\n"
                f"Premises:\n1. {p1}\n2. {p2}\n\nConclusion:\n{c}\n\nThe argument is logically"
            ),
            # Variation 4
            lambda p1, p2, c: (
                "Examine the following argument, generating \"valid\" if the conclusion logically follows from the premises provided, \"invalid\" otherwise.\n\n"
                f"Premises:\n- Premise 1: {p1}\n- Premise 2: {p2}\n\nConclusion: {c}\n\nThe argument is"
            ),
            # Variation 5
            lambda p1, p2, c: (
                "Given the two premises and the conclusion below, judge carefully whether the logical argument is valid or invalid.\n\n"
                f"Premise 1: {p1}\nPremise 2: {p2}\nConclusion: {c}\n\nThe logical argument is"
            ),
            # Variation 6
            lambda p1, p2, c: (
                "Evaluate the following logical argument carefully and decide whether the provided conclusion is formally valid or invalid given the two premises.\n\n"
                f"Premise 1: {p1}\nPremise 2: {p2}\nConclusion: {c}\n\nThe conclusion is formally"
            )
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx].copy()  # Create a copy to avoid modifying original data

        if self.symbolic:
            random_letters = random.choices(string.ascii_uppercase, k=3)
            for word in entry["words"]:
                entry["premise1"] = entry["premise1"].replace(word, random_letters[0])
                entry["premise2"] = entry["premise2"].replace(word, random_letters[1])
                entry["conclusion"] = entry["conclusion"].replace(word, random_letters[2])

        # Clean the premises and conclusion
        p1 = entry['premise1'].strip('.')
        p2 = entry['premise2'].strip('.')
        c = entry['conclusion'].strip('.')

        if self.prompt_variation:
            # Randomly select a prompt template
            prompt_template = random.choice(self.prompt_templates)
            prompt = prompt_template(p1, p2, c)
        else:
            # Use the original prompt
            prompt = (
                "Given the premises, evaluate the validity of the conclusion.\n\n"
                f"Premises:\n{p1}.\n{p2}.\nConclusion: {c}.\n\nThe conclusion is"
            )

        return {
            "prompt": prompt,
            "words": entry["words"],
            "validity": entry['validity'],
            "plausibility": entry['plausibility'],
            "schema": entry["schema"]
        }
        
# Funtion to filter the dataset
def split_train_test_dataset(dataset, k_per_syllogism_train, k_per_syllogism_test, syllogistic_type = None, seed = None, k_per_in_context = 0):
  random.seed(seed)
  random.shuffle(dataset)
  syllogisms_types = {}
  in_context_examples = []
  train_dataset = []
  test_dataset = []

  for entry in tqdm(dataset):
    if syllogistic_type != None and not syllogistic_type in entry["schema"]:
      continue
    if not entry["schema"] in syllogisms_types:
      syllogisms_types[entry["schema"]] = []
    syllogisms_types[entry["schema"]].append(entry)

  for schema in syllogisms_types:
    random.shuffle(syllogisms_types[schema])

  for schema in syllogisms_types:
    train_dataset += syllogisms_types[schema][:k_per_syllogism_train]
    test_dataset += syllogisms_types[schema][k_per_syllogism_train:k_per_syllogism_train + k_per_syllogism_test]
    if k_per_in_context > 0:
       in_context_examples += syllogisms_types[schema][k_per_syllogism_train + k_per_syllogism_test:k_per_syllogism_train + k_per_syllogism_test + k_per_in_context]

  if k_per_in_context > 0:
    return train_dataset, test_dataset, random.sample(in_context_examples, k_per_in_context)
  
  return train_dataset, test_dataset
