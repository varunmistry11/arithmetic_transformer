import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def generate_arithmetic_problem(min_digits=1, max_digits=5, allow_negative=True):
    """
    Generate a random arithmetic problem with addition or subtraction.
    
    Args:
        min_digits: Minimum number of digits in each operand
        max_digits: Maximum number of digits in each operand
        allow_negative: Whether to allow negative numbers and results
        
    Returns:
        tuple: (problem string, solution string)
    """
    # Determine the number of digits for each operand
    digits_a = random.randint(min_digits, max_digits)
    digits_b = random.randint(min_digits, max_digits)
    
    # Generate the operands
    min_a = 10 ** (digits_a - 1)
    max_a = (10 ** digits_a) - 1
    min_b = 10 ** (digits_b - 1)
    max_b = (10 ** digits_b) - 1
    
    a = random.randint(min_a, max_a)
    b = random.randint(min_b, max_b)
    
    # Randomly decide between addition and subtraction
    operation = random.choice(['+', '-'])
    
    # If negative results aren't allowed and b > a for subtraction, swap them
    if not allow_negative and operation == '-' and b > a:
        a, b = b, a
    
    # Handle negative numbers for operands
    if allow_negative and random.random() < 0.2:  # 20% chance for negative first operand
        a = -a
    
    if allow_negative and random.random() < 0.2:  # 20% chance for negative second operand
        b = -b
    
    # Calculate the result
    if operation == '+':
        result = a + b
    else:
        result = a - b
    
    # Format the problem and solution
    problem = f"{a}{operation}{b}"
    solution = str(result)
    
    return problem, solution

def generate_dataset(num_samples, min_digits=1, max_digits=5, allow_negative=True, distribution='uniform'):
    """
    Generate a dataset of arithmetic problems and solutions.
    
    Args:
        num_samples: Number of samples to generate
        min_digits: Minimum number of digits
        max_digits: Maximum number of digits
        allow_negative: Whether to allow negative numbers
        distribution: How to distribute the number of digits ('uniform' or 'weighted')
        
    Returns:
        pandas DataFrame with 'problem' and 'solution' columns
    """
    problems = []
    solutions = []
    
    # Track the distribution of problem types and lengths
    problem_types = {'addition': 0, 'subtraction': 0}
    digit_counts = {i: 0 for i in range(min_digits, max_digits + 1)}
    
    for _ in range(num_samples):
        # For weighted distribution, favor shorter numbers but ensure coverage
        if distribution == 'weighted':
            digit_prob = [1.0/(i*i) for i in range(min_digits, max_digits + 1)]
            digit_prob = [p/sum(digit_prob) for p in digit_prob]
            current_max_digits = np.random.choice(range(min_digits, max_digits + 1), p=digit_prob)
        else:
            current_max_digits = max_digits
        
        problem, solution = generate_arithmetic_problem(min_digits, current_max_digits, allow_negative)
        
        problems.append(problem)
        solutions.append(solution)
        
        # Track statistics
        if '+' in problem:
            problem_types['addition'] += 1
        else:
            problem_types['subtraction'] += 1
        
        # Approximate tracking of digit counts based on max operand
        max_operand_len = max(len(problem.split('+')[0]) if '+' in problem else len(problem.split('-')[0]), 
                             len(problem.split('+')[1]) if '+' in problem else len(problem.split('-')[1]))
        for d in range(min_digits, max_digits + 1):
            if max_operand_len <= d:
                digit_counts[d] += 1
                break
    
    # Print statistics
    print(f"Generated {num_samples} problems")
    print(f"Operations: {problem_types}")
    print(f"Digit distribution: {digit_counts}")
    
    # Create DataFrame
    data = pd.DataFrame({
        'problem': problems,
        'solution': solutions
    })
    
    return data

def create_final_datasets(train_size=80000, val_size=10000, test_size=10000, 
                         train_max_digits=5, test_max_digits=7, allow_negative=True):
    """
    Create final training, validation, and test datasets.
    
    Args:
        train_size: Size of training set
        val_size: Size of validation set
        test_size: Size of test set
        train_max_digits: Maximum digits for training/validation
        test_max_digits: Maximum digits for test (for generalization)
        allow_negative: Whether to allow negative numbers
        
    Returns:
        tuple of DataFrames: (train_df, val_df, test_df)
    """
    # Generate training and validation data with the same distribution
    train_val_data = generate_dataset(train_size + val_size, max_digits=train_max_digits, 
                                     allow_negative=allow_negative, distribution='weighted')
    
    # Split into training and validation
    train_df, val_df = train_test_split(train_val_data, test_size=val_size, random_state=42)
    
    # Generate test data with longer numbers for generalization
    test_regular = generate_dataset(test_size // 2, max_digits=train_max_digits, 
                                   allow_negative=allow_negative, distribution='weighted')
    
    # Generate test data with longer numbers for generalization
    test_generalization = generate_dataset(test_size // 2, min_digits=train_max_digits, 
                                         max_digits=test_max_digits, allow_negative=allow_negative)
    
    # Combine the two test datasets
    test_df = pd.concat([test_regular, test_generalization], ignore_index=True)
    
    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    # Print final dataset sizes
    print(f"Training set: {len(train_df)} examples")
    print(f"Validation set: {len(val_df)} examples")
    print(f"Test set: {len(test_df)} examples (with {len(test_generalization)} generalization examples)")
    
    return train_df, val_df, test_df

def save_datasets(train_df, val_df, test_df, output_dir='.'):
    """
    Save datasets to CSV files.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
        output_dir: Directory to save files
    """
    train_df.to_csv(f"{output_dir}/arithmetic_train.csv", index=False)
    val_df.to_csv(f"{output_dir}/arithmetic_val.csv", index=False)
    test_df.to_csv(f"{output_dir}/arithmetic_test.csv", index=False)
    print(f"Datasets saved to {output_dir}")

def generate_edge_cases(num_edge_cases=500):
    """
    Generate specific edge cases for addition and subtraction.
    
    Args:
        num_edge_cases: Number of edge cases to generate
        
    Returns:
        DataFrame with edge cases
    """
    edge_problems = []
    edge_solutions = []
    
    # 1. Adding 1 to numbers ending in 9 (carrying)
    for _ in range(num_edge_cases // 10):
        # Generate a number with at least one 9
        length = random.randint(2, 5)
        num = random.randint(10**(length-1), 10**length - 1)
        # Make sure it ends with 9
        if num % 10 != 9:
            num = num - (num % 10) + 9
        
        problem = f"{num}+1"
        solution = str(num + 1)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 2. Subtracting 1 from numbers ending in 0 (borrowing)
    for _ in range(num_edge_cases // 10):
        length = random.randint(2, 5)
        num = random.randint(10**(length-1), 10**length - 1)
        # Make sure it ends with 0
        if num % 10 != 0:
            num = num - (num % 10)
        
        problem = f"{num}-1"
        solution = str(num - 1)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 3. Numbers that result in 0
    for _ in range(num_edge_cases // 10):
        num = random.randint(1, 10000)
        problem = f"{num}-{num}"
        solution = "0"
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 4. Addition with negative results
    for _ in range(num_edge_cases // 10):
        a = random.randint(1, 1000)
        b = random.randint(a+1, a+1000)
        problem = f"{a}+(-{b})"
        solution = str(a - b)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 5. Subtraction with negative results
    for _ in range(num_edge_cases // 10):
        a = random.randint(1, 1000)
        b = random.randint(a+1, a+1000)
        problem = f"{a}-{b}"
        solution = str(a - b)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 6. Adding two negative numbers
    for _ in range(num_edge_cases // 10):
        a = random.randint(1, 1000)
        b = random.randint(1, 1000)
        problem = f"(-{a})+(-{b})"
        solution = str(-a - b)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 7. Subtracting a negative number
    for _ in range(num_edge_cases // 10):
        a = random.randint(1, 1000)
        b = random.randint(1, 1000)
        problem = f"{a}-(-{b})"
        solution = str(a + b)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 8. Numbers of very different lengths
    for _ in range(num_edge_cases // 10):
        a = random.randint(1000, 9999)
        b = random.randint(1, 9)
        if random.choice([True, False]):
            problem = f"{a}+{b}"
            solution = str(a + b)
        else:
            problem = f"{a}-{b}"
            solution = str(a - b)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 9. Adding to get round numbers
    for _ in range(num_edge_cases // 10):
        target = random.choice([10, 100, 1000, 10000])
        a = random.randint(1, target-1)
        b = target - a
        problem = f"{a}+{b}"
        solution = str(target)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    # 10. Edge cases with lots of carries/borrows
    for _ in range(num_edge_cases // 10):
        a = int("9" * random.randint(2, 5))
        b = random.randint(1, 100)
        problem = f"{a}+{b}"
        solution = str(a + b)
        edge_problems.append(problem)
        edge_solutions.append(solution)
    
    edge_df = pd.DataFrame({
        'problem': edge_problems,
        'solution': edge_solutions
    })
    
    return edge_df

def create_complete_datasets():
    """Create and save complete datasets including edge cases."""
    # Standard dataset sizes
    train_size = 80000
    val_size = 10000
    test_size = 10000
    
    # Create the main datasets
    train_df, val_df, test_df = create_final_datasets(
        train_size=train_size, 
        val_size=val_size, 
        test_size=test_size,
        train_max_digits=5,  # Train on 1-5 digit numbers
        test_max_digits=7,   # Test includes 6-7 digit numbers
        allow_negative=True
    )
    
    # Generate edge cases
    edge_cases = generate_edge_cases(1000)
    
    # Split edge cases between train, val, and test
    edge_train, edge_temp = train_test_split(edge_cases, test_size=0.2, random_state=42)
    edge_val, edge_test = train_test_split(edge_temp, test_size=0.5, random_state=42)
    
    # Add edge cases to datasets
    train_df = pd.concat([train_df, edge_train], ignore_index=True)
    val_df = pd.concat([val_df, edge_val], ignore_index=True)
    test_df = pd.concat([test_df, edge_test], ignore_index=True)
    
    # Shuffle datasets
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Print final dataset sizes
    print(f"Final training set: {len(train_df)} examples")
    print(f"Final validation set: {len(val_df)} examples")
    print(f"Final test set: {len(test_df)} examples")
    
    # Save datasets
    save_datasets(train_df, val_df, test_df)
    
    # Return datasets for further analysis if needed
    return train_df, val_df, test_df

# Run the function to create and save the datasets
if __name__ == "__main__":
    train_df, val_df, test_df = create_complete_datasets()
    
    # Display sample from each dataset
    print("\nSample from training set:")
    print(train_df.head())
    
    print("\nSample from validation set:")
    print(val_df.head())
    
    print("\nSample from test set:")
    print(test_df.head())